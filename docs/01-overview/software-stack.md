---
outline: 2
pageClass: part-one
---

<script setup>
import WavePractice from "../.vitepress/theme/WavePractice.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.1 · 从 Kernel 启动到 CU

在大模型推理优化中，性能分析工具会列出最耗时的算子。定位热点之后，真正的决策在于下一步改什么：调整线程分组、合并相邻算子、重写片上缓存复用，还是更换矩阵计算分块。

要做出准确判断（无论是自己手写 Kernel，还是指导 AI Agent 迭代优化代码），都必须先掌握代码交给 DCU 后的完整执行机制：任务如何切分并派发到计算单元、数据经过哪几层存储、计算与访存会在哪一拍产生等待。

::: info 先认识这几个词

- **Kernel** 核函数，由 CPU 提交给 DCU 执行的一段并行程序。
- **Thread** 线程，最小执行逻辑单元，大量线程执行同一份 Kernel 代码并各自处理一部分数据。
- **Block** 线程块，程序启动时指定的分组单位；同一 Block 的线程被分配到同一个 CU 上，可共享片上存储（LDS）并执行块内同步。
- **Grid** 网格，一次 Kernel 启动提交的全部 Block 集合。
- **CU** 计算单元（Compute Unit），DCU 实际执行计算与访存的核心硬件模块；BW100 共有 64 个 CU。

:::

## 1. 全章主线：用两个大模型算子串起 DCU 微架构

一次标准的 Transformer / MoE 大模型推理包含两个截然不同的阶段：**Prefill（预填充）** 一次处理成百上千个输入 token，矩阵形状大，主要受限于计算吞吐；**Decode（逐 token 解码）** 每次只为每个请求生成 1 个新 token，矩阵形状窄、单算子计算量小，主要受限于显存带宽与 Kernel 启动开销。

为了避免脱离真实场景孤立地记忆硬件名词，第一部分（1.1–1.6）用大模型推理中最具代表性的**两个具体算子**贯穿所有微架构概念：

| 代表算子 | 对应推理阶段与特征 | 在第一部分负责拆解的微架构机制 |
|---|---|---|
| **算子 A：`Residual Add` → `Fused Add + RMSNorm`** | 访存密集型（Decode 与 Prefill 均高频出现） | **1.1** Grid/Block 映射、Launch 开销与碎 Block 派发瓶颈；<br>**1.2** 4 组 SIMD、SGPR/VGPR、VALU/SFU 与 `EXEC` 掩码；<br>**1.3 上半节** 合并访存、`float4`、算子融合省 HBM 往返、Wave Shuffle 与 LDS 跨波规约 |
| **算子 B：`Linear`（`Tiled FP16 GEMM`）** | 计算密集型（Prefill 大 `M`）与窄矩阵（Decode 小 `M`） | **1.3 下半节** LDS 分块复用、Bank Conflict（Padding / XOR Swizzle）、双缓冲与 32 KiB 驻留台阶；<br>**1.4** VGPR 累加器、LDS 与 Occupancy 的资源权衡，以及双算子 Roofline 对照；<br>**1.5** `16×16×16` MMAC Lane 布局、VGPR 打包、K 维累加与完整 Tiled GEMM 骨架 |

本节从算子 A 最简形态——<strong>残差相加 <code>out = x + y</code></strong>切入。在 BW100 上，仅修改每块线程数（`256 / 128 / 64`）：处理 1 行数据时三者耗时接近，但处理 128 行时，慢的版本耗时是快的 **3.45 倍**。下面先看代码到硬件的全链路，再定位这 3.45 倍差距的硬件根因。

## 2. 全景视角：一行模型代码如何落到 DCU 硬件上 {#_1-2-dcu-的物理硬件组织}

在 PyTorch、vLLM 或 SGLang 中写下 `out = x + y` 或 `torch.matmul` 后，指令会依次穿过软件栈到达硬件执行单元：

```text
PyTorch / vLLM / SGLang（out = x + y、RMSNorm、torch.matmul）
  ↓  分派至算子库（rocBLAS / lightop）或编译器（Triton：TTIR → TTGIR → LLVM IR）
设备端 ISA 机器指令（hipcc -save-temps 可导出可读的 .s 汇编文件）
  ↓  HIP / DTK / HSA 运行时打包启动参数为 AQL 包，写入硬件队列并触发 doorbell
命令处理器（Command Processor, CP）与派发器接收任务，将 Block 分派至各 CU
  ├─ 64 个 CU：Wave64 调度、SALU/VALU/SFU/MMAC 执行、SGPR/VGPR、64 KiB LDS、L1 缓存
  ├─ 片上互连与全卡共享 L2 缓存（BW100 为 8 MiB）
  └─ 显存控制器与片外 HBM 高带宽显存（BW100 为 64 GiB）
```

下面把视角聚焦到任务派发环节：命令处理器拿到一个 Grid 后，如何把成千上万个线程分给 64 个 CU？

## 3. 线程分组：从残差加法看 Grid、Block 与 Wave64 {#_1-软件任务与硬件位置}

<span id="_2-启动参数与向量加法"></span>

假设某 Transformer 层的隐藏维度为 `4096`（1 个 token 对应 4096 个数）。把 `128` 个 token 排成二维张量，形状就是 `128 × 4096`。做残差相加时，每个输出元素只依赖对应位置的两个输入元素，元素之间没有数据依赖。

在 HIP 程序中，把两个输入连续展开为一维数组 `a`、`b`，输出记为 `c`。每个线程处理一个下标 `i`，核心运算只有一行 `c[i] = a[i] + b[i]`（即向量加法）。

### Block 大小与 CU 分配

如果当前只处理 1 行输入（`4096` 个元素，例如 Decode 阶段 batch=1），共需 `4096` 个线程。硬件不会逐个派发零散线程，而是以 **Block** 为单位把任务分给 64 个 CU：

| 每 Block 线程数 | 提交的 Block 总数 | 同一时刻最多分配到多少个 CU |
|---:|---:|---:|
| 256 | `4096 ÷ 256 = 16` | 16 |
| 128 | `4096 ÷ 128 = 32` | 32 |
| 64 | `4096 ÷ 64 = 64` | 64 |

单看这张表，容易得出一个直觉假设：“把每块线程数缩小到 64，可以让 64 个 CU 全部参与计算，速度应该更快。”第 4 节会直接用 BW100 实测数据检验这个假设。

### 进入 CU 之后：Wave64 与全局下标

Block 被分派到某个 CU 后，硬件会按每 **64 个线程**编成一组，共享同一条指令流向前执行。这个硬件基本执行单位称为 **Wavefront**（简称 **wave**，HIP 接口中称 warp，BW100 的 `warpSize = 64`），其中每个线程位置称为一个 **lane**（编号 `0 ~ 63`）。

- 每块 `256` 线程 = `4` 个 wave，16 个 Block 合计 `16 × 4 = 64` 个 wave；
- 每块 `64` 线程 = `1` 个 wave，64 个 Block 合计同样是 `64 × 1 = 64` 个 wave。

改变 Block 大小**不会改变总计算量，也不会改变总 wave 数**，它改变的是 **Grid 内的 Block 总数** 以及 **每个 Block 包含的 wave 数**。

当元素总数不是 Block 大小的整数倍时（例如 `1000` 个元素、每块 `256` 线程），Block 数必须向上取整为 `ceil(1000 / 256) = 4`（共启动 `1024` 个线程），每个线程通过统一公式计算全局下标，并用边界判断屏蔽末尾多出的 24 个线程：

```cpp
// Block 起点 + 块内偏移 = 全局下标
const int i = blockIdx.x * blockDim.x + threadIdx.x;
// 拦截末尾越界的 24 个线程（1000..1023），防止越界读写
if (i < count) {
    c[i] = a[i] + b[i];
}
```

<MicroarchDiagram kind="mapping" />

**动手试一试：** 先选 `4096` 个元素，把每块线程数从 `256` 切到 `64`，观察 Block 数与总 wave 数的变化；再切回 `1000` 个元素，查看最后一个 wave 中有效线程的数量。

<WavePractice mode="launch" />

## 4. 实测解谜：调小 Block 为什么反而慢了 3.45 倍？ {#add-blocks}

下面在 BW100 上检验第 3 节的假设：固定同一个 FP32 残差加法 Kernel，每行 `4096` 个元素，测试 **1 行、128 行、8192 行**三种输入规模，只改变每块线程数（`256 / 128 / 64`）。下表同时列出 **Block 总数** 与 **折合每块耗时**（27 轮独立测量的中位数，单位微秒 `µs`）：

| 输入规模（逻辑读写量） | 每块线程数 | Block 总数 | BW100 实测耗时 | 折合每块耗时 | 相对 256 线程 |
|---|---:|---:|---:|---:|---:|
| **1 行**（48 KiB） | 256 / 128 / 64 | 16 / 32 / 64 | `2.99` / `2.94` / `2.93 µs` | — | 几乎持平 |
| **128 行**（6 MiB） | **256** | 2,048 | **9.616 µs** | 4.70 ns/块 | **1.00×** |
| **128 行**（6 MiB） | 128 | 4,096（2×） | 17.544 µs | 4.28 ns/块 | 1.82× 慢 |
| **128 行**（6 MiB） | 64 | 8,192（4×） | 33.172 µs | 4.05 ns/块 | **3.45× 慢** |
| **8192 行**（384 MiB） | **256** | 131,072 | **507.891 µs** | **3.87 ns/块** | **1.00×** |
| **8192 行**（384 MiB） | 128 | 262,144（2×） | 1011.786 µs | **3.86 ns/块** | **1.99× 慢** |
| **8192 行**（384 MiB） | 64 | 524,288（4×） | 2021.375 µs | **3.86 ns/块** | **3.98× 慢** |

### 两种完全不同的硬件瓶颈

按数据规模拆解因果链条，这组数据直接对应大模型推理中的两个典型问题：

1. **1 行数据时（48 KiB，约 2.93–2.99 µs）：Kernel 启动固定开销（Launch Overhead）主导**
   - 4096 个 FP32 元素的读写量仅 48 KiB，按 BW100 约 1.3 TB/s 显存带宽折算，理论数据传输仅约 `0.037 µs`；实测耗时接近 `3 µs`，绝大部分时间花在 CPU 构造 AQL 包、硬件队列唤醒与结束同步上。因此调整 Block 大小几乎没有收益。
   - **对大模型 Decode 的直接启示**：在 batch=1 或极小 batch 解码时，每一层 Transformer 都会连续触发多个短算子（残差加、RMSNorm、RoPE、KV 写入、激活函数）。如果每个短算子独立启动并各自付出 ~3 µs 固定开销，一个 60 层模型仅 Host 侧派发和 Kernel 启动就会累积数百微秒。解决此类瓶颈不能靠微调 Block 大小，而必须靠**算子融合**（减少启动次数，见 1.3）与 **HIP Graph**（把整步 Decode 的 Kernel 序列打包为静态图，摊薄 CPU 派发开销）。

2. **128 行 / 8192 行数据时（6 MiB / 384 MiB）：海量短命 Block 触发硬件分派速率上限**
   - 观察 8192 行数据：Block 总数从 `131,072 → 262,144 → 524,288`（精确 `1 : 2 : 4`），实测耗时同步从 `507.891 → 1011.786 → 2021.375 µs`（精确 `1 : 1.99 : 3.98`），**每多派发 1 个 Block，总耗时稳定增加约 `3.86 ns`**（128 行的增量斜率同样落在 `3.82–3.87 ns/块`）。
   - **因果链条**：这个标量加法 Kernel 每线程只执行“读 2 个 float → 加 1 次 → 写 1 个 float”，单个 Block 的执行周期极短。按 64 线程切块会产生 52.4 万个短命 Block，硬件 Block 分派器（CP / SPI）的派发速率（约每 3.86 ns 派发 1 块）先于显存带宽饱和，成为瓶颈；同时每个 64 线程 Block 仅含 1 个 wave，不利于直接铺满 CU 内部的 4 组 SIMD 单元（1.2 将进一步拆解）。
   - **反证与提速验证**：8192 行即便用到 256 线程，有效带宽仍只有 `384 MiB / 507.9 µs ≈ 793 GB/s`（仍受限于 `131,072` 块的派发速率）。在 BW100（DTK 26.04.1）上继续增大单块工作量，降低 Block 总数：
     - 改用 `512` 线程/块（Block 数减半至 `65,536`）：突破派发瓶颈，耗时降至 **`354.1 µs`（`1137 GB/s`）**；继续增至 `1024` 线程反而回升至 `386.2 µs`；
     - 改用 **`float4` 向量化 + `256` 线程/块**（每线程处理 4 个元素，Block 数再降至 `32,768` 且合并为 128-bit 访存指令）：耗时降至 **`305.0 µs`（`1320 GB/s`）**，比 64 线程标量版快 **6.6 倍**，真正跑满显存带宽。

::: tip BW100 实测红线 · Block 大小与单线程工作量选择

1. **必须为 `64`（Wave64）的整数倍**：设为 `65`、`129` 等非对齐值会造成尾波槽位空置，1.4 实测 `block=65` 比 `block=64` 慢 **2.21×**。
2. **常规算子从 `256`（4 wave）或 `512`（8 wave）起步**：既能直接覆盖单 CU 内的 4 组 SIMD，也能压低 Grid 内的 Block 总数，避开短命 Block 触发 ~3.86 ns/块的派发上限。
3. **单线程活太轻时，优先通过向量化（如 `float4`）或每线程多元素循环提高单块工作量**：既减少 Block 总数，又减少访存指令条数；注意单块过大（如 `1024` 线程）可能限制并发驻留的 Block 数，需以实测为准。

:::

::: details 复测方法与原始记录（243 条逐轮读数）

BW100（`gfx936`，64 CU，Wave64），DTK 26.04，DCC 25.10。2026-12-14 独立运行 3 次，每次每种配置测 9 轮并轮换顺序。每轮先单独校验全部输出，再预热 10 次，使用 HIP Event 计时（1 行和 128 行每轮连续启动 1000 次，8192 行每轮 100 次）。上表合并三个进程共 27 个读数取中位数，不含分配与主机拷贝开销。[下载 243 个逐轮读数及环境信息](/data/bw100-add-blocks.json)

:::

## 5. 动手实战 · 在 BW100 上跑通第一个 HIP 程序 {#动手运行}

<span id="一次-launch-怎么结束"></span>

CPU 端驱动一次 DCU 计算包含四个固定步骤：**拷贝输入到显存（`hipMemcpy`）→ 启动 Kernel（`hipLaunchKernelGGL`）→ DCU 分派到 CU 执行 → 等待完成（`hipDeviceSynchronize`）并拷回校验**。

```cpp
// dim3(4) 为 Block 数，dim3(256) 为每块线程数；中间两个 0 为动态 LDS 字节数与默认 stream
hipLaunchKernelGGL(tutorial_add, dim3(4), dim3(256), 0, 0,
                   device_a, device_b, device_c, 1000);
```

在已加载 DTK 环境的实验机上编译并运行 1000 元素示例。加上 `-save-temps` 可保留设备端 `.s` 汇编文件，下一节将直接用它核对边界掩码与寄存器分配。[实验环境检查](../labs/lab-setup.md)

```bash
git clone https://github.com/mantuoluozk/dcu-microarch-guide.git
cd dcu-microarch-guide/experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 -save-temps vector_add_tutorial.hip -o tutorial_add
./tutorial_add
```

BW100 实机输出：

```text
BW100 gfx936:sramecc+:xnack- | 4 blocks x 256 threads | wave size 64 | 1000 outputs verified, 24 untouched
```

`1000 outputs verified` 表示前 1000 个结果全部通过校验，`24 untouched` 说明末尾预留的 24 个越界位置保持初值 `-1` 未被误写。在同一目录下可复现第 4 节的 Block 大小耗时对照：

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx936 tutorial_add_blocks.hip -o add_blocks
./add_blocks > add-blocks.csv
```

### 带注释的完整 HIP 示例（`vector_add_tutorial.hip`）

<<< ../../experiments/vector_add_tutorial.hip{cpp}

::: details 查看 Block 大小对照源码（`tutorial_add_blocks.hip`）

<<< ../../experiments/tutorial_add_blocks.hip{cpp}

:::

## 6. 思考题 {#_5-思考题}

仍在 BW100 上处理 1000 个元素，每线程计算 1 个元素。如果把每 Block 的线程数改成 **128**，最少要启动几个 Block？每 Block 包含多少个 wave？最后一个 wave 有多少个有效线程？

::: details 查看答案

`ceil(1000 / 128) = 8`，需要 **8 个 Block**。`128 / 64 = 2`，每 Block 包含 **2 个 wave**。最后一个 Block 从全局下标 `7 × 128 = 896` 开始，共 104 个有效线程，其中最后一个 wave 从下标 960 开始，包含 **40 个有效线程**（`960..999`）。

:::

本节明确了任务如何分派进 CU。下一节进入 CU 内部，结合残差加法与 RMSNorm 的运算指令，拆解 SIMD、寄存器、执行路径以及 `if (i < count)` 在硬件上的真实执行机制。

[继续 1.2 · CU、Wavefront 与计算路径](../02-compute/cu-and-simt.md)
