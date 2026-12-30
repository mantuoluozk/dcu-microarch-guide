---
outline: 2
pageClass: part-one
---

<script setup>
import TrialCompare from "../.vitepress/theme/TrialCompare.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.3 · 数据路径、缓存与同步

同样的逻辑读写量，访问方式不同，在 DCU 上的耗时可以相差十几倍。在大模型推理中，两类代表算子会分别撞上存储体系的不同环节：
- **算子 A（`Fused Add + RMSNorm`）**：每个元素只做少量算术运算，性能受限于 **HBM 搬运次数、合并访存、向量化**，以及行规约时的 **Wave Shuffle 与 Block 同步**。
- **算子 B（`Tiled FP16 GEMM`）**：同一块输入矩阵和权重矩阵会被重复乘加几十到上百次，性能受限于 **LDS 分块复用、Bank Conflict、双缓冲流水线**，以及 **8 MiB L2 缓存命中率**。

本节先理清 DCU 的物理存储层级与一次显存加载汇编，再用这两个具体算子依次拆解全部关键访存与同步机制，最后在 BW100 上实测出 L1 缓存容量的真实延迟拐点。

::: info 先认识这几个词

- **HBM** 高带宽片外显存，容量大（BW100 为 64 GiB），模型权重、激活张量与 KV Cache 默认存放在此。
- **L1 缓存** 位于每个 CU 内部的硬件自动缓存，容量小、延迟低，用于暂存近期访问的显存数据与指令。
- **L2 缓存** 全卡所有 CU 共享的片上二级缓存（BW100 为 8 MiB），衔接各 CU 与片外 HBM。
- **LDS** 本地数据共享存储（Local Data Share），位于每个 CU 内部、由程序显式分配的片上存储（BW100 每 CU 64 KiB），用于同一 Block 内的数据复用与线程交换。

:::

## 1. 存储层级、物理归属与 BW100 容量

在 DCU 上需要区分两个概念：**张量逻辑上存放在哪里**（片外 HBM），以及**执行读取指令时数据实际从哪一层返回**（命中 L1/L2 则直接片上返回，未命中才访问 HBM）。下图展示各存储单元在芯片上的物理归属与层级关系：

<MicroarchDiagram kind="chip-memory" />

| 存储层级 | 物理位置与可见范围 | 主要用途与同步边界 |
|---|---|---|
| **主机内存（Host）** | CPU 侧系统内存 | 存放初始输入与校验结果，经由 `hipMemcpy` 在 CPU 与 DCU 间传输 |
| **寄存器（VGPR / SGPR）** | CU 内各 SIMD 专属，线程私有 / 全波共用 | 存放当前操作数与中间结果；同一 Wave64 内可通过 Shuffle 指令直接交换 VGPR 数据 |
| **LDS（64 KiB/CU）** | **每个 CU 内部**，按 Block 独立分配 | **同一 Block 内线程数据复用与交换**（配合 `__syncthreads()` 同步）；不同 Block 互不可见，同一 CU 上所有驻留 Block 的 LDS 总和不得超过 64 KiB |
| **L1 缓存（32K / 16K）** | **每个 CU 内部**，全 CU 共用 | 硬件自动缓存近期显存访问；**不用于线程间同步** |
| **L2 缓存（8 MiB）+ HBM（64 GiB）** | **全卡 64 个 CU 共享**（L2 片上，HBM 片外） | 存放全部全局张量；跨 Block / 跨 CU 数据交换需通过全局原子操作，或拆分为先后两个 Kernel 经由 L2/HBM 同步 |

<MicroarchDiagram kind="pyramid" />

<MicroarchDiagram kind="memory" />

::: info BW100（`gfx936`）KFD 驱动报告的精确缓存规格与单位约定

本站容量统一采用二进制单位（`1 KiB = 1024 B`，`1 MiB = 1024 KiB`）；带宽与算力遵循行业惯例采用十进制单位（`1 GB/s = 10⁹ B/s`，`1 TFLOPS = 10¹² FLOPs/s`）。

在 BW100 上查看 Linux KFD 拓扑明细，可以看到两类独立的 L1 数据缓存：

| BW100 驱动报告项 | 单条目容量 | 条目数 | 对应硬件路径 |
|---|---:|---:|---|
| L1 数据缓存（向量） | **32 KiB** | 64 | 对应 64 个 CU，服务向量访存（`global_load`） |
| L1 数据缓存（标量） | **16 KiB** | 64 | 对应 64 个 CU，服务标量访存（`s_load`） |
| L1 指令缓存 | **32 KiB** | 64 | 对应 64 个 CU，存放待取指的设备端 ISA 指令 |
| L2 数据缓存 | **8 MiB** | 1 | 全卡 64 个 CU 共享同一块二级缓存 |

向量 L1 与标量 L1 分别服务不同访存路径，**不可将 `16 + 32` 简单相加视为 48 KiB 统一 L1**；第 5 节的指针追踪实验会直接验证标量在 `16 → 24 KiB`、向量在 `32 → 48 KiB` 分别出现延迟跳升。此外，单 CU 的 **64 KiB LDS** 与上述自动缓存物理独立。[E06 完整结果](../labs/lab08-memory-latency-ladder.md)

:::

## 2. 逐词拆解一次显存加载汇编 {#跟一条加载指令}

在写优化前，先看懂一次普通显存读写在 BW100 上对应哪些指令。1.1 中的 `c[i] = a[i] + b[i]` 编译为 `.s` 汇编后，核心数据流只有 5 条指令（省略地址偏移计算）：

```asm
global_load_dword  v4, v[2:3], off    ; ① 按 64 位地址 v[2:3] 从显存读 4 字节(a[i])至 v4
; 此处省略把 v[2:3] 更新为 b[i] 地址的指令
global_load_dword  v2, v[2:3], off    ; ② 按更新后的地址从显存读 4 字节(b[i])至 v2
s_waitcnt          vmcnt(0)           ; ③ 等待前面发出的全部向量显存请求返回完成
v_add_f32_e32      v2, v4, v2         ; ④ 执行 FP32 加法：v2 = v4 + v2（最左侧为目标寄存器）
global_store_dword v[0:1], v2, off    ; ⑤ 将 4 字节结果 v2 写回显存地址 v[0:1](c[i])
```

关键字段含义：
- **`dword`**：32 位（4 字节），对应 1 个 `float`。
- **`v[2:3]` / `v[0:1]`**：64 位全局显存地址占用 2 个连续的 32 位 VGPR；`off` 表示不使用额外标量基址偏移。
- **`s_waitcnt vmcnt(0)`**：DCU 的向量访存指令是异步发射的——硬件为每个 wave 维护在途请求计数器 `vmcnt`（Vector Memory Count），每发出 1 条向量显存指令计数加 1，数据返回写进 VGPR 后减 1。因此第 ① 条发出后可以立刻发第 ② 条；直到第 ④ 条加法需要使用 `v4` 和 `v2` 前，才用 `s_waitcnt vmcnt(0)` 阻塞当前 wave，直到所有在途显存加载全部完成。
- **VMEM vs SMEM**：64 个 lane 各自按不同地址读取使用 `global_load_*`（向量访存 VMEM，结果进 VGPR）；如果全波 64 个线程读取完全相同的地址，编译器可生成 `s_load_*`（标量访存 SMEM，走 16 KiB 标量 L1，结果进 SGPR）。

## 3. 算子 A 拆解（`Fused Add + RMSNorm`）：压榨 HBM 带宽与行规约 {#_6-写高性能-kernel-绕不开的三大访存优化}

现在把镜头拉回大模型每层都会执行的 **Fused Residual Add + RMSNorm**。假设输入张量形状为 `8192 × 4096`（FP16，单个张量占 `64 MiB`），典型实现是让 **1 个 Block 负责 1 行（4096 个元素）**。这个算子自然会依次触发三项访存与同步优化：

### 3.1 合并访存与 `float4` 向量化加载

当 1 个 Block 内的线程读取同一行 `x[row, 0..4095]` 时：
- **合并访存（Coalescing）**：相邻 lane（`lane 0, 1, 2...`）访问连续内存地址，硬件将整个 Wave64 的请求合并为极少数连续的 64 B Cache Line 传输，几乎不浪费带宽。反之，如果发生跨步访问（例如按列读取行主序矩阵，步长 `stride=32`），64 个 lane 的地址分散到大量不同 Cache Line 中，硬件被迫从 HBM 搬回大量未使用的冗余字节，有效带宽断崖下跌。

<TrialCompare experiment="E01" />

- **向量化宽指令（`float4` / 128-bit）**：默认 `global_load_dword` 每线程每次只搬 4 字节；若地址 16 字节对齐，改为 `float4`（或 8 个 FP16）后，编译器生成 `global_load_dwordx4`（单指令 128-bit），将访存指令数降为原来的 `1/4`。在 BW100 [E01 对照](../labs/lab01-memory-coalescing.md)中，相同逻辑读写量下，每线程 4 次标量读写为 `1094.63 GB/s`，改用 `float4` 提速至 **`1367.01 GB/s`**。

### 3.2 算子融合：省去中间张量的 HBM 往返

计算 RMSNorm（`8192 × 4096` FP16）时，如果用普通 PyTorch 表达式拆成 `mul → mean → add → rsqrt → mul → mul` 逐个启动 Kernel，每一步都必须把 `64 MiB` 的中间张量写回 HBM，再由下一个 Kernel 重新读回。

将全部步骤（以及前序的 Residual Add）融合成单个 Kernel 后，线程只从 HBM 读 1 次输入进 VGPR，所有中间值留在寄存器内完成计算，最后只写回 1 次结果。按最小读写量折算，纯 RMSNorm 的理论 HBM 流量可压缩至 `2 × 64 MiB ≈ 134.2 MB`。在 BW100 [E08 实测](../labs/lab06-triton-lightop-rmsnorm.md)中：

| `8192 × 4096` FP16 RMSNorm 实现 | 平均耗时 (ms) | 有效带宽 (GB/s) | 相对加速比 |
|---|---:|---:|---:|
| PyTorch 非融合拆解 | `1.9925` | `67.36` | `1.00×` |
| `lightop.fused_rms_norm_contiguous` | `0.1139` | `1178.54` | **`17.49×`** |
| **Triton 融合 Kernel** | **`0.1037`** | **`1293.82`** | **`19.21×`** |

Triton 融合版已把有效带宽拉到 `1293.82 GB/s`，非常接近 E01 实测的拷贝带宽上限（`1367.01 GB/s`）。

### 3.3 行规约与三种同步等待：Wave Shuffle + 极简 LDS {#区分三种等待}

RMSNorm 必须把整行 4096 个元素的平方累加成一个标量 `var`。假设 1 个 Block 有 256 个线程（4 个 Wave64）或 512 个线程（8 个 Wave64），每个线程先在 VGPR 内累加自己负责的若干列，随后必须跨线程汇总得到整行总和。这里面临两套同步方案的取舍：

1. **纯 LDS 树状规约（传统写法）**：全部线程把局部和写入 `__shared__` 数组，随后按 `128 → 64 → 32 → 16 → 8 → 4 → 2 → 1` 逐层折半累加。由于同一 Block 内不同 wave 的执行进度相互独立，每一层读写之间都必须插入 Block 屏障 `__syncthreads()`（对应 ISA 中的 `s_waitcnt lgkmcnt(0)` + `s_barrier`），在 E05（256 线程）中需要 `1024 B` LDS 和 **9 次** `__syncthreads()`。
2. **Wave64 `__shfl_down` + 1 次 LDS 汇总（推荐写法）**：
   - 先在每个 Wave64 内部通过寄存器级指令 `__shfl_down` 完成 `32 → 16 → 8 → 4 → 2 → 1` 规约——**不经过 LDS，也不需要任何屏障**；
   - 再让每个 wave 的 `lane 0` 把各自的部分和写入仅占几十字节的 LDS（例如 E08 Triton 编译出的 `num_warps=8` 汇编显示 `shared=32` 字节、`permute/dpp=1`、仅 `2` 次 `s_barrier`），做 **1 次** `__syncthreads()` 后由 Wave 0 完成最后汇总。
   - **收益边界**：在 `8192 × 4096` 大行规约中，因为 HBM 读取占大头，E05 完整 Kernel 提速约 `1.06×`（`0.1357 → 0.1286 ms`）；在纯规约或小行宽（如 FlashAttention 的 Online Softmax 多轮规约）场景下，BW100 探针实测 `Wave64 __shfl_down + LDS` 比纯 LDS 树规约快 **`1.81×`**。[E05 实验详情](../labs/lab05-wave-shuffle-reduction.md)

写跨线程同步代码时，必须严格区分 DCU 上的三种“等待”，三者作用范围完全不同：

| 谁在等 | 等待对象 | 代码 / 汇编形式 |
|---|---|---|
| **单个 wave** | 等自己前面发出的异步加载返回到寄存器 | `s_waitcnt vmcnt(0)`（等全局显存 VMEM）；`s_waitcnt lgkmcnt(0)`（等 LDS / 标量加载） |
| **同一 Block 的所有线程** | 等同块其他 wave 到达屏障，确保 LDS 写入对全块可见 | `__syncthreads()`（对应 `s_barrier`） |
| **CPU（Host）** | 等提交给 DCU 的整个 Kernel 执行完毕 | `hipDeviceSynchronize()` |

::: warning `__syncthreads()` 的死锁红线

`__syncthreads()` 必须由同一个 Block 内的**所有线程共同到达**，绝不能放在只有部分线程满足条件的 `if` 分支内；否则未进入分支的线程不会触发屏障，导致同步挂死或数据竞态。安全写法是用三目运算符处理越界填充，全员过门后再消费 LDS 数据：

```cpp
__shared__ float tile[128];
int t = threadIdx.x;
tile[t] = (t < count) ? a[t] : 0.0f;
__syncthreads();               // 全 Block 128 个线程全部到达此屏障
if (t == 64) out[0] = tile[0]; // 此时读取 tile[0] 安全可见
```

:::

## 4. 算子 B 拆解（`Tiled FP16 GEMM`）：LDS 复用、Bank Conflict 与双缓冲

把视角转向线性层矩阵乘法 `D(M×N) = A(M×K) × B(K×N)`。

**为什么 GEMM 必须先搬进 LDS 再算？** 举例计算一个常见的分块规格：1 个 Block 负责计算 `128 × 128` 的输出块 `D_tile`，沿 `K` 维每次切取长度 `BK = 32` 的面板 `A_tile (128×32)` 和 `B_tile (32×128)`：
- 把这两块 FP16 数据从 HBM 加载进 LDS，总字节数为 `(128×32 + 32×128) × 2 B = 16 KiB`；
- 利用这 `16 KiB` 数据，Block 完成 `2 × 128 × 128 × 32 = 1,048,576` 次浮点运算——每个加载进来的元素平均被**复用 128 次**，局部计算强度达到 `64 FLOPs/B`（相比直接从 HBM 逐元素读取，外存流量下降两个数量级）。

一旦在 GEMM 中大规模使用 LDS 和 L2，三个决定成败的微架构细节会立刻暴露出来：

### 4.1 LDS Bank Conflict 与 Padding / XOR Swizzle

BW100 的 LDS 在物理上划分为 **32 个独立的存储体（Bank 0 ~ Bank 31）**，按 4 字节（1 个 `dword`）交错编址，映射规则为：

$$\text{bank\_id} = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32$$

硬件按每 32 个 lane 为一组发射 LDS 访问请求：
- 若 32 个 lane 访问的是 **32 个不同的 Bank**，或所有 lane 访问**完全相同的地址**（触发硬件 **Broadcast 广播**），请求在 1 拍内完成，零冲突；
- 若有 `k` 个 lane 访问了**同一个 Bank 里的不同地址**，硬件无法在同一周期并发读写同一存储体，必须串行拆成 `k` 拍完成（即 `k` 路 Bank Conflict）。

**GEMM 中为何极易撞出 32 路冲突？** 为便于直观演示 4 字节 Bank 映射，先以 32 位元素为例：假设在 LDS 里按行主序存放了 `float tile[32][32]`（第 0 行占下标 `0..31`，第 1 行占 `32..63`，以此类推）：
- 写入或按行读取第 0 行（下标 `0, 1, 2, ..., 31`）：对 32 取余依次为 `0..31`，零冲突；
- 在矩阵乘法中按列读取第 0 列（下标 `0, 32, 64, ...`）：对 32 取余**全部等于 `0`**，32 个请求全部串行堵在 Bank 0。

> **FP16 Tiled GEMM 映射提示**：FP16 每个元素仅 2 字节，1 个 4 字节 Bank 存放 **2 个相邻 FP16**（行宽 64 个 FP16 才跨满 32 个 Bank）；若配合 `ds_read_b128`（单线程 16 字节 = 4 Bank），行尾加 Padding 还必须按 8 个 FP16（16 B）对齐才能保住 128-bit 对齐，进一步放大 LDS 占用——这也是工程上在 FP16 双缓冲 GEMM 中更推荐 **XOR Swizzle** 的核心原因。

在 BW100 [E02 只读实测](../labs/lab02-lds-bank-conflict.md)中，32 路冲突耗时 `3.2678 ms`，比 1 路无冲突（`0.8224 ms`）慢 **`3.97×`**，对应 PMC 计数器 `SQ_LDS_BANK_CONFLICT / SQ_INSTS_LDS` 从 `0.00` 飙升至 `61.02`（旧版读写混合循环下最高曾测得 `19.62×` 劣化）。

<MicroarchDiagram kind="swizzle" />

消除冲突有两种标准工程手段，二者存在明确的空间与指令取舍：

| 消冲突方案 | 地址变换方式 | BW100 E02 实测耗时 / 冲突 | 代价与取舍 |
|---|---|---|---|
| **Padding（行尾填充）** | 将 `tile[32][32]` 声明为 `tile[32][33]`，第 0 列下标变为 `0, 33, 66...`，对 32 取余错开为 `0, 1, 2...` | `0.8211 ms` / 冲突归 `0` | 实现最简单，但会**增加 LDS 占用量**；在接近 32 KiB 驻留台阶时可能直接把单 CU 驻留 Block 数砍半 |
| **XOR Swizzle（异或重排）** | 存第 `row` 行第 `col` 列时改写入 `(row, col ^ row)`，第 0 列在不同行映射到 `0^0=0, 0^1=1, 0^2=2...` | `0.8214 ms` / 冲突归 `0` | **零额外 LDS 开销**，最适合双缓冲大 Tile GEMM；仅增加极轻量整数异或指令 |

此外，从 LDS 读入寄存器时同样应尽量使用 128-bit 宽指令（`ds_read_b128`）：BW100 探针实测 `ds_read_b128` 片上带宽达 **`18.39 TB/s`**，比 32-bit `ds_read_b32`（`3.92 TB/s`）快 **`4.69×`**。

### 4.2 双缓冲流水线与 32 KiB LDS 悬崖

如果 GEMM 的 K 维循环按“从 HBM 读 `tile[k]` 到 LDS → `__syncthreads()` → 从 LDS 读并算 MMAC → 再读 `tile[k+1]`”顺序执行，计算单元在每轮加载期间都要空等几百个周期的显存延迟。

**双缓冲（Double Buffering）** 在 LDS 中开辟两份等大缓冲区 `buf[0]` 与 `buf[1]`：当 wave 正在消费 `buf[0]` 做矩阵乘加时，提前发出下一段 `tile[k+1]` 的显存加载（利用 `s_waitcnt vmcnt(1)` 允许最新 1 批显存请求在途飞行，仅等待上一批完成），实现访存与计算重叠：

<MicroarchDiagram kind="pipeline" />

::: warning BW100 实测红线 · 双缓冲的 32 KiB 驻留悬崖

双缓冲并非无条件提速，它会把单个 Block 的 LDS 占用直接翻倍。BW100 每个 CU 总计只有 **64 KiB LDS**：
- 若单 Block LDS 控制在 `≤ 32 KiB`，一个 CU 可同时驻留 **2 个 Block**；
- 一旦开启双缓冲或叠加 Padding 后超过 `32 KiB`（哪怕仅多出 `512 B` 达到 `33,280 B`），单个 CU 的驻留上限立刻从 2 Block 跌至 **1 Block**。

在 BW100（DTK 26.04.1）零寄存器溢出的 FP32 GEMM 探针中，双缓冲 LDS 从 `32,768 B` 增至 `33,280 B` 后，实测耗时直接变慢 **`1.75×`**。在下一节 [1.4 调度与占用率](../04-scheduling/occupancy-and-roofline.md) 中，我们会定量核算 LDS、VGPR 与 Occupancy 的联合约束。

:::

### 4.3 保护 8 MiB 全卡共享 L2（`GROUP_M` 与非临时加载）

当 64 个 CU 同时运行 GEMM 或 Decode 算子时，全卡共享的 **8 MiB L2 缓存**能否命中直接决定实际 HBM 流量：
- **GEMM 的块调度重排（`GROUP_M`）**：如果 64 个 CU 按行顺序把 `D` 的整行 Tile 铺开，各 CU 各自拉取不同的 `B` 矩阵列，极易把 8 MiB L2 冲刷干净。在 BW100 [E09 GEMM 消融](../labs/lab07-triton-gemm-vs-rocblas.md)中，将块分组参数 `GROUP_M` 从 `1` 改为 `8`（让同时执行的 Block 在二维邻域内复用相同的 `A` 行与 `B` 列），L2 命中率（TCC 命中率）从 **`75.0%` 升至 `86.6%`**（TCC miss 从 `640 万` 降至 `343 万`），整体耗时缩短 `3.5%`。
- **防止冷权重挤出热激活（Non-temporal Load）**：在大模型推理中，如果 `2 MiB` 的高频复用激活张量与 `64 MiB` 的一次性扫描权重共享 `8 MiB` L2，普通加载会把热激活全部挤出 L2（BW100 探针实测耗时从 `0.205 ms` 恶化至 `0.408 ms`）。对只用一次的冷权重改用流式非临时加载 `__builtin_nontemporal_load`（在 ISA 上标记 `glc slc`，减少对 L2 的污染），实测可将耗时拉回 **`0.326 ms`（提速 `1.25×`）**。

## 5. 动手实战 · 查 KFD 缓存拓扑并实测 L1 容量拐点

### 第一步：查询当前机器的 KFD 缓存拓扑

在具备 KFD 拓扑接口的 Linux DTK 环境中，先用 `rocminfo` 找到 BW100（`gfx936`）对应的 `Node` 编号（假设为 `8`），执行以下命令核对第 1 节表中的 L1/L2 容量明细（`type 9` 为数据缓存，`type 10` 为指令缓存，`size` 单位为 KiB）：

```bash
rocminfo
node=8
grep -h -E '^(level|size|type) ' /sys/class/kfd/kfd/topology/nodes/"$node"/caches/*/properties |
  paste - - - | sort | uniq -c
```

### 第二步：用指针追踪实测 16 KiB 与 32 KiB 延迟台阶

`07_memory_latency_ladder.hip` 让单线程沿打乱顺序的地址环连续跳转读取（下一次读取的地址依赖本次读取返回的值，从而彻底消除并发隐藏，暴露真实访存延迟）。只改变工作集覆盖的总容量，观察超出 L1 时的单跳延迟跳升：

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 07_memory_latency_ladder.hip -o 07_memory_latency_ladder
./07_memory_latency_ladder 16 42 64 scalar
./07_memory_latency_ladder 24 42 64 scalar
./07_memory_latency_ladder 32 42 64 lane
./07_memory_latency_ladder 48 42 64 lane
```

四个参数依次为：工作集大小（KiB）、随机环种子 `42`、相邻节点间距 `64 B`，以及加载路径（`scalar` 走标量 `s_load`，`lane` 走向量 `global_load`）。对比 5 轮中位数 `clock64_ticks_per_hop`：

| 加载路径 | L1 内工作集 | 超出 L1 工作集 | BW100 复测中位数 |
|---|---:|---:|---:|
| 标量加载（`scalar`） | 16 KiB | 24 KiB | 约 **58 → 220** tick/跳 |
| 向量加载（`lane`） | 32 KiB | 48 KiB | 约 **153 → 285** tick/跳 |

两个延迟跳升区间与第 1 节 KFD 报告的 `16 KiB` 标量 L1、`32 KiB` 向量 L1 完全吻合。更大工作集（跨越 `8 MiB` L2 进入 HBM）的完整扫描见 [E06 延迟阶梯实验](../labs/lab08-memory-latency-ladder.md)。

## 6. 思考题

1. 在 `Fused Add + RMSNorm` 中，Wave A 把本波部分和写入 LDS，Wave B 要读取该值完成最终汇总。如果只让 Wave A 等待自己的写指令完成，Wave B 能否安全读取？
2. 在 `Tiled FP16 GEMM` 中，为了消除 LDS Bank Conflict 而把 `tile[32][32]` 改成 `tile[32][33]`（Padding），什么情况下这种改法反而可能导致性能倒退？

::: details 查看答案

1. 不能。Wave B 与 Wave A 执行进度独立，可能比 Wave A 更早执行到读取指令。必须在写入和读取之间让全 Block 共同执行 `__syncthreads()`，确保所有 wave 都完成写入且内存可见后再读取。
2. 当单 Block 的原始 LDS 用量刚好贴近 `32 KiB`（例如双缓冲场景）时，Padding 增加的额外字节会令单 Block LDS 超过 `32 KiB`，触发单 CU 驻留上限从 2 Block 跌至 1 Block 的悬崖；此时应改用零额外空间占用的 **XOR Swizzle**。

:::

现在我们知道了单次显存加载需要等待几十到几百周期，也看到了 GEMM 开启双缓冲或增大寄存器分块会压缩单 CU 可驻留的 Block 数。下一节定量拆解 **Occupancy、寄存器堆容量、延迟隐藏与 Roofline 模型**，回答“什么时候该追高 Occupancy，什么时候宁可压低 Occupancy 换更大分块”。

[继续 1.4 · 调度、流水线与 Roofline](../04-scheduling/occupancy-and-roofline.md)
