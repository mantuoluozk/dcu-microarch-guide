---
outline: 2
pageClass: part-one
---

<script setup>
import TrialCompare from "../.vitepress/theme/TrialCompare.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.4 · 调度、流水线与 Roofline

在 BW100 [E09 GEMM 实测](../labs/lab07-triton-gemm-vs-rocblas.md)中，有一组非常反直觉的数据：
- `rocBLAS` 单个 Block 占用了满额 **`65,536 B`（64 KiB）LDS** 和 **`212` 个 VGPR**——这意味着每个 CU 同时只能驻留 **1 个 Block**，但它的算力高达 **`257.08 TFLOPS`**；
- 相比之下，把 Triton 基准的 `BK` 从 32 降到 16，VGPR 从 `144` 降到 `112`（资源压力明显减轻），甚至连 LDS 等待计数都下降了 29%，实测耗时反而从 `1.4120 ms` **变慢到 `1.4973 ms`**。

这两组现象说明：**“资源用得越少、Occupancy 越高就越快”并不成立。** 本节先给出 BW100 精确的资源驻留核算公式与红线，再拆解 TLP（多波切换）与 ILP（波内多独立链）的延迟隐藏机制，最后把 **算子 A（`Fused Add + RMSNorm`）** 与 **算子 B（`Tiled FP16 GEMM`，含 Prefill 与 Decode 两种形状）** 放到同一张 Roofline 图上，建立可复用的瓶颈定位方法。

::: info 先认识这几个词

- **驻留** wave 已经分配到 CU 上的寄存器、LDS 和调度槽位，正停留在 CU 内等待或执行（Residency）。
- **就绪** 某条指令所需的全部操作数已返回寄存器、依赖已解除，随时可以被调度器选中（Ready）。
- **发射** 调度器从就绪 wave 中选中一条指令送往执行单元（Issue）。
- **Occupancy** 占用率，当前驻留的 wave 数与单 CU 最大支持驻留 wave 数的比值。

:::

## 1. 一个 CU 最多能驻留多少 Block：四项资源联合封顶

Block 进入 CU 后，它申请的 LDS、VGPR、SGPR 和 wave 槽位会一直被独占，直到该 Block 全部执行完毕才释放。因此，单 CU 可同时驻留的 Block 上限由最先耗尽的那一项资源决定：

$$\text{Blocks/CU} = \min\big(\text{LDS 上限},\; \text{VGPR 上限},\; \text{SGPR 上限},\; \text{Wave 槽位上限}\big)$$

### 先统一 BW100（`gfx936`）的三层 wave 数量口径

阅读芯片文档与 profiler 报告时，必须严格区分以下三层口径（以 **BW100 / `gfx936`、DTK 26.04.1** 实测为准）：
1. **单拍物理发射上限：`4 wave/CU`**（1 个 CU 内含 4 组 SIMD，每时钟周期各发射 1 个 wave 的指令）。
2. **硬件/KFD 标称驻留上限：`40 wave/CU`**（HIP 运行时报告 `maxThreadsPerMultiProcessor = 2560`）。
3. **当前软件栈实测驻留封顶：`32 wave/CU`（`8 wave/SIMD`，`2048 线程/CU`）**。在 BW100 上运行极简 Kernel（`3 VGPR, 0 LDS`），无论是 HIP Occupancy API 还是硬件 `hw_id` 计数器，实际驻留均精确封顶在 **`32 wave/CU`**。

因此在本站所有 BW100 核算中，**实际驻留上限统一以 `32 wave/CU` 为准**（计算理论百分比时须注明分母是实测上限 32 还是标称上限 40）。

### 逐项核算四类资源上限

1. **LDS 容量限制（单 CU 总量 `64 KiB`）**：
   除法结果向下取整，即 `floor(64 KiB / LDS_per_block)`：

   | 每 Block 申请的 LDS | 单 CU 最多驻留 Block 数 | 若每块 256 线程（4 wave），对应 wave 上限 | 典型算子对应 |
   |---|---:|---:|---|
   | 0 ~ 16 KiB | 4（受限于 32 wave 槽位时最多 8） | 16 ~ 32 | `Fused RMSNorm`（E08 仅 32 B LDS） |
   | 32 KiB | 2 | 8 | 未越线的双缓冲 Tiled GEMM |
   | 32.5 ~ 64 KiB | **1** | 4 | E09 `rocBLAS`（64 KiB LDS）或越过 32 KiB 悬崖的双缓冲 |

   注意区分两个数值：1.3 中 `hipDeviceProp_t` 报告的 `sharedMemPerBlock = 64 KiB` 是单 Block 上限，而 BW100 单 CU 可供所有驻留 Block 瓜分的 LDS 总量同样是 `64 KiB`。

2. **VGPR 寄存器堆限制（BW100 实测物理堆 `192 KiB/SIMD` = `768 KiB/CU`）**：
   估算 VGPR 驻留不能直接套用其他架构的 `256 KiB/SIMD`。1 个 VGPR 为 4 字节，单线程硬上限为 `256 VGPR`（`1 KiB/线程`），单个满配 Wave64 占 `64 KiB`。在 BW100（DTK 26.04.1）上逐档扫描寄存器驻留台阶，反推出的物理 VGPR 堆精确锁死在 **`192 KiB/SIMD`**（每组 SIMD 最多同时容纳 3 个满配 256-VGPR wave）：
   - `≤ 89 VGPR` → `8 wave/SIMD`（`32 wave/CU`，触及软件栈封顶）
   - `105 VGPR` → `7 wave/SIMD`（`28 wave/CU`）
   - `137 VGPR` → `5 wave/SIMD`（`20 wave/CU`）
   - `256 VGPR` → `3 wave/SIMD`（`12 wave/CU`）

   对照 E09 两个真实 GEMM：`Triton 基准`（`144 arch_vgpr`，`8704 B` LDS，4 wave/Block）单凭 VGPR 就会把每 SIMD 驻留压到 5 wave 以下；而 `rocBLAS` 用了 `212 arch_vgpr` 且占满 `64 KiB` LDS，单 CU 只驻留 1 个 Block，却依然能跑出更高吞吐——原因在下一节拆解。

3. **SGPR 限制（单 wave 硬上限 `.sgpr_count = 100`）**：
   BW100 实测单 wave 用户可用 SGPR 为 `96`（含系统寄存器共 `100`）；SGPR 从 `93` 增至 `100` 会触发 `32 → 28 wave/CU` 的驻留台阶。一旦 SGPR 超限，编译器**不会将其溢出到 Scratch 显存，而是溢出到 VGPR 通道**，从而间接推高 VGPR 占用。

4. **Wave 槽位上限**：
   单 CU 最多驻留 `32` 个 wave。若每 Block 为 256 线程（4 wave），即使 LDS 与寄存器都接近 0，单 CU 最多也只能驻留 `32 / 4 = 8` 个 Block。

::: tip 区分三个常被混用的指标

- **理论驻留上限**：仅按资源静态算出的每 CU 最大 wave 数（例如 E04 横轴由 HIP occupancy API 给出，BW100 上 16 wave/CU 相对实测封顶 32 wave 为 50%，相对标称 40 wave 为 40%）。
- **实际驻留（Achieved Occupancy）**：执行期间 CU 内真实同时保有的 wave 数。如果 Grid 的 Block 总数太小（例如 Decode 阶段极小 Batch），连 64 个 CU 都分不满，实际驻留会远低于理论上限。
- **发射利用率**：可用发射周期中被实际用于发射指令的比例。即使 CU 住满了 32 个 wave，如果全部 wave 都在等长延迟显存返回，发射利用率依然很低。

:::

::: warning BW100 实测红线 · 寄存器溢出、`__launch_bounds__` 与波量化

1. **守住零寄存器溢出（`scr == 0` / `.vgpr_spill_count == 0`）**：单线程 VGPR 需求超过 `256` 时，编译器不会报错，而是静默将多余变量溢出（Spill）到位于 HBM 体系的 Scratch 内存，1 周期寄存器读写退化为几十到几百周期的 `scratch_load / scratch_store`。BW100 探针实测 `N_ACC=400` 重度溢出后算力从 `10.53 TFLOPS` 暴跌至 `0.46 TFLOPS`（**慢 `22.9×`**）。排查任何 Kernel 的第一动作就是检查 `.s` 的 `.vgpr_spill_count` 或 `hipprof` 的 `scr` 列。
2. **严禁盲目使用 `__launch_bounds__` 强压寄存器换 Occupancy**：在 BW100 上，对自然占用 `105 VGPR`（`7 blk/CU`，`10.47 TFLOPS`）的 Kernel 强行声明 `__launch_bounds__(256, 4..10)` 逼到 `8 blk/CU`，编译器被迫把 VGPR 硬压到 `64 ~ 24` 并产生重度溢出，性能反而暴跌 **`18× ~ 36×`**（跌至 `0.58 ~ 0.29 TFLOPS`）。
3. **避免尾波浪费（Block 必为 64 倍数）**：Block 设为 `65` 时硬件仍分配 2 个 Wave64（128 槽位），槽位利用率跌至 `50.78%`；BW100 实测 `block=65` 比 `block=64` 慢 **`2.21×`**，`block=129` 比 `block=128` 慢 **`1.38×`**。
4. **警惕 64 CU 波量化（Wave Quantization）**：BW100 共 64 CU。单 CU 跑 1 个大 Block（`block=1024`）时，启动 `64` 个 Block 刚好 1 轮完成（实测 `0.228 ms`）；**仅多出 1 个 Block 变为 `65` 个**，多出的 1 块被迫开启一整轮新波，耗时直接跳升至 **`0.430 ms`（慢 `1.89×`）**。在 Decode 小矩阵 GEMM 切分 Tile 时，若输出 Tile 总数略大于 64 的整数倍（如 65~72 块），同样会触发严重尾波浪费，常需通过 **Split-K** 拆大 Grid 或调整 Tile 尺寸消除。

:::

## 2. 时间片、三级流水线与延迟隐藏（TLP / ILP）

算清驻留上限之后，还要回答一个更本质的问题：**为什么多驻留几个 wave、或者在波内多发几条独立指令，就能把耗时压下来？** 这需要分清 GPU/DCU 上的两层“时间片”以及贯穿硬件到系统的三级流水线。

### 2.1 分清两层“时间片”：微观周期切换 vs 宏观服务调度

工程师常把 CPU 操作系统的“时间片”直觉带到 DCU 上，但两者在硬件机制上完全不同：
- **微观层（CU 内，单时钟周期级零开销切换）**：CPU 线程切换需要把寄存器压栈保存到内存、再恢复新线程上下文，耗时在微秒级，因此操作系统必须给每个线程分配毫秒级时间片。而在 DCU 的 CU 内部，所有驻留 wave（BW100 最多 `32 wave/CU`）的 SGPR 与 VGPR **全部物理常驻在寄存器堆内**（`192 KiB/SIMD`）。硬件调度器在<strong>每一个时钟周期（1 cycle）</strong>就能零切换开销地选中另一个已就绪的 wave 发射下一条指令。驻留数之所以受限于寄存器堆容量，正是为了换取这种周期级零开销切换。
- **宏观层（推理服务层，毫秒级调度时间片）**：面向线上多用户并发时，一个长提示词 Prefill 若一次性独占 64 CU 数百毫秒，会直接卡死同机其他请求的 Decode 响应。因此 SGLang / vLLM 在框架层通过 **Continuous Batching** 与 **Chunked Prefill**，把长 Prefill 切分成固定 token 数的毫秒级时间片，与 Decode 步交错下发（见 [优化方法论总纲](../00-plan/methodology.md)）。

### 2.2 三级流水线：一切优化本质上都在消除流水线气泡

从一条指令到整机推理，DCU 上同时叠加着三个时间尺度的流水线；任何一个环节因依赖或等待而停顿，都会留下空闲的**流水线气泡（Stall Bubble）**：

| 流水线层级 | 时间尺度 | 硬件 / 软件机制 | 气泡表现与本站实测对应 |
|---|---|---|---|
| **第 1 级：硬件指令流水线** | 1 ~ 数十周期 | 指令发射 → 执行 → 写回寄存器；后一条指令依赖前一条结果时被 Scoreboard 阻塞 | E07 测得单条 MMAC 依赖链约 `10 tick/指令`；1.2 测得 VALU 浮点与整数 `99.1%` 串行排队 |
| **第 2 级：计算-访存软件流水线** | 数百周期 | `HBM → LDS → VGPR → MMAC` 多级接力（1.3 双缓冲 + `s_waitcnt vmcnt(1)` 预取） | 计算单元空等下一块数据到达（E09 Triton 的 `SQ_WAIT_INST_LDS` 是 `rocBLAS` 的 50 倍以上） |
| **第 3 级：系统派发与通信流水线** | 微秒 ~ 毫秒 | Host CPU 派发流 vs DCU 执行流；多卡 TP/EP 通信流 vs 计算流 | Kernel 之间大片空转（[4.1 `Qwen3-8B`](../llm-opt/01-framework-profiling.md) 关闭 HIP Graph 时单步 Decode GPU 忙碌率仅 **`34.2%`**，开 Graph 提速 **`1.95×`**） |

### 2.3 填补第 1 / 2 级流水线气泡的两条路径（TLP vs ILP）与 GEMM 权衡

聚焦到 CU 内部，当某条加载或矩阵指令的结果尚未写回 VGPR、当前依赖链出现气泡时，硬件和编译器有两条互补的<strong>延迟隐藏（Latency Hiding）</strong>手段：

1. **线程级并行（TLP，跨 wave 周期级切换）**：当 Wave A 卡在 `s_waitcnt` 或指令依赖上时，调度器下一拍立刻切去发射同一 SIMD 上另一个已就绪的 Wave B。TLP 依赖足够高的 **Occupancy**（即足够多的驻留 wave）。
2. **指令级并行（ILP，同 wave 内发射多条独立指令）**：在同一个 Wave A 内，如果多条显存加载或多次乘加更新的是彼此独立的寄存器（例如提前预取下一块 Tile，或在 GEMM 中让同一个 wave 同时维护 `4` 或 `8` 组互不依赖的 MMAC 累加器），调度器无需等待前一条写回即可连续发射后续指令。ILP 通常消耗更多 **VGPR**。

<MicroarchDiagram kind="latency" />

这直接回答了开篇关于 GEMM 的两个问题：
- **为什么 `rocBLAS` 只驻留 1 个 Block（`212 VGPR`、`64 KiB LDS`）仍能跑出 `257.08 TFLOPS`？** 因为它把寄存器全部投入到更大的<strong>寄存器分块（Register Blocking）</strong>和独立的 MMAC 累加链中（高 ILP），同时用 64 KiB LDS 充分缓存 A/B 面板并完成高复用，即便单 CU 只有 1 个 Block，波内和块内已有足够多的就绪指令把 MMAC 与 LDS 管线填满。
- **为什么 Triton GEMM 把 `BK` 从 32 降到 16 后 VGPR 降了（`144 → 112`），反而变慢（`1.4120 → 1.4973 ms`）？** 缩小 `BK` 虽然减少了单轮 LDS 与寄存器压力，却把 `K=4096` 的外层循环分段数从 `128` 翻倍到 `256`，引入更多循环控制、地址更新和同步开销，而原本的瓶颈并不是 Occupancy 不足。

工程取舍原则很清晰：**在保证 `scr == 0`（零溢出）的前提下，高 Occupancy 只是隐藏延迟的手段之一；对计算密集型 GEMM，只要波内 ILP 与数据复用足以填满执行流水线，牺牲部分 Occupancy 换取更大的寄存器/LDS 分块往往收益更高。**

## 3. 动手实战 · 用 E04 量化 TLP 与 ILP 的互补边界 {#_3-动手实战-·-只改-lds-预留量}

下面通过 E04（`05_occupancy_and_ilp.hip`）直接验证 TLP 与 ILP 的消长关系。该实验让每个线程固定读取 64 个随机链节点（每跳地址依赖前一跳返回的值），通过**动态预留不同大小的 LDS**精确控制每 CU 的 wave 驻留上限（仅预留资源，循环体本身读全局内存），同时改变每个线程并行维护的**独立加载链数（1 / 2 / 4 / 8 条链）**。

先固定每线程 1 条链，只把动态 LDS 从 16 KiB 改到 32 KiB，在仓库根目录编译运行：

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 05_occupancy_and_ilp.hip -o 05_occupancy_and_ilp
./05_occupancy_and_ilp 1 16
./05_occupancy_and_ilp 1 32
```

第一个参数为独立加载链数（`1`），第二个参数为每 Block 预留的动态 LDS（KiB）。对照 `max_blocks_per_CU`、`max_waves_per_CU` 与 5 轮中位数耗时：

| 动态 LDS / Block | Block 上限 / CU | wave 上限 / CU | BW100 耗时中位数 |
|---|---:|---:|---:|
| 16 KiB | 4 | 16 | 约 0.121 ms |
| 32 KiB | 2 | 8 | 约 0.229 ms |

仅靠单链（低 ILP）时，把驻留上限砍半（16 → 8 wave/CU），TLP 同步减半，耗时几乎翻倍（`0.121 → 0.229 ms`）。

### 进阶阅读 · 独立加载链越多越好吗？ {#进阶阅读-·-增加同一个-wave-内的独立工作与-为何-vgpr-降了反而变慢}

把 64 个串行节点拆成 2 条 32 节点链、4 条 16 节点链或 8 条 8 节点链，单线程可同时发射多笔互不依赖的显存请求（提高 ILP）。在下方控件中分别切换 `48 KiB`（低驻留 4 wave/CU）与 `0 KiB`（高驻留 32 wave/CU），寻找各自的最优链数：

<TrialCompare experiment="E04" />

![BW100 独立加载链对照。4 wave/CU 的驻留上限下 8 条链最快，32 wave/CU 的驻留上限下 2 条链最快。](/data/bw100-20261118/figures/e04-occupancy-ilp.png)

BW100 完整交叉矩阵给出非常清晰的规律：
- **低驻留（`48 KiB` LDS，上限 `4 wave/CU`）**：TLP 严重不足，增加波内 ILP 收益巨大——8 条链把耗时从 `0.4560 ms` 压到 **`0.2278 ms`**（提速 `2.00×`）。
- **高驻留（`0 KiB` LDS，上限 `32 wave/CU`）**：TLP 已经足够隐藏延迟，**2 条链最快（`0.0569 ms`）**；继续加到 8 条链时，VGPR 从 `12` 涨到 `28` 且发射压力增大，耗时反而回升到 **`0.0806 ms`**。

这说明 ILP 并非越多越好，必须结合当前的实际驻留水平联合调优。[E04 方法与完整 PMC](../labs/lab04-occupancy-ilp.md)

::: tip 排查 Scratch（`scr > 0`）的标准顺序

看到 `hipprof` 报告 `scr > 0` 时，不要直接猜测溢出占比：
1. 先检查 `-save-temps` 导出的 `.s` 文件中 `.vgpr_spill_count` 与 `scratch_load / scratch_store` 指令数（局部数组动态索引也会使用私有内存 Scratch，不一定是寄存器溢出）；
2. 若确认由 VGPR 溢出引起，优先检查循环过度展开、过多并发累加器或人为限制过严的 `__launch_bounds__`。[LLVM 私有地址空间说明](https://llvm.org/docs/AMDGPUUsage.html#address-spaces)

:::

## 4. Roofline 模型：把双算子放到同一张图上定方向 {#_6-5-roofline-模型与-bw100-对照}

拿到一个新算子还没改代码前，怎样判断该先优化访存还是先优化计算？用 **Roofline 模型**计算算子的**计算强度（Arithmetic Intensity）**：

$$\text{计算强度} = \frac{\text{浮点运算总量（FLOPs）}}{\text{逻辑读写总字节数（Bytes）}}$$

在 Roofline 双对数坐标系中，横轴是计算强度，纵轴是可达算力，上限由两条线共同决定：
1. **斜线（带宽天花板）**：$\text{算力} = \text{实测带宽} \times \text{计算强度}$。
2. **水平线（计算天花板）**：按算子实际执行的指令路径选取对应峰值——标量/普通向量 FP32 算子看 **VALU**，半精度矩阵乘看 **MMAC**。
3. **交点（计算强度拐点）**：$\text{拐点} = \text{峰值算力} \div \text{实测带宽}$。拐点左侧为 **Memory-bound（访存受限）**，优先查搬运量、融合、合并度与向量化；拐点右侧为 **Compute-bound（计算受限）**，优先查 MMAC 指令生成、分块复用、LDS 冲突与指令流水。若实测点远低于两条线，则优先排查并行度不足（小 Grid / 波量化）、Launch 开销、分支发散或重度寄存器溢出。

![BW100 / gfx936 经验 Roofline 对照（逻辑字节口径）。MMAC FP16 经验上限 333.5 TFLOPS，VALU FP32 上限 20.2 TFLOPS，逻辑拷贝带宽 1.367 TB/s，拐点约 244 FLOPs/B。](/data/bw100-20261118/figures/bw100-roofline.png)

按 BW100 实测锚点计算两个拐点：
- **VALU FP32 拐点**：`20.21 TFLOPS / 1.367 TB/s ≈ 14.8 FLOPs/B`
- **MMAC FP16→FP32 拐点**：`333.49 TFLOPS / 1.367 TB/s ≈ 244 FLOPs/B`

把第一部分贯穿始终的两个算子（以及大模型推理的 Prefill / Decode 两种形态）放到同一张表里对照：

| 算子与典型形状 | 理论计算强度估算 | Roofline 区间 | 第一优先排查方向 |
|---|---:|---|---|
| **Residual Add**（FP32） | `1 FLOP / 12 B ≈ 0.083 FLOPs/B` | 极度 Memory-bound | `float4` 向量化、消除碎 Block 派发、与相邻算子融合 |
| **算子 A：`Fused RMSNorm`**（[E08](../labs/lab06-triton-lightop-rmsnorm.md)，FP16） | 每元素约 `5 FLOPs / 4 B ≈ 1.25 FLOPs/B` | Memory-bound（远在 14.8 左侧） | 融合消除中间 HBM 往返（E08 提速 `19.21×` 至 `1293.82 GB/s`）、Wave Shuffle 省 Barrier |
| **算子 B：Decode 小 `M` GEMM**（举例计算：`M=16, N=4096, K=4096` FP16） | 仅权重读取即 `32 MiB`，`2×16×4096² / (32 MiB) ≈ 16 FLOPs/B` | **Memory-bound**（跌回 244 左侧！） | 权重带宽利用率、W8A8/W4A16 量化减搬运量、Split-K 防 64 CU 波量化、小 `M` 专用 Tile |
| **算子 B：Prefill 大 `M` GEMM**（[E09](../labs/lab07-triton-gemm-vs-rocblas.md)，`4096³` FP16） | `2×4096³ / (3×4096²×2) ≈ 1365 FLOPs/B` | **Compute-bound**（远在 244 右侧） | 核对 `v_mmac` 生成、LDS Swizzle + 双缓冲、寄存器分块与 L2 `GROUP_M`（rocBLAS `257.08` vs Triton `97.33 TFLOPS`） |

这组对比揭示了大模型推理优化最核心的一条规律：**同一个线性层（`Linear`），在 Prefill 阶段是 Compute-bound，到了 Decode 阶段（`M` 很小）就会因为权重复用次数骤降而跨过 `244 FLOPs/B` 拐点，彻底退化为 Memory-bound。** 优化策略与 Kernel 选择必须按阶段区分。

::: info 逻辑字节口径与真实 HBM 流量口径

上图使用算法最少读写字节数和微基准有效带宽作经验参考。实际执行中，L2 缓存复用会降低物理 HBM 流量，而跨步访存、缓存驱逐或寄存器溢出则会放大物理流量。若需绘制精确的 HBM Roofline，应结合硬件 PMC 采集的真实 HBM 读写字节数与同一口径的带宽上限对照。[BW100 实测档案](../baselines/bw100-gfx936.md) · [Roofline 模型说明](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html#roofline-model)

:::

## 5. 回到 1.1：用 Occupancy API 排除“CU 装不下”的猜想 {#add-limits}

在 [1.1 的 128 行加法对照](../01-overview/software-stack.md#add-blocks)中，每块 256 / 128 / 64 线程都执行 `8192` 个 wave，但 64 线程版本慢了 **3.45 倍**。一个常见猜想是：“改成 64 线程后每块只有 1 个 wave，是不是受限于单 CU 最大 Block 数，导致驻留 wave 变少了？”

下面直接用 HIP Occupancy API 在 BW100 上验证。复制 `experiments/tutorial_add_blocks.hip` 为 `experiments/add_limits.hip`，在 `constexpr int sizes[] = {256, 128, 64};` 之后插入如下查询代码（末尾 `0` 表示动态 LDS 为 0）：

```cpp
    for (int threads : sizes) {
        int blocks = 0;
        HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, residual_add, threads, 0));
        int waves = blocks * (threads / prop.warpSize);
        std::printf("%d threads: %d blocks/CU, %d waves/CU\n",
                    threads, blocks, waves);
    }
    return 0;
```

编译运行：

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx936 add_limits.hip -o add_limits
./add_limits
```

将 BW100 查询结果与 1.1 实测耗时并列：

| 每块线程数 | 每 CU Block 上限 | 每块 wave 数 | 每 CU wave 驻留上限 | 128 行实测耗时 |
|---:|---:|---:|---:|---:|
| 256 | 8 | 4 | **32** | `9.616 µs` |
| 128 | 16 | 2 | **32** | `17.544 µs` |
| 64 | 32 | 1 | **32** | `33.172 µs` |

结果完全排除了“CU 装不下”的猜想：**三种配置的理论驻留上限都是实测封顶的 `32 wave/CU`**。结合 [1.1 第 4 节](../01-overview/software-stack.md#add-blocks) 8192 行耗时精确按 Block 数量 `1 : 1.99 : 3.98` 线性增长（每多派 1 块固定增加约 `3.86 ns`），根因被锁定为极短 Kernel 拆成海量单 wave 碎 Block 后触发的**硬件 Block 派发吞吐上限与单 wave SIMD 填满劣势**。如需进一步拆分硬件级等待来源，可进入第二部分结合 [hipprof PMC 计数器](../profiling/02-hipprof-and-parser.md) 验证。

## 6. 思考题

在 BW100（每 CU 64 KiB LDS，实测封顶 32 wave/CU）上运行一个 `256` 线程/块（4 wave/块）的 Kernel。仅看 LDS 约束，把每 Block 的 LDS 用量从 **16 KiB** 提高到 **32 KiB**，单 CU 的 Block 与 wave 驻留上限分别怎么变化？能否仅凭驻留上限下降断定耗时一定会变慢？

::: details 查看答案

仅看 LDS，单 CU Block 上限从 `64 / 16 = 4` 降为 `64 / 32 = 2`，对应 wave 上限从 **16 降为 8**。不能仅据此断定性能一定下降：如果额外的 LDS 用于双缓冲或更大矩阵 Tile 复用，降低了 HBM 流量并提升了波内 ILP（前提是不触发 VGPR Spill），端到端耗时反而可能缩短，必须结合实测计时与 PMC 判断。

:::

算子 A（`Fused Add + RMSNorm`）的访存、规约与 Roofline 已经全部闭环。下一节进入算子 B（`Tiled FP16 GEMM`）的计算核心：拆解 `v_mmac` 矩阵乘加指令的 64-lane 协作布局、VGPR 打包规则，并把 1.3 的 LDS 分块、1.4 的寄存器累加器与 1.5 的 MMAC 拼成一个完整的 Tiled GEMM 执行骨架。

[继续 1.5 · MMAC 矩阵乘加与 Tiled GEMM 解剖](../02-compute/mmac.md)
