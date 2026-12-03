---
outline: 2
---

<script setup>
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.4 · 调度、Occupancy 与延迟隐藏

一个 wave 在等数据时，CU 可以选择其他就绪的 wave。要理解什么时候有工作可做，需要同时看能驻留多少 wave、当前指令的依赖，以及执行资源是否可用。

::: info 先认识这几个词

**驻留**表示一组工作已经分到 CU，并占用执行所需资源。**就绪**表示这条指令的依赖满足，并具备发射条件。**Occupancy**（占用率）用硬件支持的最大驻留 wave 数作为参照，衡量能驻留或实际驻留多少 wave。

:::

## 1. CU 最多能驻留多少 Block

Block 需要 wave 驻留槽位、一定数量的寄存器，以及程序申请的 LDS。单个资源通常给出一个上限，整体还要同时满足其他资源约束。先只考虑 LDS。1.3 的 64 KiB 是设备报告的单 Block 申请上限，决定一次申请能否满足这一项限制。下面估算同时驻留多少个 Block，需要用整个 CU 可供分配的 LDS 容量除以每个 Block 的申请量，结果向下取整。

| 每 Block 申请的 LDS | 假设每 CU 有 64 KiB LDS，可容纳的 Block 数 |
|---|---:|
| 16 KiB | 4 |
| 32 KiB | 2 |
| 48 KiB | 1 |

VGPR、SGPR 或 LDS 的用量跨过一个硬件分配档位，驻留上限可能跟着下降。分配粒度看目标设备。像 `__launch_bounds__(256)` 这样的声明为编译器提供 Block 线程数上限，实际用多少线程仍由调用时的启动参数决定。查看编译后的 **code object（设备代码及资源元数据）** 和实测计时，有助于检查这些影响。

::: warning 警惕寄存器溢出（Register Spill / Scratch Memory）

当单个线程需要的寄存器超出硬件预算时，编译器会把放不下的局部变量**溢出（Spill）到 Scratch 内存**。Scratch 逻辑上属于线程私有，但**物理上落在全局显存体系（HBM，经由 L1/L2）**——原本 1 个周期就能读写的寄存器，一旦 Spill 就会退化成几十到几百周期的 `buffer_load / buffer_store`。排查性能时，在 `hipprof` PMC 输出中第一时间盯紧 `scr` 列：只要 `scr > 0`（如 E09 旧配置中的 `scr = 96 B`），就说明发生了寄存器溢出，应优先缩小分块或调整寄存器生命周期。

:::

::: tip 驻留上限、实际驻留、发射利用率各回答一个问题

- **驻留上限**看资源允许多少 wave。假如一个 CU 的硬件最多支持 40 个 wave，当前 Kernel 的资源只允许 20 个，理论 Occupancy 就是 50%。E04 的横轴来自 HIP occupancy API。
- **实际驻留**看执行过程中同时保有多少 wave。小 Grid 也可能无法填满所有 CU。
- **发射利用率**看有多少可用发射机会被实际使用。已驻留的 wave 可能正等待数据。

:::

## 2. 两种延迟隐藏方式

**TLP**（Thread-Level Parallelism，线程级并行）利用其他就绪 wave 的工作。**ILP**（Instruction-Level Parallelism，指令级并行）利用同一个 wave 中与正在等待的结果无关的指令。

<MicroarchDiagram kind="latency" />

用向量加法举例，A 和 B 的加载可以发出，随后的加法要等它们回来。调度器可以在资源允许时从其他 wave 选指令发射。更复杂的 Kernel 还可以在当前 wave 中穿插独立地址计算、下一次加载或已就绪的运算。Block 做完并释放资源后，设备可以继续分派其他待执行的 Block。

## 3. 动手实战 · 只改 LDS 预留量

E04 中，每个线程沿一组地址读取，下一个地址由前一次读取的结果决定。这个练习固定每个线程只有一条链，改动每 Block 预留的 LDS。实验只预留这块 LDS，读取循环本身走全局内存。先预测 CU 可以同时容纳几个 Block，再从仓库根目录运行。

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 05_occupancy_and_ilp.hip -o 05_occupancy_and_ilp
./05_occupancy_and_ilp 1 16
./05_occupancy_and_ilp 1 32
```

`1` 是每线程的加载链数，第二个参数是每 Block 的 LDS 预留量（KiB）。输出中先比较 `max_blocks_per_CU` 和 `max_waves_per_CU`，再看五轮的 `ms` 和校验列。

| LDS / Block | Block 上限 / CU | wave 上限 / CU | BW100 耗时中位数 |
|---|---:|---:|---:|
| 16 KiB | 4 | 16 | 约 0.121 ms |
| 32 KiB | 2 | 8 | 约 0.230 ms |

两组都应输出 `pass`。每个 Block 有四个 wave，可以用第二列乘以 4 验算第三列。驻留上限来自 HIP API。预留更多 LDS 后，可供 CU 调度的 wave 上限下降，实测耗时上升。后面会看到，把更多独立工作放进一个 wave 也能改变耗时。

::: details 进阶阅读 · 增加同一个 wave 内的独立工作与“为何 VGPR 降了反而变慢”

![BW100 独立加载链对照。4 wave/CU 的驻留上限下 8 条链最快，32 wave/CU 的驻留上限下 2 条链最快。](/data/bw100-20261118/figures/e04-occupancy-ilp.png)

E04 用动态 LDS 改变驻留上限，每个线程始终读同一组 64 个节点。上限是 **4 wave/CU** 时，8 条链把耗时从约 0.4560 ms 降到 0.2278 ms；上限是 **32 wave/CU** 时，2 条链最快。链数增加也改变循环次数、地址发射顺序和 VGPR 用量。数据说明收益随配置变化，具体因素的贡献还需要独立对照。[E04 方法与 PMC](../labs/lab04-occupancy-ilp.md)

**为什么“VGPR 用得更少 / Occupancy 更高”不一定更快？** 因为压低寄存器往往意味着缩小矩阵分块（Tile），从而牺牲了片上数据复用、让 $K$ 维主循环翻倍。例如在 E09 中，只把 `BK` 从 32 降到 16，报告的 VGPR 从 144 降到 112（LDS 仍为 8704 B，scratch 仍为 0），耗时却从 `1.4120 ms` 升至 `1.4973 ms`。因此 Occupancy 只是延迟隐藏能力的上界参考，优化时必须兼顾数据复用与指令总数。[E09 GEMM 消融](../labs/lab07-triton-gemm-vs-rocblas.md)

:::

## 4. 用 Roofline 模型一眼定位瓶颈 {#_6-5-roofline-模型与-bw100-对照}

在动手调优一个算子之前，最怕方向搞反（比如对一个卡在 HBM 带宽的算子拼命调计算指令）。**Roofline 模型**就是帮你先验定位瓶颈的“一把尺子”：

把算子的总浮点运算量记为 $F$，实际 HBM 读写字节数记为 $B_\mathrm{HBM}$。**计算强度** $I = F / B_\mathrm{HBM}$ 表示“每从显存搬 1 字节数据，平均要做多少次浮点计算”。Roofline 用硬件计算天花板与带宽斜坡给出性能上限：

$$
P \le \min(P_\mathrm{compute},\ I \cdot BW_\mathrm{HBM})
$$

两条上限相交的位置叫**拐点（Ridge Point）**，等于 $P_\mathrm{compute} / BW_\mathrm{HBM}$：
- **落在拐点左侧（访存受限，Memory-bound）：** 性能紧贴带宽斜坡，优化核心是**算子融合（减少 HBM 往返）、合并访存与向量化**。
- **落在拐点右侧（算力受限，Compute-bound）：** 性能受计算单元与指令流水制约，优化核心是**提高 MMAC 利用率、消除 LDS 冲突、压低寄存器 Spill 与优化分块复用**。

![BW100 / gfx936 经验 Roofline 对照（逻辑字节口径）。MMAC FP16 经验上限 333.5 TFLOPS，VALU FP32 上限 20.2 TFLOPS，逻辑拷贝带宽 1.367 TB/s，拐点约 244 FLOPs/B。](/data/bw100-20261118/figures/bw100-roofline.png)

- **BW100 经验拐点：** 以 E07 的 MMAC FP16 微基准（`333.49 TFLOPS`）除以 E01 的 `float4` 有效拷贝带宽（`1.367 TB/s`），拐点约为 **`244 FLOPs/B`**（VALU FP32 `20.21 TFLOPS` 对应拐点约 `15 FLOPs/B`）。
- **典型算子落点（逻辑字节口径，从左到右构成完整阶梯）：**
  - **1.1 向量加法**（`c[i] = a[i] + b[i]` FP32，每元素 2 读 1 写共 12 B、1 次加法 → **`0.083 FLOPs/B`**，图中空心圆标出其理论带宽上限）：极端访存受限；
  - **E08 融合 RMSNorm**（FP16 读 2 B + 写 2 B = 4 B，平方/累加/`rsqrt`/两次乘法约 5 FLOPs → **`1.25 FLOPs/B`**，引自历史实测记录）：紧贴带宽斜坡，证明融合后已逼近访存物理极限；
  - **E09 `4096³` FP16 GEMM**（按 A/B 读一次、C 写一次算约 **`1365 FLOPs/逻辑字节`**，复测基线数据）：深处算力受限区，`rocBLAS` 达到 `257.08 TFLOPS`，而 `Triton` 基准（`97.33 TFLOPS`）距离顶棚还有明显空间，提示应向指令调度、LDS 与分块内部深挖。
- **口径说明：** E01 与上图均采用逻辑读写字节，因此属于**经验 Roofline 参考**；要做严格的 HBM 物理流量 Roofline，还需叠加实测的 HBM 读写计数器。[BW100 实测档案](../baselines/bw100-gfx936.md)

## 5. 思考题

某个 Wave64 Kernel 每 Block 有 256 个线程，CU 提供 64 KiB LDS。只看 LDS 容量，把每 Block 的 LDS 用量从 **16 KiB** 提高到 **32 KiB**，Block 和 wave 的驻留上限各怎么变？能据此预测性能一定降低吗？

::: details 查看答案

每 Block 有 4 个 wave。只看 LDS，Block 上限从 **4 降到 2**，wave 上限从 **16 降到 8**。其他资源可能让实际可驻留数更少。耗时还受数据复用、指令数量和独立工作量等影响，比较计时才能确认性能变化。

:::

[继续 1.5 · 一个 wave 怎样做矩阵乘加](../02-compute/mmac.md)
