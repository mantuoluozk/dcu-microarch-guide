---
outline: 2
pageClass: part-one
---

<script setup>
import TrialCompare from "../.vitepress/theme/TrialCompare.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.4 · 调度、Occupancy 与延迟隐藏

**提交了足够多的 Block，CU 就一定有活干吗？** 在 1.1 的 128 行加法里，三种配置都提交了几千个 Block。1.2 和 1.3 又帮我们检查了边界和访存步长。接下来还有一个问题，即使队列里有很多工作，此刻真正能执行的指令有多少？

比如某个 wave 的两个输入只到了一个，加法就得等。如果 CU 能在这段时间安排别的指令，等待对整段程序的影响就会小一些。我们先看一个 CU 能同时接下多少工作，再用一个专门设计的实验改变这个数量，看看用时有什么变化。

::: info 先认识这几个词

- **驻留** 一个 wave 已经在 CU 上占用了执行所需的资源。
- **就绪** 这条指令需要的数据已到齐，依赖条件已经满足。
- **发射** 调度器选中一条就绪指令，把它送去执行。
- **Occupancy** 占用率。用驻留的 wave 数除以硬件支持的最大驻留 wave 数。

:::

## 1. CU 最多能驻留多少 Block

上一节用 LDS 让同一个 Block 的线程交换数据。只要这个 Block 还在执行，分给它的这块空间就得保留。用这条规则，我们可以算出同一时刻 CU 能容纳的 Block 数上限。

假设一个 CU 有 64 KiB 的 LDS 可分配。一个 Block 申请 16 KiB，先只考虑这项资源，能同时放下几个 Block？

先试着除一下。`64 ÷ 16 = 4`，正好放下 4 个。如果每个 Block 申请 48 KiB，放下一个之后只剩 16 KiB，装不下第二个，所以除法的结果要**向下取整**。

| 每 Block 申请的 LDS | 假设每 CU 有 64 KiB LDS，可容纳的 Block 数 |
|---|---:|
| 16 KiB | 4 |
| 32 KiB | 2 |
| 48 KiB | 1 |

1.3 中设备报告的 64 KiB 是**一个 Block 最多能申请多少**。这里假设的 64 KiB 是**一个 CU 能分给所有驻留 Block 的总量**。计算时要确认用的是哪个参数。实际还要满足寄存器数量、wave 槽位等限制，最先用完的资源会限制驻留数量。

再把 Block 数换成 wave 数。每个 Block 有 256 个线程，按 Wave64 分组就是 4 个 wave。如果能驻留 4 个 Block，就有 `4 × 4 = 16` 个驻留 wave。**16 个 wave 都在 CU 上，是否意味着它们此刻都能执行加法？**

::: info 先理清一个高频误区：单 CU 最多能同时“跑”几个 wave？（三层口径）

初学者常看到硬件规格写着“40 wave/CU”，容易误以为同一时钟周期有 40 个 wave 同时在算。实际上必须分清三层数字（以下以 **BW100 / `gfx936`、DTK 26.04.1** 实测为例）：
1. **同一拍真正发射执行：`4 wave/CU`**（1 个 CU 内 4 组 SIMD，每拍各发射 1 个 wave 的指令）。
2. **硬件/KFD 标称驻留槽位：`40 wave/CU`**（`maxThreadsPerMultiProcessor = 2560`）。
3. **当前软件栈实测驻留封顶：`32 wave/CU`（`2048 线程/CU`）**。实测极简 Kernel（`3 VGPR, 0 LDS`）时，无论是 HIP Occupancy API 还是硬件 `hw_id` 计数器，在 BW100 上都精确封顶在 `32 wave/CU`（`8 wave/SIMD`）。

同样地，估算 VGPR 驻留也不能拍脑袋套用旧架构的 `256 KiB/SIMD`：1 个 VGPR 为 4 字节，单线程上限 `256 VGPR = 1 KiB`，单个满配 Wave64 占 `64 KiB`。在 BW100 上逐档扫描寄存器驻留台阶（`89→8w`、`105→7w`、`137→5w`、`256→3w/SIMD`），反推出的物理 VGPR 堆容量精确锁死在 **`192 KiB/SIMD`（`768 KiB/CU`）**。

:::

::: warning 警惕寄存器溢出（VGPR 溢进 Scratch，SGPR 溢进 VGPR）与 `__launch_bounds__` 陷阱

- **VGPR 溢出到 Scratch 显存：** 当单线程需要的 VGPR 超过硬上限 **256** 时，编译器不会报错，而是静默把局部变量**溢出（Spill）到 Scratch 内存**（物理上落在 HBM 显存体系）。原本 1 周期的寄存器读写退化成几十到几百周期的 `scratch_load / scratch_store`——BW100 实测 `400` 累加器重度溢出后性能直接暴跌 **22.9×**（`10.53 → 0.46 TFLOPS`）。排查时第一时间盯紧 `.s` 元数据的 `.vgpr_spill_count` 或 `hipprof` 的 `scr` 列，**必须守住 `0` 溢出**。
- **切忌盲目用 `__launch_bounds__` 强压寄存器换占用率：** 在 BW100 上对自然占用 `105 VGPR`（`7 blk/CU`，`10.47 TFLOPS`）的 Kernel 强行声明 `__launch_bounds__(256, 4..10)` 逼到 `8 blk/CU`，编译器被迫把 VGPR 砍到 `64 ~ 24` 并产生大量溢出，结果性能反跌 **18× ~ 36×**（跌至 `0.58 ~ 0.29 TFLOPS`）。
- **SGPR 溢出到 VGPR 通道：** BW100 实测单 wave 的 SGPR 硬上限为 `.sgpr_count = 100`（用户可用 `96`），`93 → 100` 会触发 `32 → 28 wave/CU` 的占用率台阶；而且 SGPR 超限后**不进 Scratch 显存，而是溢出到 VGPR 通道**，会悄悄抬高 VGPR 用量。

:::

::: tip 别被“尾波浪费”和“64 CU 波量化”白白吃掉一半性能

- **Block 大小务必取 `64`（Wave64）的整数倍：** 如果把 Block 设成 `65` 个线程，硬件仍必须分配 2 个 Wave64（128 个槽位），槽位利用率暴跌到 `50.78%`。BW100 实测 `block=65` 比 `block=64` 慢 **2.21×**，`block=129` 比 `block=128` 慢 **1.38×**。
- **Grid 大小尽量对齐 CU 数的整数倍（Wave Quantization）：** BW100 有 `64 CU`。当每 CU 跑 1 个大 Block（`block=1024`）时，启动 `64` 个 Block 刚好 1 轮打完（实测 `0.228 ms`）；**仅仅多出 1 个 Block 变成 `65` 个**，最后 1 块就得单独再开一整轮波，实测耗时直接跳到 **`0.430 ms`（慢 `1.89×`）**！

:::

::: tip 驻留上限、实际驻留、发射利用率各回答一个问题

- **驻留上限**看资源允许多少 wave。假如一个 CU 的硬件最多支持 40 个 wave，当前 Kernel 的资源只允许 20 个，理论 Occupancy 就是 50%。E04 的横轴来自 HIP occupancy API。
- **实际驻留**看执行过程中同时保有多少 wave。小 Grid 也可能无法填满所有 CU。
- **发射利用率**看有多少可用发射机会被实际使用。已驻留的 wave 可能正等待数据。

:::

## 2. 两种延迟隐藏方式

假设 Wave A 的加法还缺一个输入。只要有合适的指令可以先执行，CU 就能利用一部分等待时间。这就是**延迟隐藏**。可以从两个地方找工作。

1. **换一个 wave。** Wave B 的输入已经到齐，调度器可以让它先加。这是线程级并行（TLP）。
2. **留在同一个 wave。** Wave A 取 `A[i]` 时就能算出 `B[i]` 的地址，可以先发出第二次加载。两次加载都不依赖对方返回的值。这是指令级并行（ILP）。

<MicroarchDiagram kind="latency" />

再想想刚才的 16 个 wave。如果每个都卡在依赖前一次读取的指令上，调度器就很难找到可做的工作。下面先固定每个线程的工作方式，只改 CU 能容纳的 Block 数。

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
| 32 KiB | 2 | 8 | 约 0.229 ms |

两组都应输出 `pass`。每个 Block 有四个 wave，可以用第二列乘以 4 验算第三列。驻留上限来自 HIP API。预留更多 LDS 后，可供 CU 调度的 wave 上限下降，实测耗时上升。后面会看到，把更多独立工作放进一个 wave 也能改变耗时。

### 进阶阅读 · 独立加载链越多越好吗 {#进阶阅读-·-增加同一个-wave-内的独立工作与-为何-vgpr-降了反而变慢}

**动手试一试**　想象 64 个节点串成一条链。读完第一个节点，才知道下一个地址。拆成两条各有 32 个节点的链，等第一条链返回时，可以先发出第二条链的请求。对比 48 KiB 和 0 KiB 两档，找出最快的链数。

<TrialCompare experiment="E04" />

下图换成读取速率，位置越高越快。可以用它核对刚才找到的两组结果。

![BW100 独立加载链对照。4 wave/CU 的驻留上限下 8 条链最快，32 wave/CU 的驻留上限下 2 条链最快。](/data/bw100-20261118/figures/e04-occupancy-ilp.png)

E04 用动态 LDS 改变驻留上限，每个线程始终读同一组 64 个节点。上限是 **4 wave/CU** 时，8 条链把耗时从约 0.4560 ms 降到 0.2278 ms；上限是 **32 wave/CU** 时，2 条链最快。链数增加也改变循环次数、地址发射顺序和 VGPR 用量。数据说明收益随配置变化，具体因素的贡献还需要独立对照。[E04 方法与 PMC](../labs/lab04-occupancy-ilp.md)

VGPR、SGPR 或 LDS 的用量跨过一个硬件分配档位，驻留上限可能跟着下降。分配粒度看目标设备。像 `__launch_bounds__(256)` 这样的声明为编译器提供 Block 线程数上限，实际用多少线程仍由调用时的启动参数决定。查看编译后的 **code object（设备代码及资源元数据）** 和实测计时，有助于检查这些影响。

::: tip 进阶阅读 · 怎样看 Scratch

寄存器紧张时，编译器可能把部分值暂存在线程私有的 Scratch 空间里，用到时再取回来，这称为寄存器溢出（Spill）。额外的读写可能增加耗时。

看到 `hipprof` 的 `scr > 0`，先查编译器的溢出报告，再看汇编里的私有内存读写。局部数组等也可能使用这块空间。[E09 旧配置](../labs/lab07-triton-gemm-vs-rocblas.md)报告 `scr = 96 B`，同时还改了分块和流水级数，单凭这个数无法算出溢出的代价。[LLVM 私有地址空间说明](https://llvm.org/docs/AMDGPUUsage.html#address-spaces)

:::

**少用寄存器，为什么也可能变慢？** E09 的 `4096³` 矩阵乘法把每轮处理的 K 长度（`BK`）从 32 降到 16。VGPR 从 144 降到 112，LDS 仍为 8704 B，Scratch 仍为 0，但 K 方向的分段数从 128 增到 256。实测耗时从 1.4120 ms 增至 1.4973 ms。循环、调度和数据复用都值得核对，仅凭寄存器数量还预测不了速度。[E09 GEMM 消融](../labs/lab07-triton-gemm-vs-rocblas.md)

## 4. 用 Roofline 选择先查的方向 {#_6-5-roofline-模型与-bw100-对照}

刚才的实验用计时比较了几种实现。换一个新算子，还没动手改代码时，怎样决定先查数据搬运还是计算？

**先算一次向量加法。** 每个有效线程读两个 FP32，写一个 FP32。每个数占 4 B，所以搬了 `3 × 4 = 12 B`，只做了 1 次浮点加法。平均每搬 1 B 做 `1 / 12 ≈ 0.083` 次浮点运算，这个比值叫**计算强度**。

计算强度 = 浮点运算量（FLOPs）÷ 读写字节数（B）。Roofline 把计算强度放在横轴，每秒完成的浮点运算量放在纵轴。读图时先找两条线。

1. **斜线看带宽。** 每秒能搬多少字节，乘以每字节能做多少次计算，就得到带宽所允许的计算速率。
2. **水平线看计算。** 用与算子精度和指令路径相匹配的计算吞吐作参照。普通 FP32 加法看 VALU，半精度矩阵乘法可参考 MMAC。
3. **交点叫拐点。** 模型取两条线中较低的一条。左边优先排查数据搬运，右边优先排查计算路径。如果实测点远低于两条线，还要考虑并行度、依赖和启动开销。

![BW100 / gfx936 经验 Roofline 对照（逻辑字节口径）。MMAC FP16 经验上限 333.5 TFLOPS，VALU FP32 上限 20.2 TFLOPS，逻辑拷贝带宽 1.367 TB/s，拐点约 244 FLOPs/B。](/data/bw100-20261118/figures/bw100-roofline.png)

**跟图算一遍。** 用 E07 测到的 FP32 向量乘加吞吐 `20.21 TFLOPS` 除以 E01 的有效拷贝带宽 `1.367 TB/s`，得到参考拐点 `20.21 / 1.367 ≈ 14.8 FLOPs/B`。图中的向量加法空心圆在它左侧，对应 `1.367 × 1/12 ≈ 0.114 TFLOPS` 的带宽估算。1.1 只启动了 4 个 Block，那次程序只验证了结果，不能据此认定显存带宽已经用满。

| 再看两个算子 | 每个逻辑字节对应的运算量 | 接着查什么 |
|---|---|---|
| [E08 融合 RMSNorm](../labs/lab06-triton-lightop-rmsnorm.md) | 历史图按每元素约 5 次运算、读写共 4 B 简化，约 1.25 FLOPs/B | 融合前后减少了几次中间数组读写？ |
| [E09 FP16 GEMM](../labs/lab07-triton-gemm-vs-rocblas.md) | `4096³`，A、B 各读一次，结果写一次，`2 × 4096³ / (3 × 4096² × 2) ≈ 1365 FLOPs/B` | MMAC 参考拐点约 `333.49 / 1.367 ≈ 244 FLOPs/B`。同形状下 rocBLAS 为 257.08 TFLOPS、Triton 为 97.33 TFLOPS，可继续对比分块和指令。 |

::: info 逻辑字节和实际显存流量

这张图用算法需要读写的字节数和微基准速率作经验参考。缓存复用、重复加载等都会影响实际流量。若要画 HBM Roofline，应使用实际 HBM 读写字节数计算强度，再和同一口径的带宽比较。[BW100 实测档案](../baselines/bw100-gfx936.md) · [Roofline 模型说明](https://rocm.docs.amd.com/projects/HIP/en/latest/understand/performance_optimization.html#roofline-model)

:::

### 现在能解释第一节的时间差了吗？ {#add-limits}

在 [128 行加法对照](../01-overview/software-stack.md#add-blocks)里，三种配置都执行 `128 × 4096 ÷ 64 = 8192` 个 wave。每块 256 线程时，4 个 wave 一起分派，只有 2048 个 Block。换成每块 64 线程后，一个 wave 就占一个 Block，需要分派 8192 个 Block。

有一个很自然的猜想。每个 Block 只带一个 wave，如果 CU 能同时容纳的 Block 数有限，改成小 Block 会不会让驻留的 wave 变少？

这次我们直接问 HIP。复制一份 1.1 的 `tutorial_add_blocks.hip`，在副本里找到 `constexpr int sizes[] = {256, 128, 64};`，在它**后面**插入以下代码。这里最后一个参数是 0，因为这个加法没有申请动态 LDS。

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

把副本保存为 `experiments/add_limits.hip`，在 `experiments/` 目录下编译运行。这里提前返回，只打印资源上限，原来的计时程序留在原文件里。

```bash
hipcc -O3 -std=c++17 --offload-arch=gfx936 add_limits.hip -o add_limits
./add_limits
```

把 BW100 上的查询结果与第一节的计时放在一起看。

| 每块线程数 | 每 CU 的 Block 上限 | 每块 wave 数 | 每 CU 的 wave 上限 | 128 行耗时 |
|---:|---:|---:|---:|---:|
| 256 | 8 | 4 | 32 | 9.616 µs |
| 128 | 16 | 2 | 32 | 17.544 µs |
| 64 | 32 | 1 | 32 | 33.172 µs |

结果很有意思。每块的 wave 数从 4 减到 1，能同时驻留的 Block 上限却从 8 增到 32。两项相乘，**三种配置的理论驻留上限都是 32 个 wave，耗时却差了 3.45 倍。**

这就用实测排除了“每块 64 线程导致 CU 驻留上限下降”的猜测——**瓶颈并不在“CU 装不下”**。回头对照 [1.1 第 3 节](../01-overview/software-stack.md#add-blocks)的 8192 行数据，Block 数翻 2 倍、4 倍时耗时精确按 **1 : 1.99 : 3.98** 线性增长（每多派 1 块稳定增加约 `3.86 ns`）。这正好说明：对于每个线程只做一次加法的极短 Kernel，拆成大量单 wave 碎 Block 后，**硬件 Block 分派器的派发开销与单 wave 调度劣势**直接成了主导瓶颈。下一步如果要做更细粒度的指令与等待拆解，可以结合第二部分的 [hipprof 硬件计数器](../profiling/02-hipprof-and-parser.md) 进一步核对。

## 5. 思考题

某个 Wave64 Kernel 每 Block 有 256 个线程，CU 提供 64 KiB LDS。只看 LDS 容量，把每 Block 的 LDS 用量从 **16 KiB** 提高到 **32 KiB**，Block 和 wave 的驻留上限各怎么变？能据此预测性能一定降低吗？

::: details 查看答案

每 Block 有 4 个 wave。只看 LDS，Block 上限从 **4 降到 2**，wave 上限从 **16 降到 8**。其他资源可能让实际可驻留数更少。耗时还受数据复用、指令数量和独立工作量等影响，比较计时才能确认性能变化。

:::

至此，我们已经知道怎样分析残差相加这样读写多、计算少的算子。模型里还有另一类大户——线性层。同一份输入会参与许多次乘加，优化时还得看这些乘加怎样交给专门的硬件执行。

[继续 1.5 · 一个 wave 怎样做矩阵乘加](../02-compute/mmac.md)
