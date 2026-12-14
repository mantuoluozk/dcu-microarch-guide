---
outline: 2
pageClass: part-one
---

<script setup>
import PartOneReview from "../.vitepress/theme/PartOneReview.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.6 · 三分钟白板复述

**同事准备把残差加法统一改成每块 64 个线程，你会怎样评审这次改动？** 他的理由是，处理一行 4096 个元素时，这样分组就有机会让 64 个 CU 都参与。这个推理里，哪些部分能直接算出来，哪些还需要测试？

给自己三分钟。先画出线程怎样分工，再画出数据经过的路径，最后结合两种输入规模的实测结果给出建议。可以对照下方的参考图讲，也可以先收起图，画完再核对。讲完以后，再把这套方法用到矩阵乘法和独立加载链上。

::: info 先认识这几个词

- **任务划分** 从一个数组下标找到负责它的线程、wave 和 Block。
- **数据路径** 跟踪输入从哪里来，在哪里计算，结果写到哪里。
- **延迟隐藏** 指出等数据时，还有哪些指令可以先做。
- **性能瓶颈** 当前最限制速度的因素。用对照实验验证你的判断。

:::

## 1. 任务怎么分 {#任务怎么分}

**第 1 分钟。** 画出处理一行 4096 个元素时的两种分组。每块 256 个线程和 64 个线程分别对应多少个 Block？总共有多少个 wave？再换成 1000 个元素，画出每块 256 个线程时，最后一个 wave 的边界。

<details open class="details custom-block">
<summary>参考图 · 线程分组与边界检查</summary>

4096 个元素可以分成 16 个 Block，每块 4 个 wave，也可以分成 64 个 Block，每块 1 个 wave。两者总共都是 64 个 wave。前者同时最多分给 16 个 CU，后者最多分给 64 个 CU。下面再核对 1000 个元素的边界。

<MicroarchDiagram kind="mapping" />

4 个 Block，每 Block 256 个线程。在 BW100 上每 Block 有 4 个 wave，一个 Block 的 wave 在同一个 CU 上执行。最后一个 wave 的全局索引是 960–1023，前 **40 个 lane** 对应有效数据。`999 − 960 = 39`，所以 Lane 39 负责最后一个结果，Lane 40 被边界检查挡住。[回到 1.1](software-stack.md)

</details>

## 2. 数据怎么走 {#数据怎么走}

**第 2 分钟，先画数据。** 选 Block 0 中的线程 7，画出 `A[7]` 和 `B[7]` 到 `C[7]` 的路径。在图上标明 7、14 和 21 各出现在哪里。

<details open class="details custom-block">
<summary>参考图 · 向量加法与分块运算的数据路径</summary>

<MicroarchDiagram kind="memory" />

在 1.3 的汇编里，线程 7 从 `v4` 读出 7，从 `v2` 读出 14。VALU 相加后把 21 写回 `v2`，存储指令再把它写到 `C[7]`。全局地址访问可能由缓存服务。分块协作时，同一个 Block 的线程可以用 LDS 交换数据。[回到 1.2](../02-compute/cu-and-simt.md) · [回到 1.3](../03-memory/memory-hierarchy.md)

</details>

## 3. 等待怎么藏 {#等待怎么藏}

**接着画等待。** 在加载和加法之间留出一段空白。说出其他 wave 和 Wave A 本身分别可以做什么。

<details open class="details custom-block">
<summary>参考图 · 两种隐藏延迟的方式</summary>

<MicroarchDiagram kind="latency" />

如果另一个 wave 就绪，调度器可以让它发射，这是 TLP 带来的机会。同一 wave 有不依赖加载结果的指令，也可以先发射，这是 ILP 带来的机会。驻留上限来自资源约束，实际速度要看依赖、发射和内存路径。[回到 1.4](../04-scheduling/occupancy-and-roofline.md)

</details>

## 4. 瓶颈怎么判 {#瓶颈怎么判}

**第 3 分钟，给出建议。** 翻出自己在 [1.1](software-stack.md#add-blocks) 测得的两组时间，分别回答「一次处理 1 行」和「一次处理 128 行」时是否值得改。解释时至少说出一个已经排除的原因，以及一项还需要补测的证据。

::: details 一份可以在评审会上说清楚的回答

我会先保留 256 线程的版本。BW100 上，单行输入的三种配置都在 3 µs 左右。128 行输入时，改为每块 64 线程，耗时从 9.616 µs 增至 33.172 µs，统一替换会让这组输入明显变慢。

两种配置都能整除输入长度，最后一个 wave 都是满的。[1.4 的查询](../04-scheduling/occupancy-and-roofline.md#add-limits)还表明，每 CU 最多驻留的 wave 数都是 32。下一步我会核对实际执行中的等待和访存情况，再看模型实际运行时哪种输入更常见。如果大部分请求都只有一行，还要确认单独优化这次加法对整步解码时间有多大影响。

:::

换成其他算子时，仍然可以从观察到的现象出发，选一个实验去检验自己的猜想。

::: details 查看排查思路

| 观察 | 下一步怎样验证 |
|---|---|
| 计算强度在经验拐点左侧 | 查相邻 lane 的地址和中间结果的读写量。用 [E01](../labs/lab01-memory-coalescing.md) 验证步长影响，用 [E08](../labs/lab06-triton-lightop-rmsnorm.md) 看融合效果。 |
| 矩阵乘法在经验拐点右侧 | 检查是否生成 `v_mmac`，把 [E07 指令吞吐](../labs/lab09-mmac-builtin-and-valu.md) 与 [E09 完整算子计时](../labs/lab07-triton-gemm-vs-rocblas.md) 分开读。 |
| LDS 等待多 | 核对冲突计数和 LDS 指令数，再像 [E02](../labs/lab02-lds-bank-conflict.md) 一样调整布局并计时。 |
| 驻留上限低或有 Scratch 分配 | 看 Grid 是否足够大，检查 VGPR、LDS 和私有内存访问。`scr > 0` 时再查编译器溢出报告。[1.4 调度](../04-scheduling/occupancy-and-roofline.md) · [2.2 计数器](../profiling/02-hipprof-and-parser.md) |

:::

::: details 换成 MMAC 以后，一个输出由谁拿到？

普通 FP16 指令下，`D[2,3]` 需要 A 的第 2 行和 B 的第 3 列。A 由 Lane 2、18、34、50 提供，B 由 Lane 3、19、35、51 提供。整个 wave 合作更新 256 个输出，Lane 50 拿到其中的 `D[2,3]`。用 [1.5 映射图](../02-compute/mmac.md#_2-一个-wave-怎样合起来算) 验算一次。

:::

## 5. 动手实战 · 改 Block 大小，再向别人讲一遍

回到 1.1 的向量加法，把每 Block 的线程数从 256 改成 128，元素总数从 1000 改为 1025。动手前先预测 Block 数、每个 Block 的 wave 数以及最后一个 Block 中两个 wave 各有多少有效 lane。

下面从仓库根目录运行。命令在临时目录构建，方便保留 1.1 的版本。

```bash
work=$(mktemp -d)
cp experiments/common.h "$work/"
sed -e 's/constexpr int count = 1000;/constexpr int count = 1025;/' -e 's/constexpr int threads = 256;/constexpr int threads = 128;/' \
  experiments/vector_add_tutorial.hip > "$work/vector_add_tutorial.hip"
hipcc -O3 -std=c++17 --offload-arch=gfx936 "$work/vector_add_tutorial.hip" -o "$work/tutorial_add"
"$work/tutorial_add"
```

下面是 BW100 实测输出。先核对 `blocks`、`threads` 和 `wave size`，再看最后两项和你手算的结果是否一致。

```text
BW100 gfx936:sramecc+:xnack- | 9 blocks x 128 threads | wave size 64 | 1025 outputs verified, 127 untouched
```

试着用三句话复述结果。

1. **任务怎么分。** 前 8 个 Block 正好覆盖 1024 个元素。第 9 个 Block 中，第一个 wave 只有 Lane 0 对应有效索引 1024，第二个 wave 的 64 个 lane 全部越界。
2. **数据怎么走。** 有效线程加载自己的 A、B，等寄存器里的值就绪后做加法，把结果写到 C。共启动 9 × 128 = 1152 个线程，尾部 127 个位置保留原值。
3. **等待怎么藏。** 另一个驻留且就绪的 wave 可能在当前 wave 等待时发射。这里的输出验证任务分组和计算结果，性能还要像 1.4 那样单独测量。

### 综合练习 · 8 条加载链一定更快吗？ {#compare-chains}

同事在每个 Block 预留 48 KiB LDS 时，把 2 条独立加载链改成 8 条，发现程序变快了。他想把另一个预留 0 KiB LDS 的版本也改成 8 条。**你需要补测哪一组，才能给出建议？**

沿用 [1.4 的 E04 实验](../04-scheduling/occupancy-and-roofline.md#_3-动手实战-·-只改-lds-预留量)。每个线程总共读 64 个节点。先固定 LDS 预留量，只改链数，再换一档 LDS 重复比较。在同一张空闲卡上，从仓库根目录运行下面的命令。

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 05_occupancy_and_ilp.hip -o 05_occupancy_and_ilp
for lds in 48 0; do
  for chains in 2 8; do
    ./05_occupancy_and_ilp "$chains" "$lds"
  done
done
```

先确认每行最后一列都是 `pass`。每组记下 `max_waves_per_CU`，将五次 `ms` 从小到大排列，取中间的数。每档 LDS 分别圈出耗时更短的一组，再展开参考。

::: details 对照 BW100 实测结果

| 每 Block 预留 LDS | 每 CU 驻留上限 | 2 条链 | 8 条链 |
|---|---:|---:|---:|
| 48 KiB | 4 个 wave | 0.3170 ms | **0.2278 ms** |
| 0 KiB | 32 个 wave | **0.0569 ms** | 0.0806 ms |

**给同事的建议**　48 KiB 时可以用 8 条链。0 KiB 时先保留 2 条链，因为在这次对照中，改成 8 条后耗时从 0.0569 ms 增加到了 0.0806 ms。

**下一步怎么测？** 如果目标是选出最快配置，再固定 0 KiB 补测 1 条和 4 条链。如果想解释为什么变慢，可以对照寄存器用量、循环中的指令和实际等待情况。这四个计时结果只能告诉我们哪组更快，不能单独确定原因。[E04 完整对照](../labs/lab04-occupancy-ilp.md)

:::

## 6. 思考题

现在改做一个 `16×16×16` 的矩阵乘加 tile。A、B 的数据先由一个 Block 写入 LDS，再由其中一个 wave 读取。相比向量加法，数据怎样多走了一步？什么时候用 Block 屏障，什么时候等待加载？最后哪条执行路径做乘加？

::: details 查看答案

从全局内存取来的片段先写到 **LDS**，同一 Block 的线程通过适当的 Block 屏障协调写入后的读取。读到寄存器的片段要满足指令依赖，才能被后续计算消费。各 lane 按目标指令布局提供 A、B 和累加片段，wave 走 **MMAC** 路径完成矩阵块的乘加，后续再按 Kernel 的输出布局写回。例子可对照 [1.3 同步](../03-memory/memory-hierarchy.md#区分三种等待) 和 [1.5 MMAC](../02-compute/mmac.md)。

:::

## 7. 五题自测

每节一道题。选完可以查看原因，答错的题可以重新选择，也可以回到原节练习。

<PartOneReview />

编程模型和同步语义可参照 DTK 26.04《HIP C++ 编程指南》《HIP Runtime API 开发手册》。设备参数与指令测量见 [BW100 实测档案](../baselines/bw100-gfx936.md)，z100 的组织见 [架构参考](software-stack.md#_1-2-dcu-的物理硬件组织)。

[继续 · Profiling 工具与 ISA](../profiling/01-toolchain-overview.md) · [回到实验索引](../labs/index.md)
