---
outline: 2
pageClass: part-one
---

<script setup>
import PartOneReview from "../.vitepress/theme/PartOneReview.vue"
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 1.6 · 三分钟白板复述与双算子自检

学完第一部分后，检验是否真正掌握 DCU 微架构的标准只有一个：**拿到任何一个大模型推理算子或一段优化 PR，能否在三分钟内按“任务怎么分 → 数据怎么走 → 等待怎么藏 → 瓶颈怎么判”四个步骤把硬件执行过程讲清楚，并给出下一步验证实验。**

先拿一个具体评审场景自测：**同事准备把残差加法统一改成每块 64 个线程，理由是处理 1 行 4096 元素时能让 64 个 CU 全参与。你会怎么评审这次改动？** 讲完后再把同一套四步框架直接套到 **`Fused Add + RMSNorm`** 与 **`Tiled FP16 GEMM`** 上核对。

::: info 四步复述框架

- **任务划分**：从张量形状和元素下标定位负责它的线程、Wave64、Block 和 CU 分布。
- **数据路径**：追踪输入从 HBM 经 L2/L1 或 LDS 进入寄存器、完成计算再写回的完整路径与同步点。
- **延迟隐藏**：定位长延迟等待出现在哪一拍，说明 TLP（多波切换）与 ILP（波内独立链/双缓冲）各起了什么作用。
- **性能瓶颈与验证**：按 Roofline 与实测红线锁定第一怀疑对象，并设计最小单变量对照实验。

:::

## 1. 任务怎么分 {#任务怎么分}

**第 1 分钟。** 写出处理 1 行 4096 元素时的两种分组：每块 256 线程与每块 64 线程分别产生多少个 Block、总计多少个 wave？再换成 1000 元素（每块 256 线程），标出最后一个 wave 的 `EXEC` 有效边界。

<details open class="details custom-block">
<summary>参考图 · 线程分组与边界检查</summary>

4096 个元素按每块 256 线程分为 16 个 Block（每块 4 wave），按每块 64 线程分为 64 个 Block（每块 1 wave），总 wave 数均为 64。前者最多占 16 个 CU，后者最多占 64 个 CU；但当规模扩大到 128 行或 8192 行时，64 线程方案会把 Block 总数放大 4 倍，触发 ~3.86 ns/块的派发上限。下面核对 1000 元素的末尾边界：

<MicroarchDiagram kind="mapping" />

4 个 Block × 256 线程 = 1024 线程，每 Block 含 4 个 Wave64。最后一个 wave 对应全局下标 `960 ~ 1023`，通过 `v_cmp_gt_i32_e32` 与 `s_and_saveexec_b64` 仅开启前 **40 个 lane**（`Lane 0 ~ 39`，对应下标 `960 ~ 999`），`Lane 40 ~ 63` 被 `EXEC` 掩码屏蔽。[回到 1.1](software-stack.md) · [回到 1.2](../02-compute/cu-and-simt.md)

</details>

## 2. 数据怎么走 {#数据怎么走}

**第 2 分钟，先画数据路径。** 对比两类路径：① 残差加法中线程 7 读取 `a[7]`、`b[7]` 写回 `c[7]` 的直达路径；② `Fused Add + RMSNorm`（行规约走 Wave Shuffle + 极简 LDS）与 `Tiled FP16 GEMM`（A/B 分块进 LDS + Swizzle + 写回）的片上复用路径。

<details open class="details custom-block">
<summary>参考图 · 直达路径与片上 LDS 复用路径</summary>

<MicroarchDiagram kind="memory" />

- **残差加法**：`global_load_dword` 将 `a[i]`、`b[i]` 读入 `v4`、`v2` → `s_waitcnt vmcnt(0)` → `v_add_f32_e32` → `global_store_dword` 写回 `c[i]`。
- **`Fused Add + RMSNorm`**：`float4` 合并加载整行进 VGPR → 波内 `__shfl_down` 规约 → 每波 `lane 0` 写入 32 B LDS → 1 次 `__syncthreads()` 汇总 → 缩放后 1 次写回 HBM（E08 融合提速 `19.21×`）。
- **`Tiled FP16 GEMM`**：HBM 合并加载 `A_tile / B_tile` 进 LDS（Padding 或 XOR Swizzle 消 32-bank 冲突）→ `__syncthreads()` → `ds_read_b128` 读入 VGPR → `v_mmac` 累加 → 写回全局内存。[回到 1.3](../03-memory/memory-hierarchy.md)

</details>

## 3. 等待怎么藏 {#等待怎么藏}

**接着画等待窗口。** 在显存加载与算术消费之间标出延迟区间，说明 TLP（切换其他就绪 wave）与 ILP（同一 wave 内发射多条独立加载或更新多组独立 MMAC 累加器）分别如何填充空闲周期。

<details open class="details custom-block">
<summary>参考图 · TLP 与 ILP 两种延迟隐藏机制</summary>

<MicroarchDiagram kind="latency" />

驻留上限由 LDS（64 KiB/CU）、VGPR 物理堆（192 KiB/SIMD）、SGPR（100/wave）和槽位（BW100 实测封顶 32 wave/CU）四者取最小值决定。实际性能既受驻留上限（TLP）影响，也受波内独立链与双缓冲（ILP）影响，前提是严格守住 `scr == 0`（零寄存器溢出）与 32 KiB LDS 双缓冲台阶。[回到 1.4](../04-scheduling/occupancy-and-roofline.md)

</details>

## 4. 瓶颈怎么判 {#瓶颈怎么判}

**第 3 分钟，给出评审结论与双算子排查表。** 结合 [1.1](software-stack.md#add-blocks) 与 [1.4](../04-scheduling/occupancy-and-roofline.md#add-limits) 的实测数据，分别回答“1 行输入”和“128 行输入”是否应该改成 64 线程/块，并说明已经排除的假设和下一步需要补测的指标。

::: details 可直接用于代码评审的回答

结论：**不建议统一改为每块 64 线程，优先保留 256 线程（且大张量场景应叠加 `float4` 向量化）。**

1. **实测依据**：BW100 上 1 行输入时 256 / 128 / 64 线程耗时都在 `2.93 ~ 2.99 µs`（卡在 Kernel 启动固定开销），改 64 线程无收益；128 行输入时 64 线程反而从 `9.616 µs` 慢到 `33.172 µs`（慢 `3.45×`），8192 行更是精确按 Block 数 `1 : 2 : 4` 慢到 `3.98×`。
2. **已排除的假设**：[1.4 Occupancy API 查询](../04-scheduling/occupancy-and-roofline.md#add-limits)已证明 256 / 128 / 64 三种配置的每 CU 理论驻留上限都是 `32 wave/CU`，问题不是“CU 装不下”，而是碎 Block 触发了约 `3.86 ns/块` 的派发瓶颈。
3. **下一步验证**：回到目标模型统计该算子实际出现的形状分布；若线上大量请求都是 1 行（Decode batch=1），应优先与相邻的 RMSNorm 融合或启用 HIP Graph，而不是单调 Block 大小。

:::

### 双算子四步核对速查表（大模型推理核心映射）

| 核对维度 | 算子 A：`Fused Add + RMSNorm`（Memory-bound） | 算子 B：`Tiled FP16 GEMM`（Prefill 计算受限 / Decode 访存受限） |
|---|---|---|
| **1. 任务划分** | 1 Block 负责 1 行；Block 取 256/512 线程（64 倍数），避免小张量多 Kernel 启动 | 按 `(BM, BN)` 切输出块；防 64 CU 波量化（Decode 小 `M` 配合 Split-K）；大 `M` 用 `GROUP_M` 保 L2 |
| **2. 数据路径** | 融合省中间 HBM 回写；合并访存 + `float4`；Wave Shuffle 规约 + 极简 LDS（32 B）+ 1 次 Barrier | HBM → LDS 复用（XOR Swizzle 消 32-bank 冲突）→ `ds_read_b128` → VGPR → `v_mmac`；双缓冲盯紧 32 KiB 悬崖 |
| **3. 等待与资源** | VGPR 压力低，靠高驻留（TLP）与 `float4` 宽访存打满 1.37 TB/s 带宽 | 守住 `scr == 0`（VGPR ≤ 256）；宁可用较高 VGPR 换多组独立 MMAC 累加器（ILP），勿盲加 `__launch_bounds__` |
| **4. 瓶颈判据** | 实测带宽是否逼近 `1.3 TB/s`；`.s` 中是否仅 1–2 次 `s_barrier` 且生成 `global_load_dwordx4` | 查 `.s` 确认 `v_mmac_*` 与 `scr=0`；查 PMC 核对 `SQ_WAIT_INST_LDS`、`SQ_LDS_BANK_CONFLICT` 与 `TCC_HIT` |

::: details 常见异常信号与实验定位入口

| 观测到的异常现象 | 下一步验证手段 |
|---|---|
| 计算强度位于 Roofline 拐点左侧 | 检查合并度与中间张量读写次数：对照 [E01](../labs/lab01-memory-coalescing.md) 查跨步/向量化，对照 [E08](../labs/lab06-triton-lightop-rmsnorm.md) 做算子融合 |
| 矩阵乘位于拐点右侧但算力远低于峰值 | 查 `.s` 是否生成 `v_mmac`，分开对照 [E07 指令峰值](../labs/lab09-mmac-builtin-and-valu.md) 与 [E09 完整 GEMM 计时/PMC](../labs/lab07-triton-gemm-vs-rocblas.md) |
| `SQ_WAIT_INST_LDS` 或冲突计数偏高 | 核对 32-bank 布局，按 [E02](../labs/lab02-lds-bank-conflict.md) 改用 XOR Swizzle 或 Padding 后重新独立计时 |
| `scr > 0` 或理论驻留骤降 | 查 `.vgpr_spill_count`、LDS 是否越过 32 KiB 台阶、是否误用 `__launch_bounds__`。[1.4 调度](../04-scheduling/occupancy-and-roofline.md) · [2.2 PMC](../profiling/02-hipprof-and-parser.md) |

:::

::: details MMAC 写回快速口算核对

BW100 普通 FP16 `16×16×16` 指令下，`D[2, 3]` 依赖 `A` 第 2 行（`Lane 2, 18, 34, 50`）与 `B` 第 3 列（`Lane 3, 19, 35, 51`），最终结果由 **Lane 50** 写回。可用 [1.5 映射图](../02-compute/mmac.md#_2-一个-wave-怎样合起来算) 核对。

:::

## 5. 动手实战 · 改参数预测与 E04 综合判断

### 练习 A：修改 Block 大小与越界尾波

回到 1.1 的向量加法，把每块线程数改为 `128`、元素总数改为 `1025`。运行前先手算 Block 数、每块 wave 数以及最后一个 Block 中两个 wave 各自的有效 lane 数：

```bash
work=$(mktemp -d)
cp experiments/common.h "$work/"
sed -e 's/constexpr int count = 1000;/constexpr int count = 1025;/' -e 's/constexpr int threads = 256;/constexpr int threads = 128;/' \
  experiments/vector_add_tutorial.hip > "$work/vector_add_tutorial.hip"
hipcc -O3 -std=c++17 --offload-arch=gfx936 "$work/vector_add_tutorial.hip" -o "$work/tutorial_add"
"$work/tutorial_add"
```

BW100 实测输出：

```text
BW100 gfx936:sramecc+:xnack- | 9 blocks x 128 threads | wave size 64 | 1025 outputs verified, 127 untouched
```

按三句话复述：
1. **任务划分**：前 8 个 Block 覆盖 `0 ~ 1023`；第 9 个 Block 中，Wave 0 只有 `Lane 0`（下标 1024）有效，Wave 1 全部 64 个 lane 越界。
2. **数据路径**：有效线程加载 `a[i]`、`b[i]` 进 VGPR 相加写回 `c[i]`，末尾 127 个位置保持初值未写。
3. **等待隐藏**：驻留的其他就绪 wave 可在当前 wave 等待显存返回时发射；该程序用于验证映射正确性，性能需按大工作集独立计时。

### 练习 B：8 条加载链一定更快吗？ {#compare-chains}

同事在每 Block 预留 `48 KiB` LDS 时，把 2 条独立加载链改成 8 条发现明显变快，因此打算把另一个 `0 KiB` LDS 的版本也统一改成 8 条。**你需要补测哪一组才能给出严谨结论？**

在仓库根目录用 [1.4 的 E04 实验](../04-scheduling/occupancy-and-roofline.md#_3-动手实战-·-只改-lds-预留量) 做 `2 × 2` 交叉对照：

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 05_occupancy_and_ilp.hip -o 05_occupancy_and_ilp
for lds in 48 0; do
  for chains in 2 8; do
    ./05_occupancy_and_ilp "$chains" "$lds"
  done
done
```

::: details 对照 BW100 实测结果

| 每 Block 预留 LDS | 每 CU 驻留上限 | 2 条链 | 8 条链 |
|---|---:|---:|---:|
| 48 KiB | 4 wave/CU | `0.3170 ms` | **`0.2278 ms`** |
| 0 KiB | 32 wave/CU | **`0.0569 ms`** | `0.0806 ms` |

**评审建议**：`48 KiB` 低驻留场景采用 8 条链（TLP 不足，靠 ILP 补足）；`0 KiB` 高驻留场景保留 2 条链（32 wave/CU 的 TLP 已充分，盲目增至 8 条链反而抬高 VGPR 与发射压力导致变慢）。

**下一步验证**：若需找 `0 KiB` 的全局最优解，补测 1 条与 4 条链；若需拆解 8 条链变慢的硬件原因，采集对应配置的 `arch_vgpr` 与 PMC 计数对比。[E04 完整对照](../labs/lab04-occupancy-ilp.md)

:::

## 6. 思考题

对比 `Residual Add` 与 `Tiled FP16 GEMM`：在 GEMM 中，`A`、`B` 数据先由整个 Block 载入 LDS 再由各 wave 读入 VGPR 喂给 `v_mmac`。相比残差加法，数据多了哪一步中转？哪些同步点用 `__syncthreads()`，哪些用 `s_waitcnt`？最终走哪条计算路径？

::: details 查看答案

相比残差加法直达 VGPR，Tiled GEMM 多了 **全局内存 → LDS 暂存复用 → VGPR** 的中转层。数据写入 LDS 后、被块内其他 wave 读取前必须用 **`__syncthreads()`** 做 Block 级屏障同步；单个 wave 等待自己发出的显存或 LDS 加载到达 VGPR 使用 **`s_waitcnt vmcnt / lgkmcnt`**；最终由各 lane 按目标布局提供片段，经 **MMAC** 专用矩阵路径完成乘加。[对照 1.3 同步](../03-memory/memory-hierarchy.md#区分三种等待) · [对照 1.5 MMAC](../02-compute/mmac.md)

:::

## 7. 五题自测

每节一道题，选完可查看解析并跳转原节复核：

<PartOneReview />

编程模型与同步语义参考 DTK 26.04《HIP C++ 编程指南》《HIP Runtime API 开发手册》，完整实测记录见 [BW100 基线档案](../baselines/bw100-gfx936.md)。如果你想直接把第一部分沉淀的硬约束交给 AI Agent 用来辅助编写与调优算子，可继续阅读 [面向 AI Agent 的微架构约束卡与诊断决策树](../05-modeling/auto-analysis.md)。

[继续 · 第二部分：Profiling 工具链](../profiling/01-toolchain-overview.md) · [查看 Agent 微架构约束卡](../05-modeling/auto-analysis.md)
