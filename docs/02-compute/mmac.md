---
outline: 2
pageClass: part-one
---

<script setup>
import MmacExercise from "../.vitepress/theme/MmacExercise.vue"
import MmacPerformance from "../.vitepress/theme/MmacPerformance.vue"
</script>

# 1.5 · MMAC 矩阵乘加与 Tiled GEMM 解剖

在 BW100（`gfx936`，64 CU）上，针对同一个 FP16 矩阵乘加路径，我们有三个实测锚点：
- [E07 指令微基准](../labs/lab09-mmac-builtin-and-valu.md)（操作数已常驻 VGPR，8 路独立累加链）：**`333.49 TFLOPS`**；
- [E09 完整 GEMM](../labs/lab07-triton-gemm-vs-rocblas.md)（`4096³` FP16，PyTorch → `rocBLAS`）：**`257.08 TFLOPS`**；
- [E09 完整 GEMM](../labs/lab07-triton-gemm-vs-rocblas.md)（同形状，本轮最快 `Triton` 配置）：**`97.33 TFLOPS`**。

同样调用了矩阵硬件指令 `v_mmac`，为什么从指令极限到端到端算子会拉开这么大差距？本节先以 **BW100（`gfx936`）** 为基线拆解单条 `16×16×16` MMAC 指令的 Lane 协作、VGPR 打包与 K 维累加机制，再将其与 1.1–1.4 的 Block 映射、LDS 分块、Swizzle 和寄存器累加器拼成一个完整的 **Tiled FP16 GEMM 执行骨架**，最后补充 **BW1100（`gfx938`）跨代对照** 与大模型推理（Prefill vs Decode）中的 MMAC 调优方法。

::: info 先认识这几个词

- **乘加** 把两个数相乘，再加到已有的部分和上，记为 `D = A × B + C`（FMA / MAC）。
- **累加器** 保存中间部分和的寄存器组（Accumulator），沿 `K` 维循环迭代时反复更新。
- **Tile** 从大矩阵切出的二维子块，按块搬入 LDS 或寄存器以提高复用率。
- **MMAC** DCU 专用矩阵乘加指令（Matrix Multiply-Accumulate），由一个 Wave64 的 64 个 lane 协同读取输入片段并更新一块矩阵输出。

:::

## 1. 从最小矩阵乘法到 `D = A × B + C`

在线性层 `D = A × B + C` 中，`A` 的每一行对应一个 token 的输入特征，`B` 的每一列对应一个输出通道的权重。缩小到 `2×2` 规模看左上角 `D[0,0]` 的计算：
1. 取 `A` 的第 0 行 `[1, 2]` 与 `B` 的第 0 列 `[5, 7]`；
2. 逐项相乘得 `1 × 5 = 5` 与 `2 × 7 = 14`；
3. 求和得 `19`；若该位置已有上一轮留下的部分和 `C[0,0] = 1`，则累加得 `D[0,0] = 20`。

**动手试一试：** 先手算右上角 `D[0,1]`，再点击下方网格核对 `A` 的行与 `B` 的列如何复用。

<MmacExercise kind="matrix" />

## 2. 指令形状里的 `M × N × K` 与单指令 FLOPs {#_1-指令形状里的-m、n、k}

指令助记符中的 `M × N × K` 定义了单条 MMAC 指令处理的子块维度：

| 字母 | 含义 | 对应片段维度 |
|---|---|---|
| `M` | 输出子块行数 | `A` 有 `M` 行，`D` 有 `M` 行 |
| `N` | 输出子块列数 | `B` 有 `N` 列，`D` 有 `N` 列 |
| `K` | 每个输出元素单次累加的乘积项数 | `A` 有 `K` 列，`B` 有 `K` 行 |

以 BW100 最常用的 FP16 矩阵指令 `16×16×16` 为例：
- 输出子块共有 `16 × 16 = 256` 个元素；
- 每个元素完成 `16` 次乘加（1 次乘法 + 1 次加法 = `2 FLOPs`）；
- **单条指令总浮点运算量** = `2 × 16 × 16 × 16 = 8192 FLOPs`。

对比普通 VALU（FP32 单周期每线程 1 次或打包 2 次乘加，BW100 E07 测得 `20.21 TFLOPS`），MMAC 专用矩阵路径将单条指令承载的算术量提升了一个数量级以上（BW100 E07 测得 `333.49 TFLOPS`，为 VALU FP32 的 **16.5 倍**）。

## 3. 一个 Wave64 如何协同计算 `16×16×16` {#_2-一个-wave-怎样合起来算}

<span id="揭开黑盒-bw100-上-64-个-lane-究竟怎么分担-16×16×16"></span>

单条 MMAC 指令并不由单个线程算完整个 `16×16` 矩阵，而是由 **一个 Wave64 的 64 个 lane 按硬件固定布局协同分担**：每个 lane 只需把属于自己的少数几个输入元素装进 VGPR，指令执行完后，每个 lane 拿回属于自己的 `256 / 64 = 4` 个输出结果。

下方映射图来自 **BW100（`gfx936`）** 实机探针（并与 BW1100 普通非 LIT 版本一致）。选定某个 Lane 后，`A`、`B` 网格高亮该 Lane 自己带入的元素，下方同时列出计算目标输出元素所需的全部协作 Lane：

<MmacExercise kind="lane" />

**普通 FP16 指令的精确坐标映射公式**（将 `lane ∈ [0, 63]` 拆分为行/列索引与 K 维分组）：
- `axis = lane % 16`：决定当前 lane 提供 `A` 的第 `axis` 行、`B` 的第 `axis` 列，并接收 `D` 的第 `axis` 行；
- `group = lane / 16`（整数除法，`0..3`）：决定该 lane 带入的 4 个连续 `K` 元素起始位置为 `4 × group`（即 `k = 4*group .. 4*group + 3`）；
- **结果写回列号**：该 lane 拿回的 4 个 FP32 输出位于 `D` 的第 `axis` 行，列号为 **`col = group + 4 × j`**（`j = 0, 1, 2, 3`）。

举例核对 **Lane 2**（`axis = 2, group = 0`）：
- 它带入 `A[2, 0..3]` 与 `B[0..3, 2]`；
- 计算 `D[2, 0]` 所需的全部 16 对元素中，`A` 的第 2 行来自 `Lane 2, 18, 34, 50`，`B` 的第 0 列来自 `Lane 0, 16, 32, 48`；
- 指令执行后，Lane 2 拿回 `D[2, 0]`、`D[2, 4]`、`D[2, 8]`、`D[2, 12]`。

::: tip 跨代布局差异提示：同形状指令的写回列序可能不同

在跨代架构 **BW1100（`gfx938`）** 上，带 `_lit_lts` 后缀的变体采用连续写回列序 **`col = 4 × group + j`**（例如 Lane 0 写回列 `0, 1, 2, 3`，与普通版的 `0, 4, 8, 12` 互为转置）。在上方组件切换布局即可对比，实测详情见 [BW1100 MMAC 实测](../labs/lab09-mmac-builtin-and-valu.md#bw1100-mmac)。编写底层手写 Kernel 或引导 AI Agent 生成 MMAC 代码时，**严禁跨架构硬套布局公式，必须以目标架构的小矩阵探针校验为准**。

:::

## 4. 四个 FP16 如何打包装进两个 VGPR {#vgpr-packing}

根据第 3 节的映射，每个 lane 需要向指令提供 4 个 `A` 元素（FP16）、4 个 `B` 元素（FP16），并读写 4 个 `C/D` 累加器元素（FP32）。对应到 BW100 [E07](../labs/lab09-mmac-builtin-and-valu.md) 由 `__builtin_hcu_mmac_f32_16x16x16_f16` 编译出的真实汇编：

```asm
v_mmac_f32_16x16x16_f16 v[1:4], v[5:6], v[7:8], v[1:4]
;                      新结果 D  输入 A  输入 B  旧部分和 C
```

按单个 lane 的 32 位 VGPR 逐一核对位宽：
- **`v[5:6]`（输入 `A`）**：2 个 32 位 VGPR = 64 bit，恰好紧密打包 `64 / 16 = 4` 个 FP16；
- **`v[7:8]`（输入 `B`）**：同样用 2 个 VGPR 打包 4 个 FP16；
- **`v[1:4]`（累加器 `C` 与新结果 `D`）**：4 个 32 位 VGPR，各存放 1 个 FP32 部分和（原地更新）。

在下方交互组件中固定单侧输入为 **2 个 VGPR（64 bit）**，切换 `FP16 / BF16 / INT8 / INT4`，观察更窄的数据类型如何在相同寄存器位宽内打包更多 `K` 维元素（从而在单条指令内增大 `K` 并提升算力）：

<MmacExercise kind="pack" />

注意不同精度与形状的寄存器数以目标 ISA 为准：例如 FP32 `16×16×4` 每侧只需 1 个 VGPR（32 bit），FP64 累加需要 8 个 VGPR，整数路径（INT8 / INT4）累加器通常为 `i32`（INT32）。

## 5. 沿 `K` 维分段累加与 BW100 实操铁律 {#k-accumulate}

实际矩阵的 `K` 往往远大于 16（例如隐藏维度 `4096`）。计算 `A(16×64) × B(64×16)` 时，沿 `K` 拆成 4 段长度 16 的子块：先将累加器清零，随后每条 MMAC 指令把当前段的乘积累加到同一个 `v[1:4]` 寄存器组中。

点击下方「下一步」，追踪 `D[0,0]` 在 4 个 K 段中的部分和变化（`A` 第 0 行全 1，`B` 第 0 列在四段中分别全为 1、2、3、4，四段增量依次为 `16, 32, 48, 64`）：

<MmacExercise kind="accumulate" />

::: warning BW100（`gfx936`）写 MMAC 代码的两条实测红线

1. **累加器不会自动清零**：MMAC 硬件语义严格为 `D = A × B + C`。BW100（DTK 26.04.1）实测传入非零初始值 `C_in = 100 + i`（`A=1, B=1, K=16`），输出严格等于 `116 + i`。开启新输出块前必须显式将累加寄存器初始化为 `0.0f`。
2. **严格按目标架构核对 builtin 与 `.s` 助记符**：带 `_lit_lts` 后缀的 builtin 依赖 `hcu-mmop4-insts`（仅 `gfx938` 及更新架构支持）；在 **BW100（`gfx936`）** 上必须使用 3 参数 builtin（如 `__builtin_hcu_mmac_f32_16x16x16_f16`），且 `gfx936` **不支持原生 FP8 MMAC**（跨代至 BW1100 `gfx938` 才新增 `v_mmac_f32_16x16x32_fp8_fp8`）。

:::

**BW100（`gfx936`，64 CU）多精度持续发射峰值参考**：

| 精度与指令形状 | 累加器类型 | 64 CU 实测持续发射峰值 | 口径与备注 |
|---|---|---:|---|
| `FP32` `16×16×4` | `FP32` | **`21.08 TFLOPS`** | 2026-12-25 持续发射探针 |
| `FP16` `16×16×16` | `FP32` | **`328.34 ~ 333.49 TFLOPS`** | 探针 `328.34` / E07 8 链 `333.49` |
| `BF16` `16×16×16` | `FP32` | **`331.36 TFLOPS`** | 2026-12-25 持续发射探针 |
| `INT8` `16×16×32` | `INT32` | **`662.75 TOPS`** | 为 FP16/BF16 的 2×（见 4.2 W8A8） |

## 6. 拼回完整算子：一个最小 Tiled FP16 GEMM 的微架构解剖 {#_3-从读取-tile-到写回结果}

现在把 1.1–1.5 全部部件拼回算子 B——一个在 BW100 上计算 `4096 × 4096 × 4096` FP16 矩阵乘法的标准 **Tiled GEMM**（以 E09 Triton 基准配置 `BM=128, BN=128, BK=32, 4 warps` 为例，逐层对照微架构机制）：

| 执行阶段 | Tiled GEMM 中的具体动作（`128×128×32`, 4 wave） | 对应的微架构约束与章节 |
|---|---|---|
| **① Grid 切分与 L2 排布** | 将 `4096×4096` 切成 `32×32 = 1024` 个 Block（恰好为 64 CU 的 16 倍，无波量化尾波）；按 `GROUP_M = 8` 对 Block 编号重排 | [1.1 Block 映射](../01-overview/software-stack.md) · [1.3 L2 复用](../03-memory/memory-hierarchy.md)（E09 实测 TCC 命中率从 `75.0%` 升至 `86.6%`） |
| **② HBM → LDS 分块加载** | 每轮 K 迭代，4 个 wave（256 线程）以合并 128-bit 向量指令将 `A_tile (128×32)` 与 `B_tile (32×128)`（合计 `16 KiB`）载入 LDS，并以 XOR Swizzle / Padding 布局避免 32-bank 冲突，随后执行 `__syncthreads()` | [1.3 合并访存、Swizzle 与双缓冲](../03-memory/memory-hierarchy.md)（若开启双缓冲，需严控总 LDS ≤ 32 KiB 以免触发 2→1 Block/CU 的 1.75× 悬崖） |
| **③ Wave 切分与 VGPR 累加器** | 块内 4 个 wave 瓜分 `128×128` 输出块（例如按 `2×2` 切分，每 wave 负责 `64×64` = `4×4 = 16` 个 `16×16` 子块）。每个子块每 lane 需 `4` 个 FP32 累加器，16 个子块共占 `64` 个累加器 VGPR（其余 VGPR 放 A/B 片段与地址），总 VGPR 控制在 `≤ 256` 确保 `scr == 0` | [1.4 VGPR 堆、Spill 与 ILP](../04-scheduling/occupancy-and-roofline.md)（16 组独立累加器同时构成充足的波内 ILP，掩盖 MMAC 流水延迟） |
| **④ K 维内循环（LDS → VGPR → MMAC）** | 沿 `BK = 32` 分为 2 段 `K = 16`：用宽指令 `ds_read_b128` 从 LDS 取出当前 A/B 片段进 VGPR，连续发射 `16` 条互不依赖的 `v_mmac_f32_16x16x16_f16` 更新 16 组累加器；同时可异步预取下一轮 `K` 的 HBM 数据 | [1.3 `ds_read_b128`](../03-memory/memory-hierarchy.md) · [1.5 第 8 节流水线](#_5-怎样读延迟和吞吐) |
| **⑤ 写回全局内存** | 全部 `4096 / 32 = 128` 轮 K 迭代完成后，将 16 组 FP32 累加器转换为 FP16，按第 3 节的 Lane 映射写回全局内存 `D` | [1.5 第 3 节写回布局](#_2-一个-wave-怎样合起来算) |

对照这张拆解表，就能解释开篇的三组 BW100 实测差距：
- **E07（`333.49 TFLOPS`）** 只执行第 ④ 步的纯寄存器 `v_mmac` 发射，零 HBM/LDS 访存与同步；
- **E09 `rocBLAS`（`257.08 TFLOPS`）** 实现了深度调优的双缓冲与寄存器分块（`212 arch_vgpr, 65536 B LDS, scr=0, SQ_WAIT_INST_LDS=3.93 M`），几乎把访存完全隐藏在 MMAC 背后；
- **E09 `Triton 基准`（`97.33 TFLOPS`）** 虽然同样生成了 `v_mmac` 且 `scr=0`，但 `SQ_WAIT_INST_LDS` 高达 `212.54 M`（是 rocBLAS 的 50 倍以上），说明大量周期耗费在 LDS 等待与流水未充分重叠上。

::: tip 工程中三种调用 MMAC 的层级

- **模型/框架层（PyTorch / vLLM / SGLang）**：调用 `torch.matmul` 或 `lightop` 线性层算子，框架自动分派至 `rocBLAS` / 汇编算子库。[E09 实测](../labs/lab07-triton-gemm-vs-rocblas.md)
- **DSL 编译器层（Triton）**：通过 `acc = tl.dot(a, b, acc)` 表达块级乘加，编译器根据目标架构 lowering 为 `v_mmac_*`，务必通过导出 `.s` 核对指令生成与 `scr=0`。
- **底层 HIP C++ 层**：直接调用架构支持的 builtin（如 `__builtin_hcu_mmac_f32_16x16x16_f16`）或内联汇编，手动编排 Lane 布局与 `s_waitcnt` 流水。

:::

## 7. 跨代参照：BW1100（`gfx938`）指令微基准 {#bw1100-isa}

> **硬件口径提示**：本节及第 9 节默认计算器采用 **跨代卡 BW1100（`gfx938`）** 的外部复测数据，与前文主基线 **BW100（`gfx936`, 64 CU）** 属于不同硬件代际，不可直接混用参数。

以下数据采集于 **BW1100（`gfx938`）、DTK 26.04.1、2026-12-07**（来源：`hcu-isa-bench` 工作簿「对比表3-按dtype分档」），按输入 dtype 与形状展示寄存器常驻条件下的最高算力与最高指令速率（浮点用 TFLOPS，整数用 TOPS）。[hcu-isa-bench 原始用例与证据](https://developer.sourcefind.cn/codes/tsoc/hcu-isa-bench)

<MmacPerformance kind="chart" />

对比图中 INT8 与 INT4 可观察到一个重要规律：该组 INT4 的 `K` 从 32 翻倍至 64（单条指令运算量翻倍），但最高指令速率从 `0.427` 降至 `0.230 MMAC/CU/cycle`，最终算力仅从 `604.15` 增至 `651.79 TOPS`（增幅约 `7.9%`）。这说明实际吞吐由**单指令运算量 × 指令发射速率**共同决定，不可仅凭位宽减半推算算力翻倍。

## 8. 延迟 vs 吞吐：为何需要多组独立累加器 {#_5-怎样读延迟和吞吐}

回到第 5 节沿 K 维连续累加的场景：
- **指令延迟（Latency）**：后一条 MMAC 更新**同一个累加器**时，必须等待前一条写回完成所需的周期数；
- **指令吞吐（Throughput）**：当一个 wave 同时维护**多组互不依赖的累加器**（例如第 6 节 Tiled GEMM 里每个 wave 维护的 16 个子块）并轮流发射 MMAC 时，单位时间内可以完成的运算总量。

下方时间线用一组假设数字演示两者区别（假设单条指令延迟 8 周期、独立指令最小发射间隔 2 周期）。切换「同一个累加器」与「多组独立累加器」观察流水气泡变化：

<MmacExercise kind="pipeline" />

对照 **BW100 E07 实测**：
- **单条依赖链（延迟）**：用 `clock64()` 测量 4096 次串联更新同一累加器，测得约 **`10.01 tick/指令`**（含循环与计时边界）；
- **8 路独立累加链（吞吐）**：4096 个 wave 每轮交替更新 8 组互不依赖的累加器，连续 4096 轮共完成约 `1.10 × 10¹² FLOPs`，耗时 `3.2970 ms`，测得 **`333.49 TFLOPS`**。[E07 完整数据与 ISA](../labs/lab09-mmac-builtin-and-valu.md)

## 9. 通用算力估算计算器（跨代推演） {#mmac-calculator}

单卡理论/经验算力遵循同一换算公式：

$$\text{算力（TFLOPS / TOPS）} = \frac{(2 \times M \times N \times K) \times R \times \text{CU 数} \times \text{频率（GHz）}}{1000}$$

其中 $R$ 为每 CU 每周期平均发射的 MMAC 指令数（`MMAC/CU/cycle`）。计算器默认加载主基线 **BW100（`gfx936`，64 CU、1.3 GHz、FP16 实测等效速率 `R ≈ 0.489`）**，也可一键切换至 **BW1100（`gfx938`，72 CU、1.2 GHz）** 搭配第 7 节实测速率 $R$ 做跨代推演。

<MmacPerformance kind="calculator" />

## 10. 大模型推理中如何优化 MMAC：Prefill vs Decode {#mmac-in-llm}

把线性层记作 `A(M×K) × B(K×N)`，其中 `M` 为本步合批后的 token 总数，`K`、`N` 为模型隐藏维度与投影维度：
- **Prefill 阶段（大 `M`，如 512 ~ 8192）**：位于 Roofline 右侧（Compute-bound），16×16 输出块几乎 100% 填满，核心优化目标是拉高 MMAC 发射效率、消除 LDS 等待和做好双缓冲。
- **Decode 阶段（小 `M`，如 1 ~ 32）**：一方面按 [1.4 Roofline](../04-scheduling/occupancy-and-roofline.md#_6-5-roofline-模型与-bw100-对照) 算例已退化为 Memory-bound（瓶颈在读取权重矩阵的 HBM 带宽）；另一方面，如果照搬 Prefill 的大 `BM` 分块或 `16×16` 对齐，大量行槽位会被零填充浪费。拖动下方 `M` 滑块，观察 `M < 16` 时单个 `16×16` 矩阵块的有效行比例：

<MmacExercise kind="utilization" />

面向真实大模型推理的 MMAC 四步排查流程（人读或指导 Agent 均适用）：
1. **分阶段采集热点与精确形状**：在 vLLM / SGLang 真实负载下用 `torch.profiler` 与 `hipprof` 分别记录 Prefill 与 Decode 的 Top-K 线性层 / MoE Grouped GEMM，记下 `(M, N, K)`、dtype 与当前派发后端。[Profiling 工具链](../profiling/01-toolchain-overview.md)
2. **检查 `.s` 汇编确认硬件路径**：在导出汇编中搜索 `v_mmac_*` 和 `.vgpr_spill_count`。若未生成 `v_mmac`，先核对设备代际支持（如 `gfx936` 无原生 FP8）、矩阵对齐与数据类型；若 `scr > 0`，先消溢出再调分块。
3. **按 Roofline 区间选择改法**：
   - 大 `M`（Compute-bound）：优先检查 `SQ_WAIT_INST_LDS`、`SQ_LDS_BANK_CONFLICT`、`TCC_HIT`（调整 `GROUP_M`）与多累加器交错（ILP），并严守 32 KiB LDS 台阶与 256 VGPR 上限；
   - 小 `M`（Memory-bound）：优先采用小 `BM` 专用 Tile、**Split-K**（防止输出块太少触发 64 CU 波量化）以及 **W8A8 / W4A16 量化**（减少权重 HBM 搬运量，注意 W4A16 需控制 VALU 反量化指令数）。
4. **严格验证闭环**：先通过 FP32 参考实现数值对拍，再在无 profiler 状态下独立计时，最后回到目标推理框架验证 TTFT / TPOT / 吞吐收益。

::: tip 结合 E09 练习多指标联合诊断

在 [E09](../labs/lab07-triton-gemm-vs-rocblas.md) 中，仅把 `BK` 从 32 改为 16，`arch_vgpr` 从 144 降至 112，`SQ_WAIT_INST_LDS` 从 `212.54 M` 降至 `151.18 M`，但无 profiler 耗时反而从 `1.4120 ms` 升至 `1.4973 ms`。任何调优决策都必须以“独立计时 + 资源元数据 + PMC 计数”三者联合为准，不可凭单个计数器下降就判定优化生效。

:::

## 11. 实机验证与动手实战 {#mmac-experiments}

| 实验与档案 | 硬件口径与验证目标 |
|---|---|
| [E07 · MMAC 与 VALU 吞吐](../labs/lab09-mmac-builtin-and-valu.md) | **BW100（`gfx936`）**，寄存器常驻条件下实测 MMAC / VALU 峰值与单依赖链延迟 |
| [E09 · Triton GEMM 消融](../labs/lab07-triton-gemm-vs-rocblas.md) | **BW100（`gfx936`）**，对比 rocBLAS 与多组 Triton 配置的独立计时、ISA 与 PMC |
| [BW1100-ISA-01 外部复测](https://developer.sourcefind.cn/codes/tsoc/hcu-isa-bench) | **BW1100（`gfx938`）**，核对普通 / `_lit_lts` 写回布局、多精度指令吞吐（139 用例：111 成功、28 失败） |

### 动手实战 · 手算一个元素，再在 BW100 上校验整块 {#_4-动手实战-·-手算一个元素-再校验整块}

下面在 BW100 上启动 1 个 64 线程的 Block，用 1 条 `v_mmac_f32_16x16x16_f16` 指令完成整块 `16×16` 输出计算。输入规则：`A[r, k] = 2*r + k`，`B` 为单位矩阵（对角线为 1，其余为 0），初始累加器 `C` 全为 1。

先手算 `D[2, 3]`：`A` 的第 2 行与 `B` 的第 3 列相乘，仅 `k = 3` 项非零，加上初值 1 得 `(2×2 + 3) × 1 + 1 = 8`。按第 3 节普通布局公式：行号 2 对应 `axis = 2`，列号 3 对应 `group = 3, j = 0`，因此由 **Lane 50**（`3 × 16 + 2`）写回。从仓库根目录编译并运行验证：

```bash
cd experiments
hipcc -O3 -std=c++17 --offload-arch=gfx936 -save-temps tutorial_mmac_tile.hip -o tutorial_mmac_tile
./tutorial_mmac_tile
grep -m 1 'v_mmac_f32_16x16x16_f16' tutorial_mmac_tile-hip-amdgcn-*-gfx936.s
```

BW100 实机输出与生成的目标指令：

```text
D[2,3] = 8 | 256 outputs verified
```

```asm
v_mmac_f32_16x16x16_f16 v[0:3], v[4:5], v[6:7], v[0:3]
```

::: tip 进阶校验：如何用非对称矩阵 `B` 验证行列顺序？

本例输出 `D[r, c] = 2r + c + 1` 非对称，若结果矩阵发生转置会立刻校验失败。如需进一步验证 `B` 的行列索引是否写反，可将设备端改为 `b[j] = (k == (axis + 1) % width) ? 2.0f : 0.0f`，CPU 参考累加式同步改为 `expected += (2 * row + k) * ((k == (col + 1) % width) ? 2.0f : 0.0f)`，重新编译后手算核对 `D[2, 3] = (2×2 + 4) × 2 + 1 = 17`。

:::

### 完整校验程序源码（`tutorial_mmac_tile.hip`）

<<< ../../experiments/tutorial_mmac_tile.hip{cpp}

## 12. 思考题 {#_6-思考题}

1. 同一个 `16×16` 输出块的归约长度变为 **32**。沿 `K` 维拆成两段连续执行两条 `16×16×16` FP16 MMAC，总浮点运算量是多少？两段之间的中间部分和保存在什么精度与多少个 VGPR 中？
2. 在第 6 节的 `128×128×32` Tiled GEMM 中，如果每个 wave 负责 16 个 `16×16` 输出子块，仅累加器本身在每线程会占用多少个 VGPR？为什么不能为了追求更高 ILP 而无限增大每个 wave 负责的输出子块数量？

::: details 查看答案

1. 每条 `16×16×16` 指令完成 `2 × 16 × 16 × 16 = 8192 FLOPs`，两段合计 **16,384 FLOPs**。中间部分和以 **FP32** 精度保存在当前 lane 的 **4 个 VGPR**（如 `v[0:3]`）中，直接作为第二条指令的累加输入。
2. 每个 `16×16` 子块占 4 个 FP32 VGPR，16 个子块共占 **`16 × 4 = 64` 个 VGPR**。不能无限扩大单 wave 输出子块，因为 BW100 单线程硬上限为 **256 VGPR**——一旦累加器加上 A/B 片段与地址寄存器超过 256，编译器会静默触发 VGPR Spill（溢出到 HBM Scratch，实测性能可暴跌 **22.9×**）；即便未超 256，跨过 `137 / 256` 等 VGPR 台阶也会压低驻留 wave 数。

:::

至此，算子 A（`Fused Add + RMSNorm`）与算子 B（`Tiled FP16 GEMM`）已把 DCU 微架构的全部核心组件串成一条完整链路。下一节用三分钟白板复述把整套诊断框架固化下来。

[继续 1.6 · 三分钟白板复述与双算子自检](../01-overview/whiteboard-review.md)
