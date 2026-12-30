# 4.5 大模型关键算子映射、六步优化法与硬件反馈

本页是 [海光 DCU 大模型推理性能优化方法论总纲](../00-plan/methodology.md) 在具体算子层的落地手册，将全站沉淀的 DCU 微架构知识、Profiling 工具链与 [Agent 约束层](../05-modeling/auto-analysis.md) 汇总为算子映射表与六步排查流程。

## 相关实测案例

- [E08 · 融合 RMSNorm（PyTorch vs `lightop` vs Triton）](../labs/lab06-triton-lightop-rmsnorm.md)
- [E09 · Triton GEMM 计时、ISA 与 PMC 消融](../labs/lab07-triton-gemm-vs-rocblas.md) · [E10 · 真实推理 Shape 调优](../labs/lab10-triton-gemm-tuning.md)
- [4.1 · SGLang Dense/MoE 热点与 RCCL 实测](../llm-opt/01-framework-profiling.md) · [4.2 · W8A8 与 MoE Grouped GEMM](../llm-opt/02-gemm-and-moe.md) · [4.3 · FA2 与 PagedAttention](../llm-opt/03-attention-kvcache.md)
- [4.4 · Persistent Kernel 范式拆解（LSTM MMAC）](lstm-persistent-kernel.md)
- [面向 AI Agent 的微架构约束卡与诊断决策树](../05-modeling/auto-analysis.md)

---

## 一、大模型推理关键算子 → DCU 硬件资源映射表

| 算子类别 | 重点硬件资源 | 典型瓶颈与优先检查项 | 对应前置章节 |
|---|---|---|---|
| **Prefill GEMM** | MMAC、LDS、VGPR、L2 | 未生成 `v_mmac`、LDS Bank Conflict / 32 KiB 悬崖、双缓冲重叠不足、`GROUP_M` L2 命中低 | [1.3](../03-memory/memory-hierarchy.md) · [1.5](../02-compute/mmac.md) · [4.2](../llm-opt/02-gemm-and-moe.md) |
| **Decode GEMM / 量化** | HBM、VMEM、VALU、调度器 | 小 `M` 退化为 Memory-bound、64 CU 波量化（需 Split-K）、W4A16 反量化占用 VALU 串行流水 | [1.2](../02-compute/cu-and-simt.md) · [1.4](../04-scheduling/occupancy-and-roofline.md) · [4.2](../llm-opt/02-gemm-and-moe.md) |
| **MoE Grouped GEMM** | MMAC、调度器、SGPR/VGPR | 路由发散（需先按专家重排）、多专家多次 Launch 开销、小 `M_e` 负载不均 | [1.2](../02-compute/cu-and-simt.md) · [4.2](../llm-opt/02-gemm-and-moe.md) |
| **FlashAttention (Prefill)** | MMAC、LDS、VGPR、SFU | Online Softmax 规约同步（改用 Wave Shuffle）、VGPR Spill（`scr > 0`）、双缓冲越 32 KiB | [1.3](../03-memory/memory-hierarchy.md) · [4.3](../llm-opt/03-attention-kvcache.md) |
| **PagedAttention (Decode)** | HBM、VMEM、L2、调度器 | 非合并分页读取、小 Batch / GQA 铺不满 64 CU（需 Split-KV）、KV 带宽打不满 | [1.3](../03-memory/memory-hierarchy.md) · [4.3](../llm-opt/03-attention-kvcache.md) |
| **RMSNorm / Residual / RoPE** | HBM、VMEM、Wave Shuffle | 多 Kernel 中间张量 HBM 往返与 ~3 µs Launch 开销（需算子融合 + HIP Graph）、纯 LDS 树同步过重 | [1.1](../01-overview/software-stack.md) · [1.3](../03-memory/memory-hierarchy.md) · [4.1](../llm-opt/01-framework-profiling.md) |
| **TP AllReduce / EP All-to-All** | 卡间互联（RCCL）、Host 调度 | 通信与计算串行气泡、小消息延迟、未做通信与 Norm 融合 | [4.1](../llm-opt/01-framework-profiling.md) |
| **LSTM Persistent Kernel** | MMAC、LDS、VGPR、调度器 | 循环态片上常驻、资源驻留上限与跨步同步 | [4.4](lstm-persistent-kernel.md) |

---

## 二、Kernel 分析与优化六步法（人工与 Agent 共用）

### 第 1 步：明确计算任务与 Roofline 区间
记录算子的精确输入输出 Shape（区分 Prefill 与 Decode）、数据类型、理论 FLOPs、最少逻辑读写字节数与计算强度，对照 BW100 经验拐点（VALU FP32 `14.8 FLOPs/B`、MMAC FP16 `244 FLOPs/B`）确定属于 Memory-bound 还是 Compute-bound。

### 第 2 步：明确线程映射与并行粒度
检查 Grid Size、Block Size（必须为 `64` 倍数）、每块 wave 数、是否存在 64 CU 波量化尾波（例如 Block 总数略大于 64 倍数），以及单线程工作量是否过轻导致触发 `~3.86 ns/块` 派发瓶颈。

### 第 3 步：核对 `.s` 静态资源与零溢出红线
使用 `hipcc -save-temps` 或 Triton 导出 `.s` 汇编，优先检查：
- `.vgpr_count`（硬上限 256，BW100 物理堆 `192 KiB/SIMD`）与 **`.vgpr_spill_count == 0`**；
- `.sgpr_count`（硬上限 100，超限会溢出到 VGPR）；
- 静态与动态 LDS 总量（是否逼近或越过 `32 KiB` 双块驻留悬崖）；
- 实际驻留上限（BW100 软件栈封顶 `32 wave/CU`）。

### 第 4 步：核对关键指令生成与访存模式
在 `.s` 汇编中确认预期指令是否生效：计算密集型矩阵乘是否生成 `v_mmac_*`，访存密集型算子是否生成 128-bit `global_load_dwordx4` / `ds_read_b128`，行规约是否使用 Wave Shuffle（`permute/dpp`）而非多轮 `s_barrier`，以及内层循环是否存在多余的 VALU 整数开销。

### 第 5 步：用独立 PMC 锁定首要瓶颈
按 [2.2 PMC 工具链](../profiling/02-hipprof-and-parser.md) 单独运行 `hipprof --pmc --pmc-type 3` 并用 `parse_hipprof_pmc.py` 解析，对照 [Agent 诊断决策树](../05-modeling/auto-analysis.md#agent-decision-tree) 判定首要瓶颈：
- `scr > 0`（寄存器溢出）；
- `SQ_LDS_BANK_CONFLICT`（32-bank 冲突）；
- `SQ_WAIT_INST_LDS`（LDS 等待与流水未重叠）；
- `TCC_HIT / TCC_MISS`（8 MiB L2 局部性差）；
- `TCP_TCP_TA_DATA_STALL_CYCLES`（非合并访存或带宽饱和）；
- 极短耗时 `~3 µs`（Launch 开销主导，需融合或 HIP Graph）。

### 第 6 步：单变量对照、严格对拍与无 Profiler 计时
每次仅改动一个正交变量（如 Block 大小、Tile 尺寸、XOR Swizzle、`GROUP_M`、Split-K 或算子融合），按固定门禁验证：**FP32 参考结果对拍 → `.s` 静态审查 → 无 profiler 独立多轮中位数计时 → 独立 PMC 复核 → 回到 vLLM/SGLang 验收端到端 TTFT/TPOT**。不仅记录加速比，同时写清因果机制（避免出现 E09 `BK=16` 那样单个计数器下降但耗时反增的误判）。

---

## 三、向海光 DCU 研发侧持续确认与反馈的清单

结合 BW100（`gfx936`）实测与 BW1100（`gfx938`）及下一代 DCU 演进需求，首批实测反馈靶点（详见 [方法论总纲 · 支柱 4](../00-plan/methodology.md#支柱-4-实测驱动的软硬件协同反哺机制)）按软硬件模块归类如下：

| 反馈方向 | 已观测问题 / 待确认细节 |
|---|---|
| **驻留与资源上限** | BW100 运行时标称 `40 wave/CU` 但软件栈实测封顶 `32 wave/CU`；下一代 DCU 的实际驻留上限、VGPR 物理堆（是否仍为 `192 KiB/SIMD`）与 SGPR 分配粒度 |
| **MMAC 指令与算子库覆盖** | 跨代 builtin 命名统一性（如 `gfx938` `new_fp8_fp8` clang 未识别但内联汇编可用）、LIT vs non-LIT 写回布局官方文档，以及补齐 `lightop.gemm_w8a8_smooth` 在 `16×12288×4096` 等 Decode 形状的覆盖 |
| **高频短内核与 MoE 对齐融合** | `Qwen3-8B` Decode 单步触发 `288` 次 `rotary_embedding_kernel`（`1.35 ms`），以及 `Qwen3.6-35B-A3B` MoE 中 `_hcu_moe_align_stage2/3` 占 Decode 纯 GPU 时间 `22.9%`，推动默认融合路径落地 |
| **编译器与 Triton 后端** | Triton 3.6.0 已实现零溢出与 `v_mmac` 生成，但 E10 实测 `SQ_LDS_BANK_CONFLICT` 仍高达 `1.40 conflicts/LDS inst`，大矩阵算力（`130 TFLOPS`）仅达 `rocBLAS`（`260 TFLOPS`）的一半 |
| **Profiling 与仿真工具** | `hipprof` 各 PMC 计数器的精确单位与跨 CU 聚合口径文档、Stall 细分指标及 DCUSIM 内部仿真流程 |
