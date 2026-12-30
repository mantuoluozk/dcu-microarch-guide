# 研究路线图与更新日志

## 2026-12-30 · BW1101（`gfx938`）全量跨代基线与全站体验精修

- **上线 [BW1101 / gfx938 跨代实测基线档案](baselines/bw1100-gfx938.md)**（同版 `DTK 26.04.1` 空闲卡实测）：
  - **底层微基准与探针**：实测 E01 `float4` 拷贝带宽 **`1798.0 GB/s`（+31.5%）**、96 GiB 显存（+50%）、实测驻留仍封顶 `32 wave/CU`、E04 低驻留 ILP 提速 **`2.45×`**、原生 FP8 MMAC `v_mmac_f32_16x16x32_fp8_fp8` 实测 **`642.81 TFLOPS`**，并确认 `gfx938` 仍强制 `page_size % 64 == 0`（G9 跨代适用）；
  - **多卡通信（HSW 全互联 vs PCIe）**：8 卡 HSW `64 MiB` RCCL AllReduce 达 **`116.1 GB/s`（`2.45×`）**，生成跨代对比图；
  - **推理算子对比**：`rocBLAS` Prefill `4096³` 达 **`308.8 TFLOPS`**、Decode `1490.4 GB/s`、MoE Masked 达 **`200.5 TFLOPS`（+24.7%）**、FA2 Prefill 达 **`196.8 TFLOPS`（1.72×~1.97×）**、INT8 W8A8 达 **`476.4 TOPS`**；同时捕捉到 Triton 最优分块跨代反转与 `aiter.gemm_a8w8_opus`（FP8）当前算子库落差（`49 TFLOPS`）。
- **完成全部 3 项历史微基准升级（E03 / E05 / E08）与四门禁端到端标杆案例**：[E03](labs/lab03-branch-divergence.md) 补齐 64 路重型分支实测（`65.76×`），[E05](labs/lab05-wave-shuffle-reduction.md) 补齐多场景对照，[E08](labs/lab06-triton-lightop-rmsnorm.md) 落地 **`Fused Add + RMSNorm`（`1677.8 GB/s`，`8.01×`）完整四门禁与真实 `diff_hipprof_pmc.py` G8 拦截演示**。
- **补齐 BW1101 HSW 8 卡 MoE EP All-to-All（`EP=8` 达 `84.8 GB/s`）与同硬件 `DTK 26.10` 对照**（PagedAttention Decode 跃升 `1.92×` 至 **`1280.9 GB/s`**，Triton Decode 提速 `+22%~27%`），同步写入 [BW1101 档案](baselines/bw1100-gfx938.md) 与 [`dcu-arch-profile.yaml`](/data/dcu-arch-profile.yaml)。

## 2026-12-25 · 双算子主线重构与 Agent 约束层上线

- **BW100（`gfx936`，DTK 26.04.1）14 项微架构专项探针归档**：确认实测驻留封顶 `32 wave/CU`（标称 40）、物理 VGPR 堆 `192 KiB/SIMD`、`scr=0` 与 `__launch_bounds__` 溢出陷阱、SGPR 硬上限 `100` 溢出至 VGPR、`32 KiB` LDS 双缓冲台阶（`1.75×`）、`ds_read_b128` 带宽 `18.39 TB/s`、VALU FP/INT `99.1%` 串行、64 CU 波量化（`1.89×`）及多精度 MMAC 峰值阶梯，归档于 [BW100 基线档案](baselines/bw100-gfx936.md)。
- **第一部分（1.1–1.6）双算子贯穿改版**：以 `Residual Add → Fused Add + RMSNorm` 与 `Tiled FP16 GEMM` 串联全部微架构概念，在 1.4 补齐微观/宏观两层“时间片”与三级流水线气泡视角，新增 `128×128×32` Tiled GEMM 解剖与 Prefill/Decode Roofline 对比，统一 32 wave/CU 与跨代硬件口径。
- **发布《海光 DCU 大模型推理性能优化方法论总纲》**：上线 [方法论总纲](00-plan/methodology.md)，以“四层流水线气泡消除漏斗（L0→L3）+ 四条工程支柱”统领全站，沉淀 4 个实测反直觉反例与跨代/Agent 协同范式。
- **发布面向 AI Agent 的微架构约束卡**：上线 [自动优化闭环与诊断决策树](05-modeling/auto-analysis.md) 及机器可读 [`dcu-arch-profile.yaml`](/data/dcu-arch-profile.yaml)，沉淀 G1–G9 硬红线与四步验证门禁。
- **第四部分全流程实机压测与 E10 落地（BW100 空闲卡实测）**：
  - [E10](labs/lab10-triton-gemm-tuning.md)：完成 `Qwen3-8B` 真实 Prefill/Decode Shape 的 Triton 3.6.0 与 `rocBLAS` 消融（Prefill 提速 43.8% 至 `130 TFLOPS`，Decode 窄块提速 `2.09×`，实证两段式 Split-K 规约开销陷阱），附独立 PMC 与 `diagnose_kernel.py` 诊断；
  - [4.1](llm-opt/01-framework-profiling.md)：完成 SGLang 0.5.18 运行 `Qwen3-8B`（BF16）的 HIP Graph ON vs OFF 压测（Decode TPOT 提速 `1.45× ~ 1.95×`）、`Qwen3.6-35B-A3B` MoE（TP=2）混合线性注意力热点拆解（Decode GPU Busy 仅 `12.2%`、路由对齐占 `22.9%`），以及 BW100 PCIe 节点 `TP=2/4/8` RCCL AllReduce 基准与 `aiter` 单阶段 IPC 对比；
  - [Agent Skill](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/skills/dcu-kernel-opt/SKILL.md)：打包仓库级 `skills/dcu-kernel-opt/SKILL.md`，可直接加载至 Antigravity / Claude Code / Codex 等 Agent 工具；
  - [4.2](llm-opt/02-gemm-and-moe.md)：完成 `lightop.gemm_w8a8_smooth` 实测（Prefill `464.9 TOPS` / `1.77×`，Decode `B=1` `1.70×`）与 `lightop.m_grouped_bf16_gemm_nt_masked` MoE Grouped GEMM 实测（`2.97× ~ 3.75×`）；
  - [4.3](llm-opt/03-attention-kvcache.md)：完成 Prefill FlashAttention-2 vs Eager（`S=4096` 提速 `11.96×`、省显存 `36.9×`）与 Decode PagedAttention 碎片页表带宽实测（`512 MiB` KV 达 `916.5 GB/s`），并修复 4.4 公式渲染。

## 2026-11-18 · BW100 基线复测与追加微基准

- [E01](labs/lab01-memory-coalescing.md) 修正跨步地址映射，单独对比向量化与合并度，增加全缓冲区校验。
- [E02](labs/lab02-lds-bank-conflict.md) 改用只读 LDS 循环，扫描 1–32 路布局并比较 Padding 与 XOR。
- [E04](labs/lab04-occupancy-ilp.md) 交叉测量四档驻留上限与四档独立加载链数量，核对 16 组配置的动态 LDS。
- [E06](labs/lab08-memory-latency-ladder.md) 测完完整随机环，拆出标量和向量加载路径，增加 TCC 命中率散点图。
- [E07](labs/lab09-mmac-builtin-and-valu.md) 复测 MMAC 与 VALU 指令吞吐，并保留设备 ISA。
- [E09](labs/lab07-triton-gemm-vs-rocblas.md) 以独立采集复测 rocBLAS 和各 Triton 配置，加入 BK、流水级数和分组顺序消融。

## 后续研究

- **多卡通信-计算重叠（Overlap）与融合通信**：在已完成 `TP=2/4/8` AllReduce 与 `EP=2/4/8` All-to-All 基准的基础上，进一步补充微批次双流通信-计算重叠及 `aiter.fused_allreduce_rmsnorm` 端到端收益实测。
- **原生 FP8 端到端算子库追平**：持续追踪 `DTK 26.10+` 中 `aiter` / `lightop` 原生 FP8 GEMM 与 FP8 Attention 的预重排实现，缩小与 BW1101 硬件原生 FP8 峰值（`642.8 TFLOPS`）的差距。
- **DCUSIM 仿真与工具链完善**：获取研发侧 DCUSIM 后补全 [2.3 仿真分析](profiling/03-isa-and-sim.md)。
