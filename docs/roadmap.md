# 研究路线图与更新日志

## 2026-12-25 · 双算子主线重构与 Agent 约束层上线

- **BW100（`gfx936`，DTK 26.04.1）14 项微架构专项探针归档**：确认实测驻留封顶 `32 wave/CU`（标称 40）、物理 VGPR 堆 `192 KiB/SIMD`、`scr=0` 与 `__launch_bounds__` 溢出陷阱、SGPR 硬上限 `100` 溢出至 VGPR、`32 KiB` LDS 双缓冲台阶（`1.75×`）、`ds_read_b128` 带宽 `18.39 TB/s`、VALU FP/INT `99.1%` 串行、64 CU 波量化（`1.89×`）及多精度 MMAC 峰值阶梯，归档于 [BW100 基线档案](baselines/bw100-gfx936.md)。
- **第一部分（1.1–1.6）双算子贯穿改版**：以 `Residual Add → Fused Add + RMSNorm` 与 `Tiled FP16 GEMM` 串联全部微架构概念，新增 `128×128×32` Tiled GEMM 解剖与 Prefill/Decode Roofline 对比，统一 32 wave/CU 与跨代硬件口径。
- **发布面向 AI Agent 的微架构约束卡**：上线 [自动优化闭环与诊断决策树](05-modeling/auto-analysis.md) 及机器可读 [`dcu-arch-profile.yaml`](/data/dcu-arch-profile.yaml)，沉淀 G1–G8 硬红线与四步验证门禁。
- **第四部分全流程方法论补全**：补齐 4.1（Prefill/Decode 画像、HIP Graph、多卡通信重叠）、4.2（Split-K、W8A8/W4A16、MoE Grouped GEMM）、4.3（FlashAttention、PagedAttention / Split-KV）并修复 4.4 公式渲染。

## 2026-11-18 · BW100 基线复测与追加微基准

- [E01](labs/lab01-memory-coalescing.md) 修正跨步地址映射，单独对比向量化与合并度，增加全缓冲区校验。
- [E02](labs/lab02-lds-bank-conflict.md) 改用只读 LDS 循环，扫描 1–32 路布局并比较 Padding 与 XOR。
- [E04](labs/lab04-occupancy-ilp.md) 交叉测量四档驻留上限与四档独立加载链数量，核对 16 组配置的动态 LDS。
- [E06](labs/lab08-memory-latency-ladder.md) 测完完整随机环，拆出标量和向量加载路径，增加 TCC 命中率散点图。
- [E07](labs/lab09-mmac-builtin-and-valu.md) 复测 MMAC 与 VALU 指令吞吐，并保留设备 ISA。
- [E09](labs/lab07-triton-gemm-vs-rocblas.md) 以独立采集复测 rocBLAS 和各 Triton 配置，加入 BK、流水级数和分组顺序消融。

## 后续研究

- **推理框架实机热点与算子验证**：在 BW100 / SGLang / vLLM 环境中完成 Dense / MoE 模型的真实 Prefill & Decode 热点抓包、E10 真实推理 Shape GEMM 调优，以及 Attention / KV Cache 实测归档。
- **历史微基准补齐标准复测**：将 E03（分支发散）、E05（Wave Shuffle）与 E08（融合 RMSNorm）纳入统一复测归档包。
- **下一代 DCU（BW1100 `gfx938` 及后续）跨代基线**：复跑 E01、E02、E04、E06、E07、E09 与 14 项探针，自动补全 `dcu-arch-profile.yaml` 的跨代对照字段。
- **DCUSIM 仿真与工具链完善**：获取研发侧 DCUSIM 后补全 [2.3 仿真分析](profiling/03-isa-and-sim.md)。
