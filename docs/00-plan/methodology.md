<script setup>
import MicroarchDiagram from "../.vitepress/theme/MicroarchDiagram.vue"
</script>

# 海光 DCU 大模型推理性能优化方法论总纲

本教程的目标不只是介绍 DCU 硬件名词或复现单个微基准，而是沉淀一套**可复用、可跨代迁移、可同时指导人类工程师与 AI Agent**的大模型推理性能优化方法论。

全站所有原理拆解（第一部分）、工具链（第二部分）、BW100 实机实验（第三部分 E01–E10）、推理框架实战（第四部分）以及 Agent 约束层，均统一收束于本页的<strong>“一个分层漏斗模型 + 四条工程支柱”</strong>。

---

## 一、核心诊断模型：四层流水线气泡消除漏斗（L0 → L3）

大模型推理的两个终极业务指标——<strong>TTFT（首字延迟）</strong>与 <strong>TPOT（单 token 生成延迟）</strong>——在硬件上的物理本质高度统一：**在从线上请求到达直至单条指令写回的整条执行链路上，定位当前占比最大的流水线空闲气泡（Stall Bubble），并按时间尺度自上而下依次消除。**

<MicroarchDiagram kind="funnel" />

### 四层漏斗的观测指标、决策阈值与 BW100 实证

| 层级 | 时间尺度 | 核心观测工具与指标 | 进入本层优先动作 | 本站 BW100 实测锚点 |
|---|---|---|---|---|
| **L0 · 服务调度层** | `ms ~ s` | 服务日志：排队时间、TTFT/TPOT 分布、Prefix Cache 命中率 | Continuous Batching、Chunked Prefill（时间片交错防长请求阻塞）、PD 分离、前缀缓存 | 理论归属框架调度层，先排除排队再测单批 |
| **L1 · 系统派发层** | `10 µs ~ ms` | [parse_sglang_trace.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/parse_sglang_trace.py)：**GPU Busy Ratio**、单步 Kernel 调用数、`hipprof --hip-trace` 通信气泡 | **开启 HIP Graph**、算子融合（消中间 HBM + 消启动次数）、MoE 单次启动 Grouped GEMM、TP/EP 通信-计算重叠 | [4.1 `Qwen3-8B`](../llm-opt/01-framework-profiling.md) 关闭 Graph 时 Decode GPU Busy 仅 **`34.2%`**（928 次启动），开 Graph 提速 **`1.95×`**；[E08 RMSNorm](../labs/lab06-triton-lightop-rmsnorm.md) 融合提速 **`19.21×`**；[4.2 MoE](../llm-opt/02-gemm-and-moe.md) 提速 **`3.75×`** |
| **L2 · 算子数据层** | `数百 cycle` | **Roofline 计算强度**（BW100 拐点：VALU `14.8` / MMAC `244 FLOPs/B`）、有效带宽（对比 `1.367 TB/s`）、`TCC_HIT` | **左侧（Memory-bound）**：W8A8/W4A16 减权重搬运、128-bit 合并访存、Decode 窄分块防半卡空转、PagedAttention `page_size=64` + Split-KV；<br>**右侧（Compute-bound）**：LDS 双缓冲、XOR Swizzle、`GROUP_M` 保 8 MiB L2 | [4.2 W8A8](../llm-opt/02-gemm-and-moe.md) Prefill **`464.9 TOPS`（`1.77×`）**、Decode `B=1` **`1.70×`**；[E10 Decode 窄块](../labs/lab10-triton-gemm-tuning.md) **`2.09×`**；[4.3 FA2](../llm-opt/03-attention-kvcache.md) **`11.96×`**、Paged KV 达 **`916.5 GB/s`** |
| **L3 · 微架构指令层** | `1 ~ 数十 cycle` | [diagnose_kernel.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/diagnose_kernel.py) + `.s` + `hipprof --pmc`：`scr`、`arch_vgpr`、`lds`、`SQ_LDS_BANK_CONFLICT`、`v_mmac_*` | 守住 G1–G9 红线（`scr==0`、禁盲目 `__launch_bounds__`、不跨 32 KiB 悬崖、64 倍数对齐、平衡 TLP/ILP、避开 VALU FP/INT 串行） | [E02](../labs/lab02-lds-bank-conflict.md) 消 32 路冲突 **`3.97×`**；[E04](../labs/lab04-occupancy-ilp.md) 低驻留加 ILP **`2.00×`**；[1.4 探针](../04-scheduling/occupancy-and-roofline.md) 规避 Spill **`22.9×`** 与波量化 **`1.89×`** |

### 为什么严禁跳过 L1 直接扎进 L3 调汇编？

看 [4.1 `Qwen3-8B` 实测](../llm-opt/01-framework-profiling.md) 的反面代价：当 `Batch = 16` 关闭 HIP Graph 时，单步 Decode 的纯 GPU 计算总共只花 `20.13 ms`，但墙钟跨度高达 `58.81 ms`（65.8% 是 Host 派发气泡）。如果此时花两周去 L3 把某个占比 10% 的算子优化快 1 倍（省 `1 ms`），端到端 TPOT 只从 `38.8 ms` 降到 `37.8 ms`（仅 2.5% 收益）；而先按 L1 漏斗打开 HIP Graph，1 分钟就能把 TPOT 压到 `19.89 ms`（**`1.95×`**），把 GPU 忙碌率拉满之后，再进 L2 引入 W8A8 或融合 RoPE，每一微秒算子收益才会 1:1 兑现到线上吞吐上。

---

## 二、四条可落地的工程方法论支柱

### 支柱 1：四门禁反直觉验证法（用证据取代经验猜测）

GPU 微架构是多资源非线性耦合系统，单凭直觉或单一指标极易做出负优化。任何改动必须强制通过四道门禁：**Gate 1 数值对拍（FP32 参考） → Gate 2 `.s` 静态审查 → Gate 3 无 profiler 独立计时 → Gate 4 独立 PMC 归因**。

本站 BW100 实机压测直接沉淀了四个最具警示意义的**反直觉反例**：

| 实测反例 | 表面直觉 / 局部好看指标 | 真实结果与根因 | 对应方法论规则 |
|---|---|---|---|
| **[1.4 `__launch_bounds__` 陷阱](../04-scheduling/occupancy-and-roofline.md)** | 强压 VGPR 提升 Occupancy（7 → 8 blk/CU）应该更快 | 诱发重度 VGPR Spill，性能反跌 **`18× ~ 36×`** | 宁可牺牲部分 Occupancy 换 ILP，严守 `scr == 0`（G1 / G2） |
| **[E09 Triton `BK=16`](../labs/lab07-triton-gemm-vs-rocblas.md)** | `arch_vgpr` 降 22%，`SQ_WAIT_INST_LDS` 降 29% | 无 profiler 独立耗时反而**变慢 6%**（K 循环分段翻倍） | 禁止凭单个 PMC 指标下降宣称提速（G8） |
| **[E10 两段式 Split-K](../labs/lab10-triton-gemm-tuning.md)** | `SPLIT_K=8` 让主 GEMM 内核本身快了 **74.9%**（`182.8 → 45.8 µs`） | 第二阶段独立规约 Kernel 吃掉 ~40 µs，总耗时 `86.3 µs` 反慢于 `SK=1`（`82.9 µs`） | 局部内核提速 ≠ 算子端到端提速，小 `M` Split-K 须避免额外启动 |
| **[4.2 Contiguous MoE](../llm-opt/02-gemm-and-moe.md)** | `tokens=64` 仅耗时 `0.115 ms`（看似快 `16.4×`） | 未按 `MT256x256x64` 做块对齐，数值误差高达 **`0.33`** | 未通过 Gate 1 数值校验的任何速度数字一律作废 |

### 支柱 2：硬件档案化的跨代迁移法（从 BW100 到 BW1100 与下一代 DCU）

底层优化经验最大的浪费是“换一代卡，人肉重新踩一遍坑”。本方法论将芯片特性抽象为两份标准化交付物：
1. **机器可读硬件档案（[dcu-arch-profile.yaml](/data/dcu-arch-profile.yaml)）**：统一字段口径，明确标注已实测值与待测项；
2. **可复跑探针套件（`experiments/run_bw100_baseline.sh` + 专项探针）**：新卡到位第一时间跑完同口径探针，自动产出跨代 Diff 表，直接回答“旧策略哪些失效、哪些新特性解锁”：

| 跨代对比项 | BW100（`gfx936`）已实测状态 | BW1101（`gfx938`）已实测状态（[完整档案](../baselines/bw1100-gfx938.md)） | 对优化策略的直接影响 |
|---|---|---|---|
| **HBM 带宽 / 显存** | `1367.0 GB/s` / `64 GiB` | **`1798.0 GB/s`（+31.5%）/ `96 GiB`（+50%）** | Decode 窄 GEMM 带宽跃升至 `1490 GB/s`，单卡并发与上下文上限大幅放宽 |
| **原生 FP8 MMAC** | 不支持 | 支持 `v_mmac_f32_16x16x32_fp8_fp8`（实测 **`642.8 TFLOPS`**） | `gfx938` 解锁原生 FP8 路线，但当前 `aiter.gemm_a8w8_opus` 直接调用仅 `49 TFLOPS`，需关注算子库适配 |
| **MMAC `_lit_lts` 写回布局** | 不支持（仅 non-LIT：`group + 4*j`） | 支持 `_lit_lts`（连续列序 `4*group + j`，与 non-LIT 互为转置） | 跨代迁移手写 MMAC 内核时必须重新跑非对称矩阵探针校验写回布局 |
| **Triton 最优分块与 Split-K** | `128×256×64 (s=2)` 最快；两段 Split-K 反慢 | **`128×128×32 (s=1)` 反超至 `143.6 TFLOPS`**；Split-K 提速 `1.47×` | 严禁把旧卡静态超参硬搬到新卡，必须复跑同口径消融 |
| **PagedAttention 分页约束** | 硬性要求 `page_size % 64 == 0` | **实测依然强制 `page_size % 64 == 0`**（`16` 报错） | G9 红线跨代适用，部署模板需统一保留 `--page-size 64` |
| **8 卡互联（RCCL `64 MiB`）** | PCIe 峰值 `47.5 GB/s` | **HSW 全互联峰值 `116.1 GB/s`（`2.45×`）** | Prefill 大消息通信显著缓解，但 Decode 小消息仍需 IPC 单阶段规约 |

### 支柱 3：人机协同的 AI Agent 算子优化范式

在 AI Coding Agent 已具备高效写/改 HIP 与 Triton 代码能力的背景下，优化工作流应重新划分**人类与 Agent 的边界**：
- **人类工程师负责 L0–L1 战略层与验收标准**：确定线上业务 SLA（TTFT / TPOT / 并发）、用 `parse_sglang_trace.py` 锁定真正影响端到端的热点算子与精确形状，设定数值精度阈值与集成边界。
- **AI Agent 负责 L2–L3 受控高频迭代**：读取 [dcu-arch-profile.yaml](/data/dcu-arch-profile.yaml) 与 [G1–G9 硬红线](../05-modeling/auto-analysis.md)，严格遵循四门禁闭环协议，调用 `diagnose_kernel.py --json` 与 `diff_hipprof_pmc.py` 自动定位瓶颈、单变量修改并自动回滚负优化补丁。

这套范式把微架构知识从“少数专家脑子里的隐性经验”转化为“代码仓库里可版本化、可自动执行的 Skill 资产”。

### 支柱 4：实测驱动的软硬件协同反哺机制

优化团队不应只做硬件限制的被动适配者，还应把压测暴露的系统级短板沉淀为**最小复现包（源码 + `.s` + 独立计时 + PMC）**，直接反馈给 DCU 芯片架构、编译器与算子库研发团队。本次 BW100 实机研究已形成首批明确反馈靶点：
1. **驱动与运行时驻留差异**：BW100 标称 `40 wave/CU`，但软件栈实测封顶 `32 wave/CU`，需确认软硬限制来源及下一代规划；
2. **Triton 后端 LDS 布局优化**：E09 / E10 中 Triton 3.6.0 已实现零溢出与 `v_mmac` 生成，但 `SQ_LDS_BANK_CONFLICT` 仍高达 `1.40 conflicts/LDS inst`，导致大矩阵算力（`130 TFLOPS`）仅达 `rocBLAS`（`260 TFLOPS`）的一半；
3. **W8A8 形状覆盖与跨代接口统一**：补齐 `lightop.gemm_w8a8_smooth` 在 `16×12288×4096` 等 Decode MLP 形状的覆盖，并统一 `gfx938` FP8 builtin 的编译器前端识别；
4. **高频短内核融合**：`Qwen3-8B` Decode 单步触发 `288` 次 `rotary_embedding_kernel`（共 `1.35 ms`），推动框架默认路由至融合 `rms_rotary_embedding_fuse_with_kv_store`；
5. **微架构观测工具补齐**：开放 `hipprof` 各 PMC 计数器的精确单位、跨 CU 聚合口径及 Stall 细分指标文档。

---

## 三、全站四份核心清单的分工与使用指南

为避免概念重叠，全站四处方法论与清单页面各司其职，按使用角色直接取用：

| 页面 | 面向角色 | 解决什么问题 |
|---|---|---|
| **本页 · 方法论总纲** | 团队负责人、架构师、性能优化工程师 | 建立 L0→L3 全局决策顺序、四条工程支柱与跨代/研发协同框架 |
| **[1.6 三分钟白板复述](../01-overview/whiteboard-review.md)** | 新人入门与代码评审 | 用 4 个问题（分任务 → 走数据 → 藏等待 → 判瓶颈）快速评审单个算子改动 |
| **[4.5 算子映射与六步法](../cases/llm-operators-playbook.md)** | 算子优化实战工程师 | 按具体大模型算子（GEMM / MoE / Attention / Norm / 通信）查表定位优化切入点 |
| **[面向 Agent 的微架构约束卡](../05-modeling/auto-analysis.md)** | AI Coding Agent / 自动化 Skill | 机读 `dcu-arch-profile.yaml`、G1–G9 硬红线、PMC 决策树与三款零依赖 CLI |
