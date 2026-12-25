# 4.1 vLLM / SGLang 推理热点分析与系统级瓶颈

大模型推理全流程优化必须坚持**先按阶段定位瓶颈、再按微架构改算子**。仅凭离线大矩阵（如 `4096³`）跑分无法直接指导线上推理，因为 Prefill、Decode 以及多卡并行在硬件上的瓶颈完全不同。

---

## 1. Prefill vs Decode：同一套模型的两种硬件画像

| 对比维度 | Prefill 阶段（首字延迟 TTFT） | Decode 阶段（单 token 延迟 TPOT / 吞吐） |
|---|---|---|
| **有效批大小 `M`** | 大（数百至数万 token） | 小（batch=1 ~ 数十，每请求每步仅 1 token） |
| **Roofline 区间** | 线性层与 Attention 主体位于 **Compute-bound**（远在 BW100 `244 FLOPs/B` 拐点右侧） | 线性层、MoE、KV 读取与 Norm 几乎全部位于 **Memory-bound** 与 **Launch-bound** |
| **主导算子** | 大 `M` FP16/BF16/W8A8 GEMM、Prefill FlashAttention | 窄矩阵 GEMM / GEMV、PagedAttention KV 读取、Fused RMSNorm / RoPE / Residual Add |
| **高频系统瓶颈** | MMAC 利用率、LDS 双缓冲、L2 `GROUP_M`、大块同步 | HBM 带宽利用率、**~3 µs/次 Kernel 启动开销（HIP Graph）**、64 CU 波量化、多卡通信延迟 |

---

## 2. Decode 阶段极易被忽视的系统瓶颈：Host 派发与多卡通信

在单算子微基准之外，端到端推理全流程必须纳入两类系统级耗时：

### 2.1 小 Kernel 启动开销与 HIP Graph
[1.1 实测](../01-overview/software-stack.md#add-blocks) 表明，BW100 上一次 48 KiB 短算子（1 行残差加法）的耗时约 **`2.93 ~ 2.99 µs`**，其中绝大部分为 CPU 打包 AQL 包与硬件唤醒的固定启动开销。

举例计算数量级：在一个 60 层的 Dense 或 MoE 模型中，如果 Decode 每层拆出 10–15 个独立短算子（残差加、RMSNorm、RoPE、KV 写入、路由 TopK、激活、量化缩放等），单步解码就会产生 600–900 次短 Kernel 启动；即便算子本身零计算耗时，仅 Launch 开销就会累积 **1.8 ~ 2.7 ms/token**。工程应对包含两层：
1. **算子融合**（如 [E08 融合 RMSNorm](../labs/lab06-triton-lightop-rmsnorm.md) 将多 Kernel 合并为单 Kernel，实测提速 `19.21×`），同时消减启动次数与 HBM 往返；
2. **启用 HIP Graph（CUDA Graph 兼容路径）**：在 vLLM / SGLang 中对常见 Decode batch size 预先捕获静态计算图，将数百次 Host API 提交压缩为一次整图提交，显著压缩 CPU 派发气泡。

### 2.2 多卡通信（TP / EP）与计算重叠
在大参数量模型（Tensor Parallelism, TP）与 MoE 模型（Expert Parallelism, EP）推理中，每层都伴随卡间集合通信：
- **TP AllReduce**：每层 Attention 与 MLP 输出后均需跨卡同步，在 Decode 小消息量下主要受限于卡间互联延迟而非带宽；
- **MoE EP All-to-All**：路由后的 token 分发与结果回收，极易在通信等待期间令 64 CU 整体空转。

优化方向应先通过 `hipprof --hip-trace` 检查通信流与计算流是否存在明显的串行空白（气泡），再优先考虑 **通信-计算重叠（Overlap，如微批次双流拆分）**、**AllReduce + RMSNorm 融合**，以及控制单个通信算子的内核启动延迟。

---

## 3. 框架级到微架构级的三步热点采集流程

1. **框架层抓取（`torch.profiler`）**：在固定输入长度、输出长度与并发数下，分别采集 Prefill 与 Decode 窗口的 Top-10 耗时算子，按类别聚合占比（GEMM / MoE / Attention / Norm+Elementwise / RCCL 通信 / CPU 间隙），记录底层实际派发的 Kernel 名称（`rocBLAS` / `lightop` / `Triton` / 框架原生 HIP）与精确 `(M, N, K)`。
2. **Kernel 与 PMC 层归因（`hipprof`）**：将热点算子抽离为独立单算子复现脚本，遵循 [Agent 自动优化闭环](../05-modeling/auto-analysis.md) 分别采集无 profiler 独立计时、设备端 `.s` 汇编与 `hipprof --pmc --pmc-type 3` 计数器。
3. **端到端回测**：单算子达标后，合入 vLLM / SGLang 非侵入式插件层，在相同请求负载下复测 **TTFT、TPOT、整机吞吐量与 SLA 最大并发**。

> **状态说明**：本节已固化推理热点分层方法论；基于 `vLLM 0.11.0` / `SGLang` 在 BW100 上针对 Dense（如 Qwen/Llama）与 MoE 模型的真实 Top-10 热点实测数据与占比图，将在完成框架压测后补充归档。
