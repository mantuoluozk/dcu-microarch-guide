# 4.1 vLLM / SGLang 推理热点分析与系统级瓶颈

大模型推理全流程优化必须**先按阶段定位瓶颈、再按微架构改算子**。离线大矩阵（如 `4096³`）跑分无法直接预测线上推理表现，因为 Prefill、Decode 以及多卡并行在硬件上的主导瓶颈完全不同。

本节先总结 Prefill 与 Decode 的硬件画像，再给出 **`Qwen3-8B`（BF16）在 SGLang 0.5.18 + BW100 单卡上的真实端到端压测与 `torch.profiler` 热点拆解**。

---

## 1. Prefill vs Decode：同一套模型的两种硬件画像

| 对比维度 | Prefill 阶段（首字延迟 TTFT） | Decode 阶段（单 token 延迟 TPOT / 吞吐） |
|---|---|---|
| **有效批大小 `M`** | 大（数百至数万 token） | 小（batch=1 ~ 数十，每请求每步仅 1 token） |
| **Roofline 区间** | 线性层与 Attention 主体位于 **Compute-bound**（远在 BW100 `244 FLOPs/B` 拐点右侧） | 线性层、MoE、KV 读取与 Norm 几乎全部位于 **Memory-bound** 与 **Launch-bound** |
| **主导算子** | 大 `M` BF16/W8A8 GEMM、Prefill FlashAttention | 窄矩阵 GEMM / GEMV、PagedAttention KV 读取、Fused RMSNorm / RoPE / SiLU-Mul |
| **高频系统瓶颈** | MMAC 利用率、LDS 双缓冲、L2 `GROUP_M` | HBM 带宽利用率、**Host 派发与 ~3 µs 启动气泡（HIP Graph）**、64 CU 波量化、多卡通信延迟 |

---

## 2. BW100 实测：SGLang 0.5.18 运行 `Qwen3-8B`（HIP Graph ON vs OFF）

- **实测环境（2026-12-25）**：单卡 BW100（`gfx936:sramecc+:xnack-`，空闲独占 `HCU[3]`），`DTK 26.04.1`、`PyTorch 2.11.0 (hip 6.3.26113)`、`SGLang 0.5.18`、`flash_attn 2.8.4`、`lightop 0.6.0`。
- **模型规格**：`Qwen3-8B`（`Qwen3ForCausalLM`，BF16 权重 `15.32 GB`，36 层，`hidden_size=4096`，`intermediate_size=12288`，GQA `32:8`，`head_dim=128`）。
- **BW100（`gfx936`）实测部署硬约束**：在 `gfx936` 上运行 SGLang 必须显式指定 **`--page-size 64`**（或 64 的整数倍），使用默认 `--page-size 1` 会在 `flash_attn_cuda.varlen_fwd` 直接报错 `RuntimeError: Paged KV cache block size must be divisible by 64 at gfx936 platform`（根源于 Wave64 硬件分页对齐）。

使用 `python3 -m sglang.benchmark.one_batch` 在固定 `input_len = 512, output_len = 64` 下对比 **HIP Graph 开启（默认）** 与 **关闭（`--disable-cuda-graph`）**：

| Batch Size | Prefill 耗时 / 吞吐（两者一致） | Decode TPOT（Graph OFF） | Decode TPOT（**Graph ON**） | Decode 吞吐（OFF → **ON**） | **HIP Graph 加速比** |
|---:|---|---:|---:|---|---:|
| **1** | `102.8 ms` / `4,981 tok/s` | `31.98 ms` | **`22.06 ms`** | `31.3 →` **`45.3 tok/s`** | **`1.45×`** |
| **8** | `320.4 ms` / `12,782 tok/s` | `33.74 ms` | **`19.33 ms`** | `237.1 →` **`413.8 tok/s`** | **`1.75×`** |
| **16** | `747.0 ms` / `10,967 tok/s` | `38.80 ms` | **`19.89 ms`** | `412.3 →` **`804.4 tok/s`** | **`1.95×`** |

### 这组实测数据直接验证了三个核心微架构结论

1. **HIP Graph 几乎消灭了全部 CPU 派发气泡（最高提速 `1.95×`）**：
   在 `Batch=16` 关闭 HIP Graph 时，`torch.profiler` 显示单步 Decode 的 **GPU 实际计算时间仅 `20.13 ms`**，但包含 Host Python 与 Kernel 启动的墙钟跨度高达 **`58.81 ms`**（GPU 忙碌占比仅 **`34.2%`**，单步发射了 **`928` 个 Kernel**！）。开启 HIP Graph 后，单步 TPOT 从 `38.80 ms` 直接压到 **`19.89 ms`**，几乎贴平 `20.13 ms` 的纯 GPU 下限。
2. **Decode `Batch = 1 ~ 16` 是纯粹的权重 HBM 带宽受限**：
   开启 HIP Graph 后，Batch 从 1 扩大 16 倍到 16，单步 TPOT 始终稳定在 **`19.3 ~ 22.1 ms`**，Decode 总吞吐近乎线性放大 **17.8 倍**（`45.3 → 804.4 tok/s`）。按 `Qwen3-8B` 权重 `15.32 GB` 折算，全模型端到端有效权重读取带宽达 **`15.32 GB / 0.01933 s ≈ 792 GB/s`**（包含所有 Attention、Norm 与 RoPE）。
3. **Prefill 不受启动开销困扰**：
   `Batch=16, input=512`（共 8192 token）的 Prefill 阶段，GPU 忙碌占比高达 **`98.7%`**（`Sum GPU 738.79 ms / Wall 748.80 ms`），因此开启/关闭 Decode HIP Graph 对 Prefill 耗时无影响。

---

## 3. `Qwen3-8B` 真实 `torch.profiler` 热点拆解（Prefill vs Decode）

使用仓库自研的 [parse_sglang_trace.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/parse_sglang_trace.py) 对 SGLang 导出的 `Batch=16, input=512, output=16` Chrome Trace（Graph OFF 态获取逐内核归因）做按类聚合：

### 3.1 按算子大类耗时占比对比

| 算子大类 | Prefill（`B=16, S=512`，Sum GPU `738.79 ms`，Busy **`98.7%`**） | Decode 单步（`B=16`，Sum GPU `20.13 ms`，Busy **`34.2%`**） | 阶段差异与优化含义 |
|---|---|---|---|
| **GEMM** | **`585.11 ms`（`79.20%`）**，145 次，均值 `4035 µs` | **`14.20 ms`（`70.56%`）**，145 次，均值 `98.0 µs` | 两阶段均为第一大户；Prefill 吃 MMAC 算力，Decode 吃权重带宽（[4.2 W8A8](02-gemm-and-moe.md) 可立降耗时） |
| **Norm / RoPE / Act** | `126.51 ms`（`17.12%`），855 次，均值 `148.0 µs` | **`3.96 ms`（`19.68%`）**，**`703` 次，均值 `5.64 µs`** | Decode 高达 703 次极短内核，既是 HIP Graph 的最大收益来源，也是进一步算子融合的首要靶点 |
| **Attention** | `20.95 ms`（`2.84%`），36 次，均值 `582.0 µs` | `1.86 ms`（`9.26%`），72 次，均值 `25.9 µs` | 短上下文（512）占比尚小；随着 `S_kv` 增至 4K–16K，Decode Attention 占比会急剧上升（见 [4.3](03-attention-kvcache.md)） |
| **Other / KV Memory** | `6.21 ms`（`0.84%`），135 次 | `0.10 ms`（`0.50%`），8 次 | 占比较低 |

### 3.2 真实派发的 Top-K 底层 Kernel（印证微架构选型）

| 阶段 | Top 热点 Kernel 名称（真实抓包） | 耗时 / 占比 / 调用次数 | 微架构观察 |
|---|---|---|---|
| **Prefill (`B=16`)** | `Cijk_Alik_Bljk_BBH_MT256x256x32_SE_AMAS3_BW...` | `378.47 ms` (`51.2%`, 36×) | 大 `M=8192` 自动命中 **`256×256×32`** 大分块高算力 MMAC 内核 |
| **Prefill (`B=16`)** | `Cijk_Alik_Bljk_BBH_MT256x256x16_SE_AMAS3_BW...` | `205.19 ms` (`27.8%`, 108×) | 其余 QKV / O / Down 投影命中 **`256×256×16`** 大分块 |
| **Prefill (`B=16`)** | `vectorized_elementwise_kernel<FillFunctor>` | `36.67 ms` (`5.0%`, 72×) | 固定填充开销（`B=1` 时高达 `37.3%`），大 Batch 下被有效摊薄 |
| **Prefill (`B=16`)** | `silu_and_mul_kernel_opt2` / `flash_fwd_kernel_16x64_prefetch` | `25.26 ms` (`3.4%`) / `20.95 ms` (`2.8%`) | MLP 门控融合与 FlashAttention Prefill 内核 |
| **Decode (`B=16`)** | `Cijk_Alik_Bljk_BBH_MT32x16x256_SE_AMAS3_BW...` | `6.54 ms` (`32.5%`, 36×) | 小 `M=16` 自动切换为窄 `BM/BN` + 大 `BK=256` 带宽型分块（与 E10 结论完全吻合） |
| **Decode (`B=16`)** | `Cijk_Alik_Bljk_BBH_MT64x16x128` / `MT16x16x256` | `4.21 ms` (`20.9%`) / `2.02 ms` (`10.0%`) | 同样为高 `BK`（128/256）、窄 `BM/BN`（16–64）分块 |
| **Decode (`B=16`)** | `paged_attention_kernel` + `paged_attention_combine` | `1.65 ms` (`8.2%`, 36×) + `0.21 ms` (36×) | 实证 SGLang 在 BW100 上采用两阶段 Split-KV PagedAttention |
| **Decode (`B=16`)** | `rotary_embedding_kernel` | `1.35 ms` (`6.7%`, **288×**, avg `4.7 µs`) | 单步调用高达 288 次（每层 8 次），适合用 `rms_rotary_embedding_fuse_with_kv_store` 融合消减 |
| **Decode (`B=16`)** | `fused_add_rms_kernel_fp32_tiled` / `silu_and_mul_kernel_opt2` | `0.35 ms` (`1.7%`, 72×) / `0.31 ms` (`1.5%`, 36×) | 均已采用融合内核，单次仅 `4.8 ~ 8.6 µs` |

---

## 4. 多卡通信（TP / EP）与计算重叠

当模型扩展到多卡 Tensor Parallelism（TP）或 MoE Expert Parallelism（EP）时，每层还会引入卡间集合通信：
- **TP AllReduce**：每层 Attention 与 MLP 末尾各一次，Decode 阶段小消息量主要受限于卡间延迟，可优先启用 **`aiter.fused_allreduce_rmsnorm`** 消除额外 Kernel 启动与 HBM 往返；
- **MoE EP All-to-All**：路由后的 token 跨卡分发与回传极易在通信等待期间令 64 CU 整体空转，应通过 `hipprof --hip-trace` 观察通信流与计算流气泡，采用微批次双流拆分实现通信-计算重叠（Overlap）。

---

## 5. 复现命令

```bash
# 1. HIP Graph ON vs OFF 对比（BW100 必须加 --page-size 64）
python3 -m sglang.benchmark.one_batch \
  --model-path /models/Qwen3-8B --page-size 64 \
  --batch-size 1 8 16 --input-len 512 --output-len 64 --mem-fraction-static 0.85

python3 -m sglang.benchmark.one_batch \
  --model-path /models/Qwen3-8B --page-size 64 --disable-cuda-graph \
  --batch-size 1 8 16 --input-len 512 --output-len 64 --mem-fraction-static 0.85

# 2. 抓包并用仓库脚本自动分类聚合
export SGLANG_TORCH_PROFILER_DIR=./prof
python3 -m sglang.benchmark.one_batch \
  --model-path /models/Qwen3-8B --page-size 64 --disable-cuda-graph \
  --batch-size 16 --input-len 512 --output-len 16 --profile --profile-filename-prefix qwen3_b16
python3 experiments/parse_sglang_trace.py ./prof/qwen3_b16*_prefill.trace.json.gz ./prof/qwen3_b16*_decode.trace.json.gz
```
