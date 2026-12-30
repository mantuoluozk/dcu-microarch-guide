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

![SGLang Qwen3-8B HIP Graph 提速与 Dense/MoE GPU 忙碌率对比](/data/bw100-20261225/figures/sglang-hipgraph-hotspot.png)

| Batch Size | Prefill 耗时 / 吞吐（两者一致） | Decode TPOT（Graph OFF） | Decode TPOT（**Graph ON**） | Decode 吞吐（OFF → **ON**） | **HIP Graph 加速比** |
|---:|---|---:|---:|---|---:|
| **1** | `102.8 ms` / `4,981 tok/s` | `31.98 ms` | **`22.06 ms`** | `31.3 →` **`45.3 tok/s`** | **`1.45×`** |
| **8** | `320.4 ms` / `12,782 tok/s` | `33.74 ms` | **`19.33 ms`** | `237.1 →` **`413.8 tok/s`** | **`1.75×`** |
| **16** | `747.0 ms` / `10,967 tok/s` | `38.80 ms` | **`19.89 ms`** | `412.3 →` **`804.4 tok/s`** | **`1.95×`** |

### 这组实测数据直接验证了三个核心微架构结论

1. **HIP Graph 几乎消灭了全部 CPU 派发气泡（最高提速 `1.95×`）**：
   在 `Batch=16` 关闭 HIP Graph 时，`torch.profiler` 显示单步 Decode 的 **GPU 实际计算时间仅 `20.13 ms`**，但包含 Host Python 与 Kernel 启动的墙钟跨度高达 **`58.81 ms`**（GPU 忙碌占比仅 **`34.2%`**，单步发射了 **`928` 个 Kernel**！）。开启 HIP Graph 后，单步 TPOT 从 `38.80 ms` 直接压到 **`19.89 ms`**，几乎贴平 `20.13 ms` 的纯 GPU 下限。
2. **Decode `Batch = 1 ~ 16` 是纯粹的权重 HBM 带宽受限**：
   开启 HIP Graph 后，Batch 从 1 扩大 16 倍到 16，单步 TPOT 始终稳定在 **`19.3 ~ 22.1 ms`**，Decode 总吞吐近乎线性放大 **17.8 倍**（`45.3 → 804.4 tok/s`）。按 `Qwen3-8B` 权重 `15.32 GB` 折算，全模型端到端有效权重读取带宽达 **`15.32 GB / 0.01933 s ≈ 792 GB/s`**（包含所有 Attention、Norm 与 RoPE）。其中 `Batch=1`（`22.06 ms`）略慢于 `Batch=8`（`19.33 ms`），通常源于极小 Batch 下 GEMV/窄矩阵 Tensile 内核选型与动态频率爬升差异。
3. **Prefill 不受启动开销困扰**：
   `Batch=16, input=512`（共 8192 token）的 Prefill 阶段，GPU 忙碌占比高达 **`98.7%`**（`Sum GPU 738.79 ms / Wall 748.80 ms`），因此开启/关闭 Decode HIP Graph 对 Prefill 耗时无影响。（`Batch=16` Prefill 吞吐 `10,967 tok/s` 略低于 `Batch=8` 的 `12,782 tok/s`，主要受大 `M` 下不同 Tensile 分块切换、L2 压力与持续功耗动态降频影响。）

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

## 4. Dense vs MoE 实测对比：`Qwen3.6-35B-A3B`（TP=2，混合线性注意力）

为对比 Dense 与 MoE 在真实多卡推理下的热点迁移，我们在单机 8 卡 BW100 PCIe 节点（`HCU[0,1]` 空闲，`TP=2`，`DTK 26.04.1`，`SGLang 0.5.18`）上采集了 **`Qwen3.6-35B-A3B`**（BF16，`30` 层线性注意力 `GatedDeltaRule` + `10` 层全注意力，`Batch=16, input=512, output=16`，Graph OFF）的 Chrome Trace。

> **实机兼容性记录**：在当前 `SGLang 0.5.18` 镜像中，对该混合线性注意力模型同时使用默认 `fa3` 后端与 `--page-size 64` 会在 `HybridLinearKVPool._build_kv_buffer_descs` 触发形状断言错误（`KV buffer shape (14927, 1, 64, 256) does not lead with 955328 rows`）。切换 `--attention-backend triton` 后正常跑通并产出完整 Trace（Prefill `0.6061 s` / `13,515.7 tok/s`，Graph OFF Decode 中位数 `0.1238 s` / `129.2 tok/s`）。

使用更新后的 [parse_sglang_trace.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/parse_sglang_trace.py) 聚合两份 Trace：

| 对比维度 | Dense `Qwen3-8B`（`TP=1`）<br>Prefill / Decode (`B=16`) | **MoE `Qwen3.6-35B-A3B`（`TP=2`）**<br>**Prefill / Decode (`B=16`)** | 关键差异与优化含义 |
|---|---|---|---|
| **GPU 总调用次数** | `1,171` / `928` | **`2,083` / `1,474`** | MoE 引入路由、对齐、规约与跨卡通信，Decode 启动次数再增 **58.8%** |
| **Sum GPU / Wall 跨度** | `738.8 / 748.8 ms` · `20.1 / 58.8 ms` | `585.6 / 601.5 ms` · **`26.6 / 218.1 ms`** | Graph OFF 时 MoE Decode Host 派发气泡远重于 Dense |
| **GPU 忙碌率** | `98.7%` / `34.2%` | **`97.4%` / `12.2%`** | MoE Decode 的 **87.8%** 墙钟时间耗费在 Host 调度与启动气泡上 |
| **MoE 占比** | `0%` / `0%` | **`54.32%` (`318.1 ms`) / `58.35%` (`15.5 ms`)** | 成为两阶段第一耗时大户 |
| **Comm（IPC AllReduce）占比** | `0%` / `0%` | **`12.03%` (`70.4 ms`) / `3.88%` (`1.03 ms`)** | Prefill 跨卡通信已升至第二大户 |
| **GEMM / Attention / Norm 占比** | Prefill `79.2% / 2.8% / 17.1%` | Prefill `10.1% / 9.5% / 8.6%` · Decode `12.9% / 5.0% / 10.9%` | 线性注意力层替代了大部分传统密集 Attention |

### 从 MoE Decode 抓包中发现的两个关键微架构热点

1. **路由对齐（Align / Permute）吃掉 Decode 纯 GPU 时间的 `22.9%`**：
   在单步 `26.57 ms` 的纯 GPU 时间里，`fused_moe_kernel` 占 **`8.51 ms`（`32.0%`，80 次）**，而 `_hcu_moe_align_stage3`（`3.12 ms`，`11.7%`，40 次）与 `_hcu_moe_align_stage2`（`2.98 ms`，`11.2%`，40 次）合计耗时 **`6.09 ms`（`22.9%`）**——接近专家 GEMM 本身的四分之三。优化 MoE Decode 时，不能只盯着 Grouped GEMM，必须同步压缩 token 重排与块对齐开销（如融合路由对齐内核）。
2. **`aiter` 单阶段 IPC AllReduce 在小消息上完胜 RCCL，但大消息反被 RCCL 反超**：
   SGLang 在 `TP=2` 自动启用的 `aiter::cross_device_reduce_1stage<BF16, 2>`（81 次调用）实测：
   - **Decode（`B=16`）**：总计 `0.928 ms`，单次平均仅 **`11.4 µs`**（对比下一节同链路 PCIe RCCL `67.6 µs`，**低 `5.9×` 延迟**）；
   - **Prefill（`B=16, S=512`，单次约 `32 MiB`）**：总计 `70.33 ms`，单次平均 **`868.3 µs`**（对比下一节 RCCL `32 MiB` 的 **`772.3 µs`**，反而慢 `12.4%`）。
   这表明多卡集合通信必须按消息大小做路径切换：Decode 小消息走低延迟 IPC 单阶段规约，Prefill 大消息切回高带宽 Ring/Tree RCCL。

---

## 5. BW100 多卡通信实测：RCCL AllReduce（TP=2 / 4 / 8）与拓扑约束

![BW100 PCIe 8 卡 RCCL AllReduce 延迟与总线带宽曲线](/data/bw100-20261225/figures/rccl-allreduce-pcie.png)

在单机 8 卡 BW100 PCIe 节点（8 卡空闲，`hy-smi --showtopo` 确认全部 8 卡经 **PCIE** 互联，NUMA Node 0，任意两卡 `Weight = 40, Hops = 2`）上，使用 [15_rccl_allreduce_bench.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/15_rccl_allreduce_bench.py) 实测 BF16 `AllReduce` 延迟与总线带宽（`bus_bw = 2 * (N-1)/N * bytes / t`，全部通过 `max_err = 0.0` 校验，5 轮 × 30 次取跨卡最大中位数）：

| 消息大小（对应 `hidden_size=4096` BF16） | **`TP=2`** 延迟 / 总线带宽 | **`TP=4`** 延迟 / 总线带宽 | **`TP=8`** 延迟 / 总线带宽 | 主导瓶颈区间 |
|---|---:|---:|---:|---|
| **`8 KiB`**（`1×4096`） | `67.64 µs` / `0.12 GB/s` | `79.70 µs` / `0.15 GB/s` | `87.19 µs` / `0.16 GB/s` | **纯延迟受限** |
| **`32 KiB`**（`4×4096`） | `67.59 µs` / `0.48 GB/s` | `78.31 µs` / `0.63 GB/s` | `85.69 µs` / `0.67 GB/s` | **纯延迟受限** |
| **`64 KiB`**（`8×4096`） | `67.33 µs` / `0.97 GB/s` | `76.27 µs` / `1.29 GB/s` | `86.22 µs` / `1.33 GB/s` | **纯延迟受限** |
| **`128 KiB`**（`16×4096`） | `67.61 µs` / `1.94 GB/s` | `81.03 µs` / `2.43 GB/s` | `84.52 µs` / `2.71 GB/s` | **纯延迟受限** |
| **`512 KiB`**（`64×4096`） | `69.61 µs` / `7.53 GB/s` | `100.71 µs` / `7.81 GB/s` | `136.91 µs` / `6.70 GB/s` | 过渡区间 |
| **`2 MiB`**（`256×4096`） | `102.04 µs` / `20.55 GB/s` | `147.42 µs` / `21.34 GB/s` | `207.07 µs` / `17.72 GB/s` | 带宽爬升 |
| **`8 MiB`**（`1024×4096`） | `232.66 µs` / `36.06 GB/s` | `336.86 µs` / `37.35 GB/s` | `405.17 µs` / `36.23 GB/s` | 接近饱和 |
| **`32 MiB`**（`4096×4096`） | `772.32 µs` / `43.45 GB/s` | `1103.61 µs` / `45.61 GB/s` | `1280.24 µs` / `45.87 GB/s` | **PCIe 带宽受限** |
| **`64 MiB`**（`8192×4096`） | **`1474.22 µs` / `45.52 GB/s`** | **`2139.35 µs` / `47.05 GB/s`** | **`2472.94 µs` / `47.49 GB/s`** | **PCIe 带宽饱和** |

### 量化算账：为什么不能在 PCIe 节点上盲目把小模型开到 `TP=8`？

以 36 层的 `Qwen3-8B`（`hidden_size=4096` BF16，每层 Attention 与 MLP 末尾各做 1 次 AllReduce，共 **`72` 次 AllReduce/token**）为例：
- 单卡 Decode（HIP Graph ON）实测 TPOT 约 **`19.9 ms`**（权重读取占主体）；
- 如果切到 **`TP=2`** 并仅走默认 RCCL：`72 × 67.6 µs = 4.87 ms/token` 纯通信延迟（几乎相当于理想半卡权重读取 `~10 ms` 的一半）；改用上述 `aiter` 单阶段 IPC（`11.4 µs/次`）则可将该通信延迟压至约 **`0.82 ms/token`**；
- 如果盲目切到 **`TP=8`** 并走 RCCL：`72 × 84.5 µs = 6.08 ms/token`，**纯通信等待时间已经超过 8 卡分片后的理想权重读取时间（`~2.5 ms`）**，端到端吞吐与延迟均会恶化。

针对 MoE 的 **EP All-to-All**，通信流同样受 PCIe 带宽与同步延迟约束；排查时应结合 `hipprof --hip-trace` 识别计算与通信之间的串行空白，优先采用微批次双流拆分（Overlap）或与 RMSNorm 融合（如 `aiter.fused_allreduce_rmsnorm`）。

> **跨代 HSW 全互联对照**：在配备 8 卡 **HSW 高速全互联（`Hops = 1`）** 的 BW1101（`gfx938`）节点上复跑同脚本，**`64 MiB` RCCL AllReduce 有效总线带宽从 PCIe 的 `47.5 GB/s` 跃升至 `116.1 GB/s`（`2.45×`）**；但 `8–128 KiB` 小消息仍受 RCCL 同步下限约束（`53–84 µs`），小 Batch Decode 依然建议优先走 `aiter` 单阶段 IPC 规约。完整对照图与数据见 [BW1101 / gfx938 跨代基线档案](../baselines/bw1100-gfx938.md)。

---

## 6. 复现命令

```bash
# 1. Qwen3-8B 单卡 HIP Graph ON vs OFF（BW100 必须加 --page-size 64）
python3 -m sglang.benchmark.one_batch \
  --model-path /models/Qwen3-8B --page-size 64 \
  --batch-size 1 8 16 --input-len 512 --output-len 64 --mem-fraction-static 0.85

# 2. Qwen3-8B 抓包并用仓库脚本自动分类聚合
export SGLANG_TORCH_PROFILER_DIR=./prof
python3 -m sglang.benchmark.one_batch \
  --model-path /models/Qwen3-8B --page-size 64 --disable-cuda-graph \
  --batch-size 16 --input-len 512 --output-len 16 --profile --profile-filename-prefix qwen3_b16
python3 experiments/parse_sglang_trace.py ./prof/qwen3_b16*_prefill.trace.json.gz ./prof/qwen3_b16*_decode.trace.json.gz

# 3. 多卡 RCCL AllReduce 基准（TP=2/4/8）
HIP_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 experiments/advanced/15_rccl_allreduce_bench.py --out-json exp15_rccl_tp2.json
HIP_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 experiments/advanced/15_rccl_allreduce_bench.py --out-json exp15_rccl_tp4.json
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --nproc_per_node=8 experiments/advanced/15_rccl_allreduce_bench.py --out-json exp15_rccl_tp8.json
```

> **vLLM 对应抓包提示**：若使用 vLLM 而非 SGLang，在 BW100（`gfx936`）上同样需显式指定 `--block-size 64`（对应 SGLang 的 `--page-size 64`），并通过环境变量 `VLLM_TORCH_PROFILER_DIR=./prof` 导出 Chrome Trace，随后直接复用 `experiments/parse_sglang_trace.py` 聚合热点与 GPU 忙碌率。
