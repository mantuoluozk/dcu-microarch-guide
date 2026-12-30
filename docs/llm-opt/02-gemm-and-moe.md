# 4.2 GEMM、量化与 MoE 算子微架构优化

[4.1 的真实 `Qwen3-8B` 抓包](01-framework-profiling.md) 证实：无论 Prefill（`79.2%`）还是 Decode（`70.6%`），矩阵乘法都是绝对第一耗时大户。本节结合 BW100（`gfx936`）实机压测数据，拆解 **Prefill vs Decode 分块策略**、**W8A8 INT8 量化收益** 与 **MoE Grouped GEMM** 三大核心战场。

---

## 1. Prefill 大 `M` GEMM vs Decode 小 `M` GEMM

根据 [1.4 Roofline 对照](../04-scheduling/occupancy-and-roofline.md#_6-5-roofline-模型与-bw100-对照) 与 [E10 推理 Shape 实测](../labs/lab10-triton-gemm-tuning.md)，同一线性层在两个阶段必须采用完全不同的微架构策略：

| 优化维度 | Prefill（大 `M`，Compute-bound） | Decode（小 `M`，Memory-bound） |
|---|---|---|
| **Tile 切分** | 大分块（`rocBLAS` 命中 `256×256×32`，Triton 调优至 `128×256×64`），最大化 HBM/LDS 复用与 MMAC ILP | 窄 `BM/BN` + 大 `BK`（`rocBLAS` 命中 `32×16×256` / `64×16×128`；Triton 从 `128×128×32` 改 `16×64×64` 立提 **`2.09×`**） |
| **防 64 CU 空转与波量化** | 输出块远大于 64，尾波可忽略 | `128×128` 在 `16×4096×4096` 上仅 32 块（半卡空转）；若用 Split-K 切大并行度，必须避免两段式独立规约 Kernel 的额外启动开销（见 [E10 实测](../labs/lab10-triton-gemm-tuning.md)） |
| **L2 与 LDS 策略** | `GROUP_M=8` 保 L2（E09 命中率 `75.0% → 86.6%`）；双缓冲严控 `≤ 32 KiB` 防 `1.75×` 悬崖，XOR Swizzle 消 Bank Conflict | 权重只读一次，重点跑满合并 128-bit 带宽（`rocBLAS` 达 `1068 ~ 1228 GB/s`），冷权重可考虑非临时加载（`glc slc`） |
| **寄存器约束** | 严守 `scr == 0`，宁可用较高 VGPR 换更强寄存器分块，禁用盲目 `__launch_bounds__` | 同样严守 `scr == 0`，减少循环内逐线程整数运算 |

---

## 2. BW100 实测：W8A8 INT8 量化 GEMM vs BF16

![BW100 W8A8 加速比与 MoE Grouped GEMM 耗时对比](/data/bw100-20261225/figures/w8a8-and-moe-grouped.png)

BW100（`gfx936`）原生支持 **INT8 `16×16×32` MMAC**（持续发射峰值 **`662.75 TOPS`**，为 FP16/BF16 `331 TFLOPS` 的 `2×`），同时 INT8 权重将 Decode 阶段的 HBM 读取量减半。

在 BW100 空闲单卡（`DTK 26.04.1`、`lightop 0.6.0`、`PyTorch 2.11.0`，`2026-12-25`）上，对比 **`PyTorch BF16 (rocBLAS)`** 与 **`lightop.gemm_w8a8_smooth`（SmoothQuant per-token / per-channel INT8，全部通过 FP32 参考对拍 `max_err ≤ 0.002`）**：

| 推理场景与形状（`M×N×K`） | BF16 (`rocBLAS`) 耗时 | BF16 算力 / 带宽 | **W8A8 (`lightop`) 耗时** | **W8A8 算力 / 带宽** | **相对 BF16 加速比** |
|---|---:|---|---:|---|---:|
| **Prefill `4096×4096×4096`** | `0.5225 ms` | `263.1 TFLOPS` | **`0.2956 ms`** | **`464.92 TOPS`** | **`1.77×`** |
| **Prefill `2048×4096×4096`** | `0.2632 ms` | `261.1 TFLOPS` | **`0.1489 ms`** | **`461.53 TOPS`** | **`1.77×`** |
| **Prefill `2048×12288×4096`** | `0.7794 ms` | `264.5 TFLOPS` | **`0.4851 ms`** | **`425.01 TOPS`** | **`1.61×`** |
| **Decode `1×4096×4096`** | `0.0341 ms` | `985.2 GB/s` | **`0.0200 ms`** | `839.3 GB/s` (16 MiB) | **`1.70×`** |
| **Decode `8×4096×4096`** | `0.0320 ms` | `1052.5 GB/s` | **`0.0225 ms`** | `749.4 GB/s` | **`1.42×`** |
| **Decode `16×4096×4096`** | `0.0315 ms` | `1073.0 GB/s` | **`0.0249 ms`** | `681.9 GB/s` | **`1.27×`** |
| **Decode `64×4096×4096`** | `0.0401 ms` | `53.5 TFLOPS` | **`0.0237 ms`** | **`90.48 TOPS`** | **`1.69×`** |

### 实机踩坑与工程边界（含跨代与反量化差异）

1. **Prefill 端到端算力突破 `464.9 TOPS`**：`lightop.gemm_w8a8_smooth` 底层加载专为 `gfx936` 调优的汇编内核 `Cijk_Alik_Bljk_I8II_BH_MT256x256x128_..._Squant`（小形状自动切换 `MT64x64x128`），达到 BW100 INT8 理论指令峰值（`662.75 TOPS`）的 **70.1%**，在 Prefill 与 Decode `B=1/64` 上均取得 **`1.61× ~ 1.77×`** 真实提速。
2. **算子库架构与形状覆盖边界（实测验证）**：
   - `aiter.gemm_a8w8_opus` 在 BW100 上显式报错仅支持 `gfx938 / gfx946`（跨代算子，不可在 `gfx936` 调用）；
   - `lightop.gemm_w8a8_smooth` 要求权重 `b` 为列主序非连续张量（`(K, N)`），且本次镜像在 `16×12288×4096` 形状未匹配到平滑量化实现——上线量化模型前必须逐形状实测覆盖率。
3. **W4A16 仅权重量化的 VALU 反量化约束**：
   - 结合 [1.2 实测红线](../02-compute/cu-and-simt.md#cu-内各路径做什么)，BW100 上 VALU 浮点与整数指令 **99.1% 串行执行**。W4A16 虽把权重 HBM 搬运量再减半，但必须在离线阶段做与 MMAC 布局匹配的 **权重预重排（Pre-shuffle，如 Marlin 重排）**，避免在线位解包把 VALU 堵死。
   - **原生 FP8 跨代边界**：BW100（`gfx936`）不支持原生 FP8 MMAC；跨代至 BW1100（`gfx938`）后方支持 `v_mmac_f32_16x16x32_fp8_fp8`。

---

## 3. BW100 实测：MoE Grouped GEMM vs 逐专家循环

在 MoE 层中，若对激活的每个专家依次调用普通 `torch.matmul`，会触发多达数十次小 Kernel 启动（每次均伴随启动开销与小 Grid 空转）。在 BW100 空闲单卡（`2026-12-25`）上模拟 MoE 专家投影（`E = 64` 专家，`top_k = 8`，`K = 2048`，`N = 1536`，BF16，已完成按专家分组重排），对比 **逐专家循环（Naive Loop）** 与 **`lightop` 单次启动 Grouped GEMM**：

| 输入 Token 数（路由总行数 / 激活专家数） | Naive 逐专家循环 | **`lightop.m_grouped_bf16_gemm_nt_masked`** | Masked 算力 / 误差 | **加速比** |
|---|---:|---:|---|---:|
| **Decode `1` token**（8 行 / 8 专家） | `0.2394 ms` | **`0.0796 ms`** | `0.6 TFLOPS` (`err=0.0`) | **`3.01×`** |
| **Decode `8` tokens**（64 行 / 64 专家） | `1.9001 ms` | **`0.5064 ms`** | `0.8 TFLOPS` (`err=0.0001`) | **`3.75×`** |
| **Decode `16` tokens**（128 行 / 64 专家） | `1.8635 ms` | **`0.5080 ms`** | `1.6 TFLOPS` (`err=0.0005`) | **`3.67×`** |
| **Decode `64` tokens**（512 行 / 64 专家） | `1.8927 ms` | **`0.5123 ms`** | `6.3 TFLOPS` (`err=0.0005`) | **`3.69×`** |
| **Prefill `512` tokens**（4096 行 / 64 专家） | `1.8862 ms` | **`0.5431 ms`** | `47.5 TFLOPS` (`err=0.001`) | **`3.47×`** |
| **Prefill `2048` tokens**（16384 行 / 64 专家） | `1.9023 ms` | **`0.6402 ms`** | **`160.8 TFLOPS`** (`err=0.0`) | **`2.97×`** |

### 实测暴露的两条 MoE 底层铁律

1. **逐专家循环完全卡死在启动与小 Grid 开销上**：只要 64 个专家全部激活，无论 `tokens = 8`（64 行）还是 `tokens = 2048`（16384 行），逐专家循环的耗时都死死钉在 **`1.86 ~ 1.90 ms`**（约 `30 µs/专家 × 64`）。使用单次启动的 `m_grouped_bf16_gemm_nt_masked`（底层加载 `DEEPGEMM_BF16_F16_PERCHANNEL_ASM_TN_MT256x256x64_WGM8_GROUPGEMM_MASKED`）后，全区间稳定提速 **`2.97× ~ 3.75×`**，且因为固定形状掩码特性，**天然兼容 Decode HIP Graph 捕获**。
2. **Contiguous Grouped GEMM 必须配合 `moe_align_block_size` 对齐填充（Gate 1 实测教训）**：同期测试 `lightop.m_grouped_w16a16_gemm_nt_contig_asm`（底层为 `MT256X256X64` 汇编内核）发现：未按专家块粒度对齐填充时（`tokens = 1..512`），尽管单次跑得很快（`0.12 ms`），但数值对拍失败（`max_err = 0.26 ~ 0.37`）；仅当每专家行数严格对齐到 `256`（`tokens = 2048`，每专家 256 行）时方通过零误差校验（`err = 0.0`，`0.7543 ms`，加速 `2.52×`）。这印证了推理框架在调用 Contiguous Grouped GEMM 前必须先执行 **Token 分组重排 + 块对齐填充**（如 `lightop.moe_align_block_size`）；同时正如 [4.1 `Qwen3.6-35B-A3B` 真实抓包](01-framework-profiling.md)所示，`_hcu_moe_align_stage2/3` 在 Decode 中已吃掉 **`22.9%`** 的纯 GPU 时间，因此路由对齐内核的融合优化与 Grouped GEMM 本身同等重要。

---

## 4. 复现命令与源码

```bash
cd experiments
unset ROCBLAS_TENSILE_LIBPATH
# W8A8 INT8 vs BF16 压测
python3 advanced/14_w8a8_int8_gemm_bench.py --out-json exp42_w8a8_results.json
# MoE Grouped GEMM vs Naive 循环压测
python3 advanced/12_moe_grouped_gemm_bench.py --out-json exp42_moe_results.json
```

源码路径：[14_w8a8_int8_gemm_bench.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/14_w8a8_int8_gemm_bench.py) · [12_moe_grouped_gemm_bench.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/12_moe_grouped_gemm_bench.py)
