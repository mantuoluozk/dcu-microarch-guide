# 4.3 Attention 与 KV Cache 访存优化

在长上下文与高并发大模型推理中，Attention 在两个阶段的硬件挑战截然不同：Prefill 阶段核心在于通过分块片上融合消除 $O(S^2)$ 中间注意力矩阵的 HBM 往返与显存爆炸；Decode 阶段则是纯粹的 HBM 带宽与离散分页（Paged KV Cache）访存优化。

本节以 `Qwen3-8B` 几何配置（GQA `num_q_heads = 32`, `num_kv_heads = 8`, `head_dim = 128`, BF16）在 BW100 空闲单卡（`2026-12-25`，`DTK 26.04.1`，`flash_attn 2.8.4`）上完成实测与微架构剖析。

---

## 1. Prefill 实测：FlashAttention-2 vs Eager Attention

![BW100 Prefill FlashAttention-2 与 Decode PagedAttention KV 带宽实测](/data/bw100-20261225/figures/attention-fa2-paged-kv.png)

标准非融合 Attention 需要把 `S × S` 的分数矩阵与 Softmax 概率矩阵反复写回 HBM；FlashAttention-2 将 `Q×K^T → Online Softmax → P×V` 全部留在片上 LDS 与 VGPR 内完成（规约走 Wave64 Shuffle/DPP，`exp` 走 SFU，矩阵乘走 `v_mmac`）。

BW100 单卡实测结果（`B = 1, Hq = 32, Hkv = 8, D = 128, BF16, causal = True`，全部通过数值误差校验）：

| 上下文长度 `S` | Eager 耗时 / 峰值显存 | **FlashAttention-2 耗时** | **FA2 算力 (TFLOPS)** | **FA2 峰值显存** | **加速比 / 显存压缩** | 最大误差 |
|---:|---|---:|---:|---:|---|---:|
| **512** | `0.4004 ms` / `130.2 MiB` | **`0.1120 ms`** | `19.17` | `10.1 MiB` | **`3.58×`** / 省 `12.9×` | `0.00098` |
| **2048** | `4.6166 ms` / `1392.0 MiB` | **`0.5021 ms`** | `68.43` | `80.3 MiB` | **`9.19×`** / 省 `17.3×` | `0.00098` |
| **4096** | `17.6698 ms` / `5328.0 MiB` | **`1.4770 ms`** | `93.05` | `144.5 MiB` | **`11.96×`** / 省 **`36.9×`** | `0.00195` |
| **8192** | —（超 20 GiB 显存） | **`4.8163 ms`** | **`114.15`** | `257.0 MiB` | 长上下文唯一可行路径 | — |

**微架构解读**：
- 在 `S = 4096` 时，Eager Attention 仅中间注意力矩阵就吃掉 `5.33 GiB` 显存且耗时 `17.67 ms`，而 FlashAttention-2 将峰值显存压缩至 `144.5 MiB`（省 **`36.9×`**）并提速 **`11.96×`**；
- 到 `S = 8192` 时，FA2 在因果掩码下达到 **`114.15 TFLOPS`**（因包含 Online Softmax SFU 指数与规约开销，稳态低于纯 GEMM 的 `260 TFLOPS`）。

---

## 2. Decode 实测：PagedAttention 离散 KV 带宽与 `page_size = 64` 红线

Decode 阶段每步只查询 1 个新 token，却要完整扫描全部历史 KV Cache。以 `Qwen3-8B`（GQA `32:8`）为例，相比传统 MHA（`32:32`），GQA 将每层 KV 头数压缩至 `1/4`，直接把 Decode KV HBM 读取量降低 **4 倍**；即便如此，在 `B = 16, S_kv = 8192, Hkv = 8, D = 128, BF16` 下，单层单步仍需读取 `16 × 2 × 8 × 128 × 8192 × 2 B = 512 MiB` KV 数据（按 BW100 `1.29 ~ 1.37 TB/s` 理论上限，耗时下限约 `0.38 ~ 0.40 ms`），属于纯粹的 **HBM 带宽受限（Memory-bound）** 算子；其中页面内通常采用 `BSHD / NHD`（最后一维 `head_dim = 128` 连续）布局，以确保 Wave64 沿 `D` 维发起 128-bit 合并加载。

在 BW100 上使用 `flash_attn.flash_attn_with_kvcache` 构造<strong>随机打乱的离散页表（<code>block_table</code>，<code>page_size = 64</code>）</strong>模拟真实服务碎片化后的 PagedAttention 读取，实测有效 KV 带宽：

| Batch Size `B` | 历史长度 `S_kv` | KV 读取总量 (MiB) | BW100 实测耗时 (ms) | **有效 KV 带宽 (GB/s)** | 占 E01 拷贝上限 (`1367 GB/s`) 比例 |
|---:|---:|---:|---:|---:|---:|
| **1** | `1024` | `4.0` | `0.0356` | `117.8` | `8.6%`（启动/规约主导） |
| **1** | `4096` | `16.0` | `0.0421` | `398.5` | `29.2%` |
| **1** | `8192` | `32.0` | `0.0554` | **`605.4`** | `44.3%` |
| **8** | `1024` | `32.0` | `0.0544` | `616.8` | `45.1%` |
| **8** | `4096` | `128.0` | `0.1608` | `834.6` | `61.1%` |
| **8** | `8192` | `256.0` | `0.3053` | `879.3` | `64.3%` |
| **16** | `1024` | `64.0` | `0.0919` | `730.1` | `53.4%` |
| **16** | `4096` | `256.0` | `0.3030` | `886.0` | `64.8%` |
| **16** | `8192` | **`512.0`** | **`0.5858`** | **`916.5`** | **`67.0%`** |

### 实机验证出的三条 BW100（`gfx936`）Attention 底层洞察

1. **硬红线：BW100 PagedAttention 强制要求 `page_size` 为 `64` 的整数倍**
   - 实测在 `flash_attn_with_kvcache` 传入 `page_size = 16` 时，底层模板 `paged_attention_kernel_bshd<..., 128, 128, 64, 256, 4>` 直接触发 `KERNEL VMFault` 越界访问；在 SGLang 0.5.18 中使用默认 `--page-size 1` 则直接抛出 `Paged KV cache block size must be divisible by 64 at gfx936 platform`。
   - 切换为 `page_size = 64` 后全部用例通过零误差对拍（`max_err = 0.0`）。部署 SGLang / vLLM 或编写自定义 PagedAttention 内核时，必须把 `page_size = 64` 作为 `gfx936` 硬约束。
2. **海光 `flash_attn` 已内置自动两阶段 Split-KV（FlashDecoding）**
   - 对比 `num_splits = 1 / 0 / 8 / 16`，所有档位耗时几乎一致（例如 `B=1, S_kv=8192` 均为 `0.0553 ~ 0.0555 ms`，有效带宽高达 **`606 GB/s`**）。
   - 结合 [4.1 SGLang 真实抓包](01-framework-profiling.md) 与内核队列分析可见，BW100 的 `paged_attention_kernel_bshd` 在底层自动以两阶段模式派发（阶段 1 按 `grid.z` 沿序列切分并行拉取 KV，阶段 2 调用 `paged_attention_combine` 合并各段 `(O, m, l)`），因此在 `B=1`（仅 8 个 KV Head，远小于 64 CU）时依然能拉出超过 `600 GB/s` 的有效带宽，并在 `B=16, S_kv=8192` 碎片化随机页表下冲到 **`916.5 GB/s`**（约为 HBM 连续只读上限 `1.29 TB/s` 的 `71%`）。
3. **进一步压缩长上下文 Decode 延迟的方向**：
   - **KV Cache 8-bit 量化（INT8 / FP8）**：将 512 MiB 搬运量直接减半至 256 MiB（注意在 `gfx936` 上控制反量化 VALU 指令数，避免触发 1.2 的 VALU 串行瓶颈）；
   - **稀疏注意力（Sparse Attention）**：对超长上下文（32K–128K）仅拉取 Top-K 重要页面（容器已内置 `fa_sparse_attention_decode` / `sparse_gqa_paged_attn_func`），从算法源头降低逻辑 KV 读取字节数。

---

## 3. 复现命令与源码

```bash
cd experiments
python3 advanced/13_attention_prefill_decode_kv.py --out-json exp43_attention_results.json
```

源码路径：[13_attention_prefill_decode_kv.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/13_attention_prefill_decode_kv.py)
