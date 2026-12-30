# E10 · 真实推理 Shape 的 Triton GEMM 调优与 Split-K 消融

**研究问题**　在 BW100（`gfx936`）上，将 [E09](lab07-triton-gemm-vs-rocblas.md) 的方阵 GEMM 参数迁移到真实大模型推理（`Qwen3-8B`：`H=4096, I=12288`）的 **Prefill** 与 **Decode** 形状时，瓶颈和最优配置会发生怎样的变化？

**核心结论（BW100 空闲单卡实测）**：
- **Prefill（大 `M`）**：把 Triton 分块从 E09 的 `128×128×32 (s=1)` 调优到 `128×256×64 (8w, s=2)`，`2048×4096×4096` 算力从 **`90.38` 升至 `129.99 TFLOPS`（+43.8%）**，`4096³` 升至 **`130.79 TFLOPS`**；`diagnose_kernel.py` 定位其与 `rocBLAS`（`259.30 TFLOPS`）的剩余差距主要来自 LDS Bank Conflict（`1.40 conflicts/LDS inst`）。
- **Decode（小 `M`）**：把 Prefill 大分块 `128×128×32` 直接拿去跑 `16×4096×4096`，仅启动 **`32` 个 Block**（64 CU 有一半完全空转），有效带宽仅 `195.4 GB/s`；改用窄分块 `16×64×64`（`grid=64`）耗时直接减半（**`2.09×` 提速**，`173.1 → 82.9 µs`），在 `16×12288×4096`（`grid=192`）上有效带宽达 **`977.2 GB/s`**。
- **两段式 Split-K 的隐藏陷阱**：独立 `hipprof` PMC 证实，在 `16×4096×4096` 上开启 `SPLIT_K=8`（`grid=512`）使第一阶段 GEMM 内核本身耗时暴降 **74.9%**（`182.78 → 45.82 µs`，逼近 rocBLAS 的 `31.7 µs`），但独立启动第二阶段规约 Kernel 吃掉了约 `40 µs` 额外开销，抵消了整体收益。

[适用环境](#实测环境与复现命令) · [对应理论 1.4 Roofline](../04-scheduling/occupancy-and-roofline.md#_6-5-roofline-模型与-bw100-对照) · [对应理论 4.2 GEMM](../llm-opt/02-gemm-and-moe.md)

---

## 1. BW100 实测结果（FP16 输入输出、FP32 累加）

所有配置均通过 FP32 参考计算逐元素误差校验（全部 `max_err = 0.0002`）。计时为无 profiler 态 HIP Event 测量，预热 10 次后取 5 轮中位数（每轮 30 次 dispatch）。

::: info 与 E09 软件栈版本的口径差异（Triton 3.1.0 vs 3.6.0）

细心的读者会发现，同一 `4096³`、`128×128×32 (4w, s=1)` 配置在 [E09](lab07-triton-gemm-vs-rocblas.md)（V1 环境：`DTK 26.04 / Triton 3.1.0`）中占 `8,704 B` LDS、跑 `97.33 TFLOPS`，而在本页 E10（V2 环境：`DTK 26.04.1 / Triton 3.6.0`）中占 `32,768 B` LDS、跑 `90.95 TFLOPS`。这是因为 Triton 3.6.0 调整了 HCU 后端的默认 LDS 布局与分块 lowering 策略，使 `BK=64, s=2` 的上限得以拉升至 **`130.79 TFLOPS`**。对比两页数据时请以各自同环境内的相对增益为准。

:::

![E10 Prefill 算力调优与 Decode 窄分块/Split-K 耗时对照](/data/bw100-20261225/figures/e10-infer-gemm.png)

### 1.1 Prefill 大 `M` 形状（Compute-bound，计算强度 > 1000 FLOPs/B）

| 形状（`M×N×K` / 计算强度） | 实现配置 | 耗时 (ms) | 算力 (TFLOPS) | Grid Block 数 | 相对 Triton 基线 |
|---|---|---:|---:|---:|---:|
| **`4096×4096×4096`**（`1365.3 FLOPs/B`） | `PyTorch → rocBLAS FP16` | `0.5282` | **`260.18`** | — | `2.86×` |
| | `Triton 128×128×32 (4w, s=1)` | `1.5112` | `90.95` | 1024 | `1.00×` |
| | `Triton 128×128×64 (4w, s=2)` | `1.0703` | `128.41` | 1024 | `1.41×` |
| | `Triton 128×256×64 (8w, s=2)` | **`1.0508`** | **`130.79`** | 512 | **`1.44×`** |
| **`2048×4096×4096`**（`1024.0 FLOPs/B`） | `PyTorch → rocBLAS FP16` | `0.2650` | **`259.30`** | — | `2.87×` |
| | `Triton 128×128×32 (4w, s=1)` | `0.7604` | `90.38` | 512 | `1.00×` |
| | `Triton 128×128×64 (4w, s=2)` | `0.5412` | `126.98` | 512 | `1.41×` |
| | `Triton 128×256×64 (8w, s=2)` | **`0.5286`** | **`129.99`** | 256 | **`1.44×`** |
| **`2048×12288×4096`**（`1228.8 FLOPs/B`） | `PyTorch → rocBLAS FP16` | `0.7910` | **`260.62`** | — | `2.90×` |
| | `Triton 128×128×32 (4w, s=1)` | `2.2905` | `90.01` | 1536 | `1.00×` |
| | `Triton 128×128×64 (4w, s=2)` | `1.6180` | `127.41` | 1536 | `1.42×` |
| | `Triton 128×256×64 (8w, s=2)` | **`1.5885`** | **`129.78`** | 768 | **`1.44×`** |

### 1.2 Decode 小 `M` 形状（Memory-bound，计算强度 1 ~ 62 FLOPs/B）

| 形状（`M×N×K` / 计算强度） | 实现配置 | 耗时 (ms) | 有效带宽 (GB/s) | 算力 (TFLOPS) | Grid Block 数 |
|---|---|---:|---:|---:|---:|
| **`1×4096×4096`**（`1.0 FLOPs/B`） | `PyTorch → rocBLAS FP16` | **`0.0311`** | **`1081.0`** | `1.08` | — |
| | `Triton 128×128×32`（Prefill 分块） | `0.1731` | `193.9` | `0.19` | **32（半卡空转）** |
| | `Triton 16×64×64 (SK=1)` | **`0.0822`** | **`408.4`** | `0.41` | **64（铺满 CU）** |
| | `Triton 16×64×64 (SK=8, 两段式)` | `0.0859` | `390.9` | `0.39` | 512 |
| **`8×4096×4096`**（`8.0 FLOPs/B`） | `PyTorch → rocBLAS FP16` | **`0.0317`** | **`1062.2`** | `8.46` | — |
| | `Triton 128×128×32` | `0.1729` | `194.8` | `1.55` | 32 |
| | `Triton 16×64×64 (SK=1)` | **`0.0831`** | **`405.1`** | `3.23` | 64 |
| **`16×4096×4096`**（`15.9 FLOPs/B`） | `PyTorch → rocBLAS FP16` | **`0.0317`** | **`1067.8`** | `16.95` | — |
| | `Triton 128×128×32` | `0.1731` | `195.4` | `3.10` | 32 |
| | `Triton 16×64×64 (SK=1)` | **`0.0829`** | **`408.1`** | `6.48` | 64 |
| | `Triton 16×64×64 (SK=8, 两段式)` | `0.0863` | `392.1` | `6.22` | 512 |
| **`64×4096×4096`**（`62.1 FLOPs/B`） | `PyTorch → rocBLAS FP16` | **`0.0373`** | **`926.9`** | `57.52` | — |
| | `Triton 128×128×32` | `0.1737` | `199.2` | `12.36` | 32 |
| | `Triton 16×64×64 (SK=1)` | **`0.1201`** | **`288.1`** | `17.88` | 256 |
| **`16×12288×4096`**（`15.9 FLOPs/B`） | `PyTorch → rocBLAS FP16` | **`0.0824`** | **`1227.8`** | `19.54` | — |
| | `Triton 128×128×32` | `0.1876` | `539.3` | `8.58` | 96 |
| | `Triton 16×64×64 (SK=1)` | **`0.1036`** | **`977.2`** | `15.55` | 192 |

---

## 2. 独立 `hipprof` PMC 与 `.s` 汇编归因（用自研工具验证）

以下指标均由独立进程 `hipprof --pmc --pmc-type 3` 采集，经 [diff_hipprof_pmc.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/diff_hipprof_pmc.py) 与 [diagnose_kernel.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/diagnose_kernel.py) 自动解析：

| 采集配置（独立 7 次 dispatch 后 5 次均值） | 内核耗时 (µs) | `grd` (线程总数) | `lds` (B) | `arch_vgpr` | `scr` | `SQ_LDS_BANK_CONFLICT` | `SQ_WAIT_INST_LDS` | `TCC_HIT` (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Decode16 · 128×128×32`（Prefill 分块） | `182.78` | `8,192`（32 块） | `32,768` | `108` | `0` | `278,528` | `190,870` | `19.45%` |
| `Decode16 · 16×64×64 (SK=1)` | `92.93` | `16,384`（64 块） | `8,192` | `76` | `0` | `272,384` | `291,256` | `32.54%` |
| **`Decode16 · 16×64×64 (SK=8)`（仅第一阶段内核）** | **`45.82`** | **`131,072`（512 块）** | `8,192` | `76` | `0` | `344,064` | `752,153` | `31.17%` |
| `Prefill2048 · 128×128×32 (s=1)` | `760.83` | `131,072` | `32,768` | `108` | `0` | `4,456,448` | `4,324,719` | `87.79%` |
| **`Prefill2048 · 128×128×64 (s=2)`** | **`548.06`** | `131,072` | `32,768` | `128` | `0` | `4,456,448` | `6,716,176` | `87.08%` |

### 四条关键微架构归因

1. **为什么 Decode `B=1, 8, 16` 在 `rocBLAS` 上耗时几乎完全相同（`31.1 / 31.7 / 31.7 µs`）？**
   权重矩阵 `4096×4096` FP16 固定占 `32 MiB`，读取量几乎不随 `M ≤ 16` 变化。`rocBLAS` 在这三档均跑出 `1062 ~ 1081 GB/s`（在 `16×12288×4096` 上达 `1227.8 GB/s`，逼近 BW100 HBM 只读上限 `1.29 TB/s`），彻底验证了 1.4 的 Roofline 预测。
2. **为什么 Prefill 大分块不能直接跑 Decode？**
   `128×128×32` 在 `16×4096×4096` 上只产生 `ceil(16/128) × (4096/128) = 32` 个 Block，在 BW100 的 64 个 CU 上直接造成**半卡空转**，且 `BM=128` 里有 `112` 行全是零填充浪费。改用窄分块 `16×64×64`（`64` Block、LDS 从 `32 KiB` 降至 `8 KiB`、VGPR 从 `108` 降至 `76`）立刻提速 **`2.09×`**。
3. **两段式 Split-K 的收益与边界**：
   `diff_hipprof_pmc.py` 对 `decode16_prefilltile` 与 `decode16_splitk8` 的对比显示，`SPLIT_K=8` 把主计算内核本身从 `182.78 µs` 压到了 **`45.82 µs`（-74.9%）**；但由于示例采用“先写 FP32 缓冲、再单独启动 `splitk_reduce_kernel` 归约”的两段写法，第二阶段启动与规约本身耗时约 `40 µs`，导致端到端总时间（`86.3 µs`）未能快过 `SK=1`（`82.9 µs`）。工程实践中对极短 Decode GEMM 做 Split-K，应使用单内核尾声归约（或如 `rocBLAS` 派发的大 `BK=128/256` 窄 Tile，见 [4.1 真实 SGLang 热点](../llm-opt/01-framework-profiling.md)）。
4. **Triton 3.6.0 与 `rocBLAS` 的剩余差距来源**：
   `diagnose_kernel.py` 对 `Prefill_QKV_Out_2048_Triton_128x128x64_4w_s2.s` 的静态与 PMC 联合审计显示：`vgpr=126 (spill=0), v_mmac=128, dwordx4=16, ds_b128=8, lds=32768 B`（刚好卡住 32 KiB 悬崖未越线），但 **`SQ_LDS_BANK_CONFLICT = 4.46 M`（`1.40 conflicts/LDS inst`）**——说明当前 Triton 后端在 `gfx936` 上的 LDS 布局仍存在较多 Bank Conflict，是追近 `rocBLAS`（`259 TFLOPS`）的首要方向。

---

## 3. 实测环境与复现命令 {#实测环境与复现命令}

- **测试时间与节点**：`2026-12-25`，BW100（`gfx936:sramecc+:xnack-`，`64 CU`，空闲单卡独占 `HCU[0]`），驱动 `6.4.2-V2.1.0`。
- **软件栈**：`DTK 26.04.1`、`DCC 25.10.0-0 (clang 17.0.0)`、`PyTorch 2.11.0 (hip 6.3.26113)`、`Triton 3.6.0`、`lightop 0.6.0`。
- **环境提示**：部分专项推理镜像预设了 `ROCBLAS_TENSILE_LIBPATH`，通用基准测试前请先 `unset ROCBLAS_TENSILE_LIBPATH` 以使用 `/opt/dtk/lib/rocblas/library`。

```bash
cd experiments
unset ROCBLAS_TENSILE_LIBPATH
python3 advanced/11_e10_infer_gemm_tuning.py --out-json e10_results.json --isa-dir e10_isa

# 独立采集 PMC 并用自研脚本对比与红线诊断
hipprof --pmc --pmc-type 3 -o pmc_prefilltile python3 advanced/11_e10_infer_gemm_tuning.py --profile-case decode16_prefilltile
hipprof --pmc --pmc-type 3 -o pmc_splitk8     python3 advanced/11_e10_infer_gemm_tuning.py --profile-case decode16_splitk8
python3 diff_hipprof_pmc.py pmc_prefilltile.csv pmc_splitk8.csv --kernel gemm
python3 diagnose_kernel.py --arch gfx936 --flops 68719476736 --bytes 67108864 \
  --block-size 256 --grid-blocks 512 --isa e10_isa/Prefill_QKV_Out_2048_Triton_128x128x64_4w_s2.s \
  --pmc pmc_prefill2048_128x128x64.csv --kernel gemm --expect-mmac
```

::: details 查看完整实验源码（`experiments/advanced/11_e10_infer_gemm_tuning.py`）

<<< ../../experiments/advanced/11_e10_infer_gemm_tuning.py

:::
