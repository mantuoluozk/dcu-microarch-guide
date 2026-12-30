# E08 · Memory-bound 算子融合与四门禁端到端优化实战（RMSNorm & Fused Add + RMSNorm）

**研究问题**　在 BW100 与 BW1101 上，将非融合算子融合成单个 Triton Kernel 能把有效带宽拉到硬件上限的多少？如何用仓库自带的四门禁闭环工具（`.s` + `hipprof --pmc` + `diff_hipprof_pmc.py` + `diagnose_kernel.py`）完成一次完整的单变量调优与反例拦截？

- **纯 RMSNorm（`8192×4096` FP16）**：BW100 上 Triton 融合提速 **`19.21×`**（`1293.8 GB/s`，占拷贝上限 `94.6%`）；BW1101 上提速 **`11.61×`**，有效带宽飙升至 **`1572.2 GB/s`**（占拷贝上限 `87.4%`）。
- **主线算子 A · `Fused Residual Add + RMSNorm`（BW1101 四门禁实战）**：Triton 融合较 PyTorch 非融合提速 **`8.01×`**，有效带宽达 **`1677.8 GB/s`**（占 BW1101 `1798 GB/s` 显存拷贝上限的 **`93.3%`**）；随后将 `num_warps` 从 `4` 调至 `8` 时，**`diff_hipprof_pmc.py` 现场捕获 G8 告警**（`arch_vgpr` 降 40%，但 `SQ_WAIT_INST_LDS` 暴涨 `+372%` 且无 profiler 耗时略慢），完整演示四门禁如何自动拦截负优化。

[适用环境](../baselines/bw100-gfx936.md) · [BW1101 跨代基线](../baselines/bw1100-gfx938.md) · [复现命令](#复现命令)

## 1. 纯 RMSNorm 跨代对比（BW100 vs BW1101）

| 实现方式（`8192 × 4096` FP16） | BW100 耗时 / 有效带宽 | **BW1101 耗时 / 有效带宽** | 底层特征 |
|---|---:|---:|---|
| `PyTorch Unfused` | `1.9925 ms` / `67.36 GB/s` | `0.9916 ms` / `135.36 GB/s` | 多独立 Kernel 反复读写 HBM |
| `lightop.fused_rms_norm_contiguous` | `0.1139 ms` / `1178.54 GB/s` (`17.49×`) | `0.1151 ms` / `1166.31 GB/s` (`8.62×`) | `fused_rms_kernel_contiguous` |
| **`Triton Fused`** | **`0.1037 ms` / `1293.82 GB/s` (`19.21×`)** | **`0.0854 ms` / `1572.19 GB/s` (`11.61×`)** | `shared=32 B, s_barrier=2, permute/dpp` |

## 2. 四门禁端到端优化标杆：`Fused Add + RMSNorm`（BW1101 实机全流程）

对照第一部分贯穿始终的 **算子 A（`h = x + r; y = rmsnorm(h) * w`，`8192×4096` FP16，逻辑最小流量 `268.4 MB`）**，按 [Agent 四门禁协议](../05-modeling/auto-analysis.md) 走完完整闭环（源码：[17_triton_fused_add_rmsnorm_4gate.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/17_triton_fused_add_rmsnorm_4gate.py)）：

| 迭代版本 | Gate 1（FP32 对拍） | Gate 2（`.s` 静态体检） | Gate 3（无 profiler 中位数计时） | 有效带宽 / 加速比 | 门禁决策 |
|---|---|---|---|---:|---|
| `v0 · PyTorch Unfused` | 参考基准 | 多独立内核 | `1.2809 ms` | `209.56 GB/s` (`1.00×`) | 基线 |
| **`v1 · Triton Fused (4 warps)`** | **`err_y=0.0039, err_h=0.0020`** | `vgpr=40, scr=0, lds=16 B` | **`0.1600 ms`** | **`1677.83 GB/s` (`8.01×`)** | **通过保留** |
| `v2 · Triton Fused (8 warps)` | `err_y=0.0039, err_h=0.0020` | `vgpr=22, scr=0, lds=32 B, dwordx4=3, barriers=2` | `0.1605 ms` | `1672.59 GB/s` (`7.98×`) | **Gate 3/4 拦截回滚（G8）** |

### 实机工具链输出（Gate 2 + Gate 4 真实终端记录）

```text
$ python3 diff_hipprof_pmc.py pmc_add_rmsnorm_v1.csv pmc_add_rmsnorm_v2.csv --kernel fused_add_rmsnorm
=== hipprof PMC Diff (last 5 dispatches) ===
Metric                   |         Before (4w) |          After (8w) |                  Delta
---------------------------------------------------------------------------------------------
Avg Kernel Time (us)     |              158.18 |              158.30 |          +0.13 (+0.1%)
wgr                      |                 256 |                 512 |         +256 (+100.0%)
lds (B)                  |                  16 |                  32 |          +16 (+100.0%)
scr (B)                  |                   0 |                   0 |                     +0
arch_vgpr                |                  40 |                  24 |           -16 (-40.0%)
SQ_LDS_BANK_CONFLICT     |                 0.0 |                 0.0 |                   +0.0
SQ_WAIT_INST_LDS         |            12,725.8 |            60,091.6 |    +47,365.8 (+372.2%)
TCC_HIT_RATE (%)         |                9.93 |               11.53 |         +1.60 (+16.1%)

=== Guardrail Diagnostics ===
  [G8 NOTICE] Some resource/wait counters decreased while PMC duration increased; verify with unprofiled HIP Event timing before keeping.

$ python3 diagnose_kernel.py --arch gfx938 --flops 201326592 --bytes 268435456 \
    --block-size 512 --grid-blocks 8192 --isa add_rmsnorm_v2_8w.s \
    --pmc pmc_add_rmsnorm_v2.csv --kernel fused_add_rmsnorm
ISA (add_rmsnorm_v2_8w.s): vgpr=22 (spill=0), sgpr=18, v_mmac=0, dwordx4=3, barriers=2
PMC (fused_add_rmsnorm_kernel): dur=158.30 us, vgpr=24, lds=32 B, scr=0 B, LDS_BC=0, WAIT_LDS=60091.6
```

**闭环结论**：`v1 (4 warps)` 已将有效带宽拉至 BW1101 拷贝上限（`1798 GB/s`）的 **`93.3%`**；强行翻倍 `num_warps` 到 8 虽然把 `arch_vgpr` 压低了 40%，却将跨波 LDS 规约等待拉高了 `+372.2%`，净收益为负。通过四门禁闭环，我们果断保留 `v1` 并回滚 `v2`。

## 复现命令

```bash
cd experiments/advanced
python3 07_triton_fused_rmsnorm.py
python3 10_lightop_vs_triton_pytorch.py
```

> **源码：** [07_triton_fused_rmsnorm.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/07_triton_fused_rmsnorm.py) & [10_lightop_vs_triton_pytorch.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/10_lightop_vs_triton_pytorch.py)  
> **关联理论：** [1.4 Roofline 性能上限](../04-scheduling/occupancy-and-roofline.md#_6-5-roofline-模型与-bw100-对照)

## 实验原理：为什么 RMSNorm 的核心是“减少 HBM 往返”？

按最少 FP16 读写估算，每元素约 4–5 FLOPs / 4 B。这个口径下计算强度约为 1.25 FLOPs/B，可从访存和融合着手验证。

- **PyTorch 拆解实现：** `mul` → `mean` → `add` → `rsqrt` → `mul` → `mul`，每一步都要把中间结果写回 HBM，再由下一个 Kernel 重新读入。
- **Triton / `lightop` 融合实现：** 只从 HBM 读 1 次输入 `X` 进 VGPR，在片上寄存器与 Wavefront 内完成平方和规约，再一次性写回输出 `Y`（总 HBM 理论流量仅 `2 × 8192 × 4096 × 2B = 134.2 MB`）。
- **与生产推理算子 A（`Fused Add + RMSNorm`）的衔接**：本实验测量纯 RMSNorm 的融合收益；在实际 Transformer 推理（如 [4.1 `Qwen3-8B`](../llm-opt/01-framework-profiling.md) 中的 `fused_add_rms_kernel_fp32_tiled`）中，还会把前序残差加法 `h = x + residual` 一并融入同一 Kernel，进一步省去整张残差张量的 HBM 读写与一次 `~3 µs` 启动开销。

## Triton 编译元数据与 AMDGCN ISA 剖析

`07_triton_fused_rmsnorm.py` 自动导出了 `KernelMetadata` 与汇编文件 `07_rmsnorm_isa.s`：

```text
KernelMetadata(..., arch='gfx936', backend_name='hip', num_warps=8, warp_size=64, shared=32, ...)
[ISA Summary (amdgcn)] total_lines=436, load_dword=3, s_waitcnt=18, s_barrier=2, permute/dpp=1
```

**怎么读这份 ISA 摘要？**
1. **`shared=32`：** 整个 Block 有 `num_warps=8`（512 线程），却只用了 **32 字节 LDS**（正好 8 个 `float`），因为每个 Wave64 内部全部通过寄存器级跨 Lane 指令（`permute/dpp`）规约，只把 8 个部分和放进 LDS 汇总。
2. **仅 `2` 次 `s_barrier`：** 相比传统纯 LDS 树状规约省去了大量同步停顿，减少了这份实现里的同步开销。

::: details 查看源码与实现细节

```python title="experiments/advanced/07_triton_fused_rmsnorm.py"
import time
import torch
import triton
import triton.language as tl


@triton.jit
def rmsnorm_fwd_kernel(
    X_ptr, W_ptr, Y_ptr,
    stride_x_row, stride_y_row,
    N: tl.constexpr, eps: tl.constexpr, BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0)                  # 每个 Program (Block) 负责矩阵的一行
    cols = tl.arange(0, BLOCK_N)            # 0..4095（覆盖整行特征维度）
    mask = cols < N

    x_ptrs = X_ptr + row * stride_x_row + cols
    w_ptrs = W_ptr + cols
    y_ptrs = Y_ptr + row * stride_y_row + cols

    # 1. 从 HBM 一次性加载整行到 VGPR 并转为 FP32 累加精度
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)

    # 2. 全部在寄存器 / Wavefront 内完成规约（不回写 HBM）
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w

    # 3. 仅写回一次结果到 HBM
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)
```

对比 `lightop` 的调用与 `torch.profiler` 抓包（[10_lightop_vs_triton_pytorch.py](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/advanced/10_lightop_vs_triton_pytorch.py)）：

```python title="experiments/advanced/10_lightop_vs_triton_pytorch.py (核心对比片段)"
y_lop = lightop.fused_rms_norm_contiguous(out.clone(), x, w, eps)

with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
) as prof:
    lightop.fused_rms_norm_contiguous(out, x, w, eps)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=5))
```

:::

::: details 查看原始终端输出

```text
$ python3 07_triton_fused_rmsnorm.py
=== Exp 7: Triton Fused RMSNorm (8192x4096, torch.float16) ===
  Max diff vs PyTorch   : 0.003906
  PyTorch Unfused       :   1.9920 ms | Effective BW =   67.38 GB/s
  Triton Fused          :   0.1038 ms | Effective BW = 1293.03 GB/s
  Speedup               : 19.19x

[Triton Metadata] KernelMetadata(..., arch='gfx936', backend_name='hip', ..., num_warps=8, ..., shared=32, ..., warp_size=64)

[ISA Summary (amdgcn)] total_lines=436, load_dword=3, s_waitcnt=18, s_barrier=2, permute/dpp=1
  Full ISA saved to 07_rmsnorm_isa.s
```

```text
$ python3 10_lightop_vs_triton_pytorch.py
=== Exp 10: PyTorch vs Triton vs lightop RMSNorm (8192x4096, torch.float16) ===
  Max diff (Triton  vs PyTorch): 0.001953
  Max diff (lightop vs PyTorch): 0.001953
  PyTorch Unfused         :   1.9925 ms | Effective BW =   67.36 GB/s
  Triton Fused            :   0.1037 ms | Effective BW = 1293.82 GB/s
  lightop fused_rms_norm  :   0.1139 ms | Effective BW = 1178.54 GB/s
```

:::
