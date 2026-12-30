# E05 · Wavefront Shuffle 规约 vs LDS 规约

**研究问题**　用 Wave64 `__shfl_down` 替代部分 LDS 规约能省多少时间？在不同行宽（大行 HBM 受限 vs 小行/纯规约）下收益边界在哪里？

本实验已在 **BW100（`gfx936`）与 BW1101（`gfx938`）** 上复测。在大行规约（`8192×4096`）中两代均稳定提速 **`1.06×`**，将 LDS 占用从 `1024 B` 压至 `32 B`、屏障次数从 `9` 次降为 `1` 次。

[适用环境](../baselines/bw100-gfx936.md) · [BW1101 跨代基线](../baselines/bw1100-gfx938.md) · [复现命令](#复现命令)

## BW100 & BW1101 实测结果

| 规约场景与规模 | `__syncthreads()` / LDS | Pure LDS 耗时 | **Wave Shuffle 耗时** | 加速比 |
|---|---|---:|---:|---:|
| **BW100 大行 `8192 × 4096`**（HBM 主导） | `9` 次 / `1024 B` → `1` 次 / `32 B` | `0.1357 ms` | **`0.1286 ms`** | **`1.06×`** |
| **BW1101 大行 `8192 × 4096`**（HBM 主导） | `9` 次 / `1024 B` → `1` 次 / `32 B` | `0.1392 ms` | **`0.1307 ms`** | **`1.06×`** |
| **BW1101 小行 `65536 × 256`**（同步密集） | 同上 | `0.2468 ms` | `0.2463 ms` | `1.00×` |
| **BW1101 64 轮循环规约**（含每轮广播回写） | 每轮 2 次屏障 + LDS 广播 | `0.5449 ms` | `0.6809 ms` | `0.80×`（反例：循环内多余广播反增开销） |

## 复现命令

```bash
cd experiments
make 06_shuffle_vs_lds && ./06_shuffle_vs_lds
```

> **源码：** [06_shuffle_vs_lds.hip](https://github.com/mantuoluozk/dcu-microarch-guide/blob/main/experiments/06_shuffle_vs_lds.hip)  
> **关联理论：** [1.3 Block 屏障与 wave 内 Shuffle](../03-memory/memory-hierarchy.md#区分三种等待)

## 实验原理：什么时候根本不需要写回 LDS？

在 RMSNorm、LayerNorm、Softmax 等算子中，经常需要把一行数据规约成一个标量（Sum 或 Max）：

- **传统纯 LDS 规约：** 把线程部分和写入 `__shared__`，随后在 `128 → 64 → 32 → 16 → 8 → 4 → 2 → 1` 每一步都执行一次 `__syncthreads()`（对应 ISA 中的 `s_waitcnt lgkmcnt(0)` + `s_barrier`），同步开销极高。
- **Wavefront Shuffle + 极简 LDS：** 同一 Wave64 内的 64 个线程直接通过 `__shfl_down` 在寄存器级别完成 `32 → 16 → 8 → 4 → 2 → 1` 规约（零 LDS 读写、零 Barrier）；只有每个 Wave 的 `lane == 0` 把结果写进仅有几个 `float` 的 LDS，做 **1 次** `__syncthreads()` 后由 Wave 0 收尾。

## 现象拆解与工程结论

1. **所测收益约为 7 μs。** 大输入上的差值包含全局访存、同步和指令路径的综合变化。可用更小的输入和同访存量的对照进一步分离 Barrier 的贡献。
2. **何时 Shuffle 会拉开巨大差距？** 当 `cols` 较小（例如 Hidden Size = 128/256）或算子内部需要多轮高频规约（如 FlashAttention 的 Online Softmax）时，省去 LDS 读写与多轮 `s_barrier` 会带来极其可观的提速——在 [BW100 2026-12-25 纯规约探针](../baselines/bw100-gfx936.md)（剥离大行 HBM 读取主导效应）中，`Wave64 __shfl_down + LDS` 较纯 LDS 树规约提速 **`1.81×`**（对应 [1.3 行规约对比](../03-memory/memory-hierarchy.md#区分三种等待)）。

::: details 查看源码与实现细节

```cpp title="experiments/06_shuffle_vs_lds.hip"
#include "common.h"
#include <vector>

constexpr int BLOCK_SIZE = 256;

// 方式 A：纯 LDS 树状规约（需要 8 次 __syncthreads()）
__global__ void reduce_lds_kernel(const float* __restrict__ in,
                                  float* __restrict__ out,
                                  int cols) {
    __shared__ float sdata[BLOCK_SIZE];
    int row = blockIdx.x;
    int tid = threadIdx.x;

    float sum = 0.0f;
    for (int c = tid; c < cols; c += BLOCK_SIZE) {
        sum += in[row * cols + c];
    }
    sdata[tid] = sum;
    __syncthreads();

    for (int offset = BLOCK_SIZE / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            sdata[tid] += sdata[tid + offset];
        }
        __syncthreads();
    }
    if (tid == 0) out[row] = sdata[0];
}

// 方式 B：Wave 内 __shfl_down 寄存器规约 + 仅 1 次 LDS 汇总
__global__ void reduce_shuffle_kernel(const float* __restrict__ in,
                                      float* __restrict__ out,
                                      int cols) {
    __shared__ float wave_sums[8]; // 兼容 Wave64 (4 waves) 与 Wave32 (8 waves)
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % warpSize;
    int wave_id = tid / warpSize;
    int num_waves = BLOCK_SIZE / warpSize;

    float sum = 0.0f;
    for (int c = tid; c < cols; c += BLOCK_SIZE) {
        sum += in[row * cols + c];
    }

    // 1. Wave 内寄存器级规约（无 LDS、无 Barrier）
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down(sum, offset);
    }

    // 2. 仅每个 Wave 的 Lane 0 写入 LDS
    if (lane == 0) wave_sums[wave_id] = sum;
    __syncthreads();

    // 3. Wave 0 汇总全部 Wave 的部分和
    if (wave_id == 0) {
        float final_sum = (lane < num_waves) ? wave_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
            final_sum += __shfl_down(final_sum, offset);
        }
        if (lane == 0) out[row] = final_sum;
    }
}
```

:::

::: details 查看原始终端输出

```text
$ ./06_shuffle_vs_lds
=== Exp 6: Row Reduction (LDS+Barrier vs Wave Shuffle, 8192x4096) ===
  Pure LDS + Barriers   :   0.1357 ms (out[0]=4096.0)
  Wave Shuffle + 1 LDS  :   0.1286 ms (out[0]=4096.0)
  Speedup               : 1.06x
```

:::
