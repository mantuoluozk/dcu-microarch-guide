#include "common.h"
#include <vector>

constexpr int LIGHT_ITERS = 4096;
constexpr int HEAVY_ITERS = 512;

template <int MODE>
__global__ void light_branch_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float x = in[gid];
    float y = 1.0001f;
    for (int i = 0; i < LIGHT_ITERS; ++i) {
        if constexpr (MODE == 0) {
            x = x * 1.00001f + y;
        } else if constexpr (MODE == 1) {
            if (((threadIdx.x / warpSize) & 1) == 0) x = x * 1.00001f + y;
            else x = x * 0.99999f - y;
        } else if constexpr (MODE == 2) {
            if ((threadIdx.x & 1) == 0) x = x * 1.00001f + y;
            else x = x * 0.99999f - y;
        } else if constexpr (MODE == 3) {
            int lane_mod = threadIdx.x & 3;
            if (lane_mod == 0) x = x * 1.00001f + y;
            else if (lane_mod == 1) x = x * 0.99999f - y;
            else if (lane_mod == 2) x = x * 1.00002f + y * 0.5f;
            else x = x * 0.99998f - y * 0.5f;
        }
    }
    out[gid] = x;
}

__device__ __noinline__ float heavy_work(float x, float c) {
    #pragma unroll 4
    for (int k = 0; k < 32; ++k) x = fmaf(x, 1.00001f, c);
    return x;
}

// Heavy branch: avoids predicated if-conversion, measures real s_cbranch_scc vs EXEC serialization
template <int WAYS>
__global__ void heavy_branch_kernel(const float* __restrict__ in, float* __restrict__ out, int n) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float x = in[gid];
    int lane = threadIdx.x & 63;
    for (int i = 0; i < HEAVY_ITERS; ++i) {
        if constexpr (WAYS == 1) {
            // True wave-uniform branch (blockIdx.x is scalar across wave)
            if ((blockIdx.x & 1) == 0) x = heavy_work(x, 0.001f);
            else x = heavy_work(x, -0.001f);
        } else if constexpr (WAYS == 2) {
            if ((lane & 1) == 0) x = heavy_work(x, 0.001f);
            else x = heavy_work(x, -0.001f);
        } else if constexpr (WAYS == 4) {
            int m = lane & 3;
            if (m == 0) x = heavy_work(x, 0.001f);
            else if (m == 1) x = heavy_work(x, -0.001f);
            else if (m == 2) x = heavy_work(x, 0.002f);
            else x = heavy_work(x, -0.002f);
        } else if constexpr (WAYS == 64) {
            // 64-way unique branch per lane via loop peeling / switch-like dispatch
            for (int target = 0; target < 64; ++target) {
                if (lane == target) x = heavy_work(x, 0.0001f * (target + 1));
            }
        }
    }
    out[gid] = x;
}

int main() {
    constexpr int N = 1 << 20;
    std::vector<float> h_in(N, 1.0f);
    float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, N * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, N * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), N * sizeof(float), hipMemcpyHostToDevice));

    dim3 block(256), grid((N + 255) / 256);

    float t0 = benchmark_kernel([&] { hipLaunchKernelGGL(light_branch_kernel<0>, grid, block, 0, 0, d_in, d_out, N); });
    float t1 = benchmark_kernel([&] { hipLaunchKernelGGL(light_branch_kernel<1>, grid, block, 0, 0, d_in, d_out, N); });
    float t2 = benchmark_kernel([&] { hipLaunchKernelGGL(light_branch_kernel<2>, grid, block, 0, 0, d_in, d_out, N); });
    float t3 = benchmark_kernel([&] { hipLaunchKernelGGL(light_branch_kernel<3>, grid, block, 0, 0, d_in, d_out, N); });

    printf("=== E03 Part A: Light Branch (1 FMA, Predicated If-Conversion) ===\n");
    printf("  0. No branch (Baseline)           : %7.4f ms (1.00x)\n", t0);
    printf("  1. Wave-uniform (non-const warp)  : %7.4f ms (%.2fx)\n", t1, t1 / t0);
    printf("  2. 2-way Lane-divergent           : %7.4f ms (%.2fx)\n", t2, t2 / t0);
    printf("  3. 4-way Lane-divergent           : %7.4f ms (%.2fx)\n", t3, t3 / t0);

    float h1 = benchmark_kernel([&] { hipLaunchKernelGGL(heavy_branch_kernel<1>, grid, block, 0, 0, d_in, d_out, N); }, 3, 10);
    float h2 = benchmark_kernel([&] { hipLaunchKernelGGL(heavy_branch_kernel<2>, grid, block, 0, 0, d_in, d_out, N); }, 3, 10);
    float h4 = benchmark_kernel([&] { hipLaunchKernelGGL(heavy_branch_kernel<4>, grid, block, 0, 0, d_in, d_out, N); }, 3, 10);
    float h64 = benchmark_kernel([&] { hipLaunchKernelGGL(heavy_branch_kernel<64>, grid, block, 0, 0, d_in, d_out, N); }, 2, 5);

    printf("\n=== E03 Part B: Heavy Branch (32 FMA noinline, Real EXEC Serialization) ===\n");
    printf("  1. True Wave-uniform (blockIdx&1) : %7.4f ms (1.00x)\n", h1);
    printf("  2. 2-way Lane-divergent           : %7.4f ms (%.2fx)\n", h2, h2 / h1);
    printf("  3. 4-way Lane-divergent           : %7.4f ms (%.2fx)\n", h4, h4 / h1);
    printf("  4. 64-way Lane-divergent          : %7.4f ms (%.2fx)\n", h64, h64 / h1);

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
    return 0;
}
