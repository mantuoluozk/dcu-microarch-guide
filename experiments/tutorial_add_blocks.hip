#include "common.h"

#include <algorithm>
#include <vector>

// Standalone FP32 add. Change only the launch geometry for a given element count.
__global__ void residual_add(const float* a, const float* b, float* c, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) c[i] = a[i] + b[i];
    return;
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    std::fprintf(stderr, "%s %s | %d CU | wave size %d\n",
                 prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize);
    constexpr int width = 4096;
    constexpr int sizes[] = {256, 128, 64};
    constexpr int rounds = 9;
    std::puts("rows,elements,threads_per_block,blocks,round,iterations,us_per_launch,validation");
    for (int rows : {1, 128, 8192}) {
        const int n = rows * width;
        const size_t bytes = size_t(n) * sizeof(float);
        const int iterations = rows == 8192 ? 100 : 1000;
        std::vector<float> a(n), b(n), c(n);
        for (int i = 0; i < n; ++i) {
            a[i] = float(i % 1021);
            b[i] = float(i % 4093) - 2046.0f;
        }
        float *da, *db, *dc;
        HIP_CHECK(hipMalloc(&da, bytes));
        HIP_CHECK(hipMalloc(&db, bytes));
        HIP_CHECK(hipMalloc(&dc, bytes));
        HIP_CHECK(hipMemcpy(da, a.data(), bytes, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(db, b.data(), bytes, hipMemcpyHostToDevice));
        float samples[3][rounds]{};
        // Rotate the order so each block size runs first, second and last equally often.
        for (int r = 0; r < rounds; ++r) {
            for (int j = 0; j < 3; ++j) {
                const int k = (r + j) % 3;
                const int threads = sizes[k];
                const int blocks = (n + threads - 1) / threads;
                auto launch = [&]() {
                    hipLaunchKernelGGL(residual_add, dim3(blocks), dim3(threads), 0, 0, da, db, dc, n);
                };
                // Clear stale results with a NaN pattern, then validate every output outside timing.
                HIP_CHECK(hipMemset(dc, 0xff, bytes));
                launch();
                HIP_CHECK(hipGetLastError());
                HIP_CHECK(hipMemcpy(c.data(), dc, bytes, hipMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) {
                    if (c[i] != a[i] + b[i]) {
                        std::fprintf(stderr, "Mismatch at %d (rows=%d, threads=%d)\n", i, rows, threads);
                        return EXIT_FAILURE;
                    }
                }
                const float us = 1000.0f * benchmark_kernel(launch, 10, iterations);
                HIP_CHECK(hipGetLastError());
                samples[k][r] = us;
                std::printf("%d,%d,%d,%d,%d,%d,%.6f,pass\n",
                            rows, n, threads, blocks, r + 1, iterations, us);
            }
        }
        for (int k = 0; k < 3; ++k) {
            std::sort(samples[k], samples[k] + rounds);
            std::fprintf(stderr, "rows=%d threads=%d median=%.3f us range=[%.3f, %.3f]\n",
                         rows, sizes[k], samples[k][rounds / 2], samples[k][0], samples[k][rounds - 1]);
        }
        HIP_CHECK(hipFree(da));
        HIP_CHECK(hipFree(db));
        HIP_CHECK(hipFree(dc));
    }
}
