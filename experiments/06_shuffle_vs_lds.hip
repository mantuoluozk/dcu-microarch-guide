#include "common.h"
#include <vector>
#include <cmath>

constexpr int BLOCK_SIZE = 256;

// Method A: Pure LDS tree reduction (9 __syncthreads())
__global__ void reduce_lds_kernel(const float* __restrict__ in, float* __restrict__ out, int cols) {
    __shared__ float sdata[BLOCK_SIZE];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (int c = tid; c < cols; c += BLOCK_SIZE) sum += in[row * cols + c];
    sdata[tid] = sum;
    __syncthreads();
    for (int offset = BLOCK_SIZE / 2; offset > 0; offset >>= 1) {
        if (tid < offset) sdata[tid] += sdata[tid + offset];
        __syncthreads();
    }
    if (tid == 0) out[row] = sdata[0];
}

// Method B: Wave64 __shfl_down + 1 LDS barrier
__global__ void reduce_shuffle_kernel(const float* __restrict__ in, float* __restrict__ out, int cols) {
    __shared__ float wave_sums[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid % warpSize;
    int wave_id = tid / warpSize;
    int num_waves = BLOCK_SIZE / warpSize;

    float sum = 0.0f;
    for (int c = tid; c < cols; c += BLOCK_SIZE) sum += in[row * cols + c];
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset);
    if (lane == 0) wave_sums[wave_id] = sum;
    __syncthreads();

    if (wave_id == 0) {
        float final_sum = (lane < num_waves) ? wave_sums[lane] : 0.0f;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) final_sum += __shfl_down(final_sum, offset);
        if (lane == 0) out[row] = final_sum;
    }
}

// Pure multi-round reduction (simulating Online Softmax / small-row barrier-dominated workload)
__global__ void pure_reduce_lds_kernel(float* __restrict__ out, int rounds) {
    __shared__ float sdata[BLOCK_SIZE];
    int tid = threadIdx.x;
    float acc = 1.0f;
    for (int r = 0; r < rounds; ++r) {
        sdata[tid] = acc;
        __syncthreads();
        for (int offset = BLOCK_SIZE / 2; offset > 0; offset >>= 1) {
            if (tid < offset) sdata[tid] += sdata[tid + offset];
            __syncthreads();
        }
        acc = sdata[0] * (1.0f / BLOCK_SIZE);
    }
    if (tid == 0) out[blockIdx.x] = acc;
}

__global__ void pure_reduce_shuffle_kernel(float* __restrict__ out, int rounds) {
    __shared__ float wave_sums[8];
    int tid = threadIdx.x;
    int lane = tid % warpSize;
    int wave_id = tid / warpSize;
    int num_waves = BLOCK_SIZE / warpSize;
    float acc = 1.0f;
    for (int r = 0; r < rounds; ++r) {
        float sum = acc;
        for (int offset = warpSize / 2; offset > 0; offset >>= 1) sum += __shfl_down(sum, offset);
        if (lane == 0) wave_sums[wave_id] = sum;
        __syncthreads();
        if (wave_id == 0) {
            float final_sum = (lane < num_waves) ? wave_sums[lane] : 0.0f;
            for (int offset = warpSize / 2; offset > 0; offset >>= 1) final_sum += __shfl_down(final_sum, offset);
            if (lane == 0) wave_sums[0] = final_sum;
        }
        __syncthreads();
        acc = wave_sums[0] * (1.0f / BLOCK_SIZE);
    }
    if (tid == 0) out[blockIdx.x] = acc;
}

void run_row_case(int rows, int cols, const char* label) {
    size_t n = (size_t)rows * cols;
    std::vector<float> h_in(n, 1.0f), h_out(rows, 0.0f);
    float *d_in = nullptr, *d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_in, n * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_out, rows * sizeof(float)));
    HIP_CHECK(hipMemcpy(d_in, h_in.data(), n * sizeof(float), hipMemcpyHostToDevice));

    float t_lds = benchmark_kernel([&] { hipLaunchKernelGGL(reduce_lds_kernel, dim3(rows), dim3(BLOCK_SIZE), 0, 0, d_in, d_out, cols); });
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, sizeof(float), hipMemcpyDeviceToHost));
    float v_lds = h_out[0];

    float t_shfl = benchmark_kernel([&] { hipLaunchKernelGGL(reduce_shuffle_kernel, dim3(rows), dim3(BLOCK_SIZE), 0, 0, d_in, d_out, cols); });
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, sizeof(float), hipMemcpyDeviceToHost));
    float v_shfl = h_out[0];

    printf("  [%s] %dx%d | Pure LDS=%.4f ms (v=%.1f) | Wave Shuffle=%.4f ms (v=%.1f) | Speedup=%.2fx\n",
           label, rows, cols, t_lds, v_lds, t_shfl, v_shfl, t_lds / t_shfl);

    HIP_CHECK(hipFree(d_in));
    HIP_CHECK(hipFree(d_out));
}

int main() {
    printf("=== E05: Row Reduction (Pure LDS+Barriers vs Wave64 Shuffle+1 LDS) ===\n");
    run_row_case(8192, 4096, "Large Row / HBM-bound");
    run_row_case(65536, 256, "Small Row / Sync-heavy");

    float* d_out = nullptr;
    HIP_CHECK(hipMalloc(&d_out, 4096 * sizeof(float)));
    float p_lds = benchmark_kernel([&] { hipLaunchKernelGGL(pure_reduce_lds_kernel, dim3(4096), dim3(BLOCK_SIZE), 0, 0, d_out, 64); });
    float p_shfl = benchmark_kernel([&] { hipLaunchKernelGGL(pure_reduce_shuffle_kernel, dim3(4096), dim3(BLOCK_SIZE), 0, 0, d_out, 64); });
    printf("  [Pure 64-round Reduction] 4096 blocks | Pure LDS=%.4f ms | Wave Shuffle=%.4f ms | Speedup=%.2fx\n",
           p_lds, p_shfl, p_lds / p_shfl);
    HIP_CHECK(hipFree(d_out));
    return 0;
}
