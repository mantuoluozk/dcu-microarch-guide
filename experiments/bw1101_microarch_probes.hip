#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cmath>

#define HIP_CHECK(call) do { \
    hipError_t _err = (call); \
    if (_err != hipSuccess) { \
        fprintf(stderr, "HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_err)); \
        exit(1); \
    } \
} while (0)

template <typename F>
float bench_ms(F fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) fn();
    HIP_CHECK(hipDeviceSynchronize());
    hipEvent_t s, e;
    HIP_CHECK(hipEventCreate(&s));
    HIP_CHECK(hipEventCreate(&e));
    HIP_CHECK(hipEventRecord(s));
    for (int i = 0; i < iters; ++i) fn();
    HIP_CHECK(hipEventRecord(e));
    HIP_CHECK(hipEventSynchronize(e));
    float ms = 0;
    HIP_CHECK(hipEventElapsedTime(&ms, s, e));
    HIP_CHECK(hipEventDestroy(s));
    HIP_CHECK(hipEventDestroy(e));
    return ms / iters;
}

// 1. Minimal kernel for occupancy cap
__global__ void min_occ_kernel(float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) out[0] = 1.0f;
}

// 2. VGPR residency probe
template <int NACC>
__global__ void vgpr_probe_kernel(float* out, int iters) {
    float acc[NACC];
    float seed = static_cast<float>(threadIdx.x & 15) * 0.01f;
    #pragma unroll
    for (int k = 0; k < NACC; ++k) acc[k] = seed + k * 0.001f;
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int k = 0; k < NACC; ++k) acc[k] = acc[k] * 1.00001f + 0.0001f;
    }
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < NACC; ++k) s += acc[k];
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = s;
}

// 3. VALU FP32 FMA vs IMAD overlap
__global__ void valu_fp_only(float* out, int iters) {
    float a = 1.0001f + (threadIdx.x & 7) * 1e-4f, b = 1.0002f, c = 0.0001f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) a = fmaf(a, b, c);
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = a;
}

__global__ void valu_int_only(uint32_t* out, int iters) {
    uint32_t a = 1 + threadIdx.x, b = 1664525u, c = 1013904223u;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) a = a * b + c;
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = a;
}

__global__ void valu_mixed(float* fout, uint32_t* iout, int iters) {
    float a = 1.0001f + (threadIdx.x & 7) * 1e-4f, b = 1.0002f, c = 0.0001f;
    uint32_t x = 1 + threadIdx.x, y = 1664525u, z = 1013904223u;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            a = fmaf(a, b, c);
            x = x * y + z;
        }
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) { fout[0] = a; iout[0] = x; }
}

// 4. LDS b32 vs b128 bandwidth
__global__ void lds_bw_b32(float* out, int iters) {
    __shared__ float smem[256 * 4];
    int tid = threadIdx.x;
    for (int k = 0; k < 4; ++k) smem[tid * 4 + k] = (float)(tid + k) * 0.001f;
    __syncthreads();
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < iters; ++i) {
        int base = ((tid + i) & 255) * 4;
        s0 += smem[base + 0];
        s1 += smem[base + 1];
        s2 += smem[base + 2];
        s3 += smem[base + 3];
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = s0 + s1 + s2 + s3;
}

__global__ void lds_bw_b128(float* out, int iters) {
    __shared__ float4 smem[256];
    int tid = threadIdx.x;
    smem[tid] = make_float4(tid * 0.001f, (tid + 1) * 0.001f, (tid + 2) * 0.001f, (tid + 3) * 0.001f);
    __syncthreads();
    float4 acc = make_float4(0, 0, 0, 0);
    for (int i = 0; i < iters; ++i) {
        float4 v = smem[(tid + i) & 255];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (tid == 0 && blockIdx.x == 0) out[0] = acc.x + acc.y + acc.z + acc.w;
}

// 5. Wave quantization probe (64 vs 65 blocks at 1024 threads)
__global__ void wave_quant_kernel(float* out, int iters) {
    float a = 1.0001f + (threadIdx.x & 15) * 1e-4f;
    for (int i = 0; i < iters; ++i) a = fmaf(a, 1.00001f, 0.0001f);
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = a;
}

// 6. Native FP8 MMAC inline asm on gfx938 (v_mmac_f32_16x16x32_fp8_fp8) - 8 independent chains
using f32x4 = float __attribute__((ext_vector_type(4)));
using i32x2 = uint32_t __attribute__((ext_vector_type(2)));
using i32x4 = int32_t __attribute__((ext_vector_type(4)));

__global__ void mmac_fp8_bench(float* out, int iters) {
    // 8 independent 16x16x32 FP8 accumulators
    f32x4 c0 = {0,0,0,0}, c1 = {0,0,0,0}, c2 = {0,0,0,0}, c3 = {0,0,0,0};
    f32x4 c4 = {0,0,0,0}, c5 = {0,0,0,0}, c6 = {0,0,0,0}, c7 = {0,0,0,0};
    uint64_t a = 0x3c3c3c3c3c3c3c3cULL; // 8x FP8
    uint64_t b = 0x3c3c3c3c3c3c3c3cULL;
    for (int i = 0; i < iters; ++i) {
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c0) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c1) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c2) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c3) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c4) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c5) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c6) : "v"(a), "v"(b));
        asm volatile("v_mmac_f32_16x16x32_fp8_fp8 %0, %1, %2, %0" : "+v"(c7) : "v"(a), "v"(b));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0[0]+c1[0]+c2[0]+c3[0]+c4[0]+c5[0]+c6[0]+c7[0];
}

__global__ void mmac_int8_bench(int32_t* out, int iters) {
    i32x4 c0 = {0,0,0,0}, c1 = {0,0,0,0}, c2 = {0,0,0,0}, c3 = {0,0,0,0};
    i32x4 c4 = {0,0,0,0}, c5 = {0,0,0,0}, c6 = {0,0,0,0}, c7 = {0,0,0,0};
    uint64_t a = 0x0101010101010101ULL;
    uint64_t b = 0x0101010101010101ULL;
    for (int i = 0; i < iters; ++i) {
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c0) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c1) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c2) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c3) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c4) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c5) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c6) : "v"(a), "v"(b));
        asm volatile("v_mmac_i32_16x16x32_i8 %0, %1, %2, %0" : "+v"(c7) : "v"(a), "v"(b));
    }
    if (threadIdx.x == 0 && blockIdx.x == 0) out[0] = c0[0]+c1[0]+c2[0]+c3[0]+c4[0]+c5[0]+c6[0]+c7[0];
}

int main() {
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    printf("Device: %s | Arch: %s | CU: %d | Warp: %d | MaxThr/CU: %d\n",
           prop.name, prop.gcnArchName, prop.multiProcessorCount, prop.warpSize, prop.maxThreadsPerMultiProcessor);

    float* df = nullptr; uint32_t* du = nullptr; int32_t* di = nullptr;
    HIP_CHECK(hipMalloc(&df, 4096));
    HIP_CHECK(hipMalloc(&du, 4096));
    HIP_CHECK(hipMalloc(&di, 4096));

    // 1. Occupancy API cap
    int maxBlk = 0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&maxBlk, min_occ_kernel, 256, 0));
    printf("[PROBE 1] Min kernel occupancy (256 thr): %d blk/CU -> %d waves/CU (nominal %d)\n",
           maxBlk, maxBlk * 4, prop.maxThreadsPerMultiProcessor / prop.warpSize);

    // 2. VGPR residency steps
    int b64=0, b96=0, b128=0, b192=0, b240=0;
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&b64,  vgpr_probe_kernel<64>,  256, 0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&b96,  vgpr_probe_kernel<96>,  256, 0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&b128, vgpr_probe_kernel<128>, 256, 0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&b192, vgpr_probe_kernel<192>, 256, 0));
    HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(&b240, vgpr_probe_kernel<240>, 256, 0));
    printf("[PROBE 2] VGPR occupancy (256 thr): N=64->%dw, N=96->%dw, N=128->%dw, N=192->%dw, N=240->%dw\n",
           b64*4, b96*4, b128*4, b192*4, b240*4);

    // 3. VALU FP vs INT overlap
    int g = prop.multiProcessorCount * 8;
    float t_fp  = bench_ms([&]{ hipLaunchKernelGGL(valu_fp_only, dim3(g), dim3(256), 0, 0, df, 4096); });
    float t_int = bench_ms([&]{ hipLaunchKernelGGL(valu_int_only, dim3(g), dim3(256), 0, 0, du, 4096); });
    float t_mix = bench_ms([&]{ hipLaunchKernelGGL(valu_mixed, dim3(g), dim3(256), 0, 0, df, du, 4096); });
    printf("[PROBE 3] VALU overlap: fp=%.4f ms, int=%.4f ms, mixed=%.4f ms -> serial_ratio=%.1f%%\n",
           t_fp, t_int, t_mix, 100.0 * t_mix / (t_fp + t_int));

    // 4. LDS b32 vs b128
    int lg = prop.multiProcessorCount * 8;
    int liters = 4096;
    double lbytes = (double)lg * 256.0 * liters * 16.0;
    float t_b32  = bench_ms([&]{ hipLaunchKernelGGL(lds_bw_b32, dim3(lg), dim3(256), 0, 0, df, liters); });
    float t_b128 = bench_ms([&]{ hipLaunchKernelGGL(lds_bw_b128, dim3(lg), dim3(256), 0, 0, df, liters); });
    printf("[PROBE 4] LDS BW: b32=%.2f TB/s (%.4f ms), b128=%.2f TB/s (%.4f ms), ratio=%.2fx\n",
           lbytes / (t_b32 * 1e-3) / 1e12, t_b32, lbytes / (t_b128 * 1e-3) / 1e12, t_b128, t_b32 / t_b128);

    // 5. Wave quantization 64 vs 65 blocks
    float t_q64 = bench_ms([&]{ hipLaunchKernelGGL(wave_quant_kernel, dim3(64), dim3(1024), 0, 0, df, 16384); });
    float t_q65 = bench_ms([&]{ hipLaunchKernelGGL(wave_quant_kernel, dim3(65), dim3(1024), 0, 0, df, 16384); });
    printf("[PROBE 5] Wave quant (1024 thr): grid=64 %.4f ms, grid=65 %.4f ms -> %.2fx\n",
           t_q64, t_q65, t_q65 / t_q64);

    // 6. Native FP8 & INT8 MMAC 16x16x32 (8 chains, 4096 waves = 1024 blocks x 256 thr)
    int mblks = 1024, miters = 4096;
    double mops = (double)mblks * 4.0 * miters * 8.0 * (2.0 * 16.0 * 16.0 * 32.0);
    float t_fp8  = bench_ms([&]{ hipLaunchKernelGGL(mmac_fp8_bench,  dim3(mblks), dim3(256), 0, 0, df, miters); });
    float t_int8 = bench_ms([&]{ hipLaunchKernelGGL(mmac_int8_bench, dim3(mblks), dim3(256), 0, 0, di, miters); });
    printf("[PROBE 6] MMAC 16x16x32 (8-chain): FP8=%.2f TFLOPS (%.4f ms) | INT8=%.2f TOPS (%.4f ms)\n",
           mops / (t_fp8 * 1e-3) / 1e12, t_fp8, mops / (t_int8 * 1e-3) / 1e12, t_int8);

    HIP_CHECK(hipFree(df)); HIP_CHECK(hipFree(du)); HIP_CHECK(hipFree(di));
    return 0;
}
