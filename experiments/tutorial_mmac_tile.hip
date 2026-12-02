#include "common.h"

using Half4 = _Float16 __attribute__((ext_vector_type(4)));
using Float4 = float __attribute__((ext_vector_type(4)));

constexpr int width = 16;
constexpr int elements = width * width;

__global__ void multiply_tile(float* output) {
    const int lane = threadIdx.x;
    const int axis = lane % width;       // 0..15: A 的行号 r、B 的列号 c、D 的行号 r
    const int group = lane / width;      // 0..3 : 把 64 个 lane 拆成 4 组，每组 16 个 lane
    const int k_start = 4 * group;       // 每组依次负责 K 维的 0..3 / 4..7 / 8..11 / 12..15

    Half4 a, b;
    for (int j = 0; j < 4; ++j) {
        const int k = k_start + j;
        a[j] = 2 * axis + k;       // A[axis, k]
        b[j] = (k == axis);        // B[k, axis]，单位矩阵（非对称测试可改为 k == (axis + 1) % width）
    }
    Float4 partial = {1, 1, 1, 1};
    Float4 result = __builtin_hcu_mmac_f32_16x16x16_f16(a, b, partial);
    for (int j = 0; j < 4; ++j) {
        const int col = group + 4 * j;   // 输出 D 按组交错映射（步长 4）
        output[axis * width + col] = result[j];
    }
    return;
}

int main() {
    float actual[elements];
    float* device_output = nullptr;
    HIP_CHECK(hipMalloc(&device_output, sizeof(actual)));
    HIP_CHECK(hipMemset(device_output, 0, sizeof(actual)));
    hipLaunchKernelGGL(multiply_tile, dim3(1), dim3(64), 0, 0, device_output);
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipMemcpy(actual, device_output, sizeof(actual), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(device_output));

    for (int row = 0; row < width; ++row) {
        for (int col = 0; col < width; ++col) {
            float expected = 1;
            for (int k = 0; k < width; ++k) {
                expected += (2 * row + k) * (k == col);
            }
            if (actual[row * width + col] != expected) {
                std::fprintf(stderr, "D[%d,%d]: got %g, expected %g\n",
                             row, col, actual[row * width + col], expected);
                return EXIT_FAILURE;
            }
        }
    }
    std::printf("D[2,3] = %g | 256 outputs verified\n", actual[2 * width + 3]);
}
