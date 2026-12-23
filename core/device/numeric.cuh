#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
namespace tp::device {
inline constexpr unsigned kWarpSize = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;
__host__ __device__ constexpr std::uint64_t index_64(std::uint32_t row, std::uint32_t stride, std::uint32_t column = 0) {
    return std::uint64_t{row} * stride + column;
}
__host__ __device__ constexpr bool is_aligned(std::uint64_t address, std::uint64_t alignment = 16) {
    return alignment && !(alignment & (alignment-1)) && !(address & (alignment-1));
}
__host__ __device__ inline float decode_e2m1(unsigned nibble) {
    const float magnitudes[8] = {0.0f,0.5f,1.0f,1.5f,2.0f,3.0f,4.0f,6.0f};
    float x = magnitudes[nibble & 7];
    return (nibble & 8) ? -x : x;
}
__host__ __device__ inline float softplus(float x) { return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))); }
__host__ __device__ inline float sigmoid(float x) { float z=expf(-fabsf(x)); return x >= 0 ? 1.0f/(1.0f+z) : z/(1.0f+z); }
__host__ __device__ inline __nv_bfloat16 to_bf16(float x) { return __float2bfloat16_rn(x); }
__host__ __device__ inline float to_fp32(__nv_bfloat16 x) { return __bfloat162float(x); }
}
