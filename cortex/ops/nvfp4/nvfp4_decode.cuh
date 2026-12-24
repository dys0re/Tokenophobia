#pragma once

#include <bit>
#include <cuda_runtime.h>

namespace tp::ops {
__host__ __device__ inline float nvfp4_float_bits(unsigned bits) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(bits);
#else
    return std::bit_cast<float>(bits);
#endif
}

__host__ __device__ inline float e2m1_to_fp32(unsigned code) {
    const unsigned mag = code & 7;
    const unsigned bits = mag >= 2 ? (mag << 22) + 0x3f000000u : (mag ? 0x3f000000u : 0);
    return nvfp4_float_bits(bits | ((code & 8) << 28));
}

// E4M3FN has one NaN code per sign and no infinities. The subnormal
// magnitudes are integers times 2^-9, exactly representable in FP32.
__host__ __device__ inline float e4m3_to_fp32(unsigned code) {
    const unsigned mag = code & 127;
    const unsigned mantissa = mag & 7;
    const float subnormal = float(mantissa) * 0x1p-9f;
#ifdef __CUDA_ARCH__
    const unsigned subnormal_bits = __float_as_uint(subnormal);
#else
    const unsigned subnormal_bits = std::bit_cast<unsigned>(subnormal);
#endif
    const unsigned normal_bits = (mag << 20) + 0x3c000000u;
    const unsigned bits = mag == 127 ? 0x7fc00000u : (mag < 8 ? subnormal_bits : normal_bits);
    return nvfp4_float_bits(bits | ((code & 128) << 24));
}
}
