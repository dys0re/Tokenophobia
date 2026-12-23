#pragma once
#include <cuda_runtime.h>
#include <cassert>
#include <cstdint>
namespace tp::device {
// Caller supplies a valid 16-byte span; debug builds enforce alignment.
__device__ inline uint4 load_u128(const void* p) { assert((reinterpret_cast<std::uintptr_t>(p)&15)==0); return *static_cast<const uint4*>(p); }
__device__ inline void store_u128(void* p, uint4 v) { assert((reinterpret_cast<std::uintptr_t>(p)&15)==0); *static_cast<uint4*>(p)=v; }
__device__ inline float4 load_f128(const float* p) { assert((reinterpret_cast<std::uintptr_t>(p)&15)==0); return *reinterpret_cast<const float4*>(p); }
__device__ inline void store_f128(float* p, float4 v) { assert((reinterpret_cast<std::uintptr_t>(p)&15)==0); *reinterpret_cast<float4*>(p)=v; }
}
