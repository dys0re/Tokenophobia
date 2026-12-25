#pragma once
#include "core/abi/model.hpp"
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <cstddef>

namespace tp::cortex::norm {
enum class NormWeightMode { WeightOffsetPlusOne, DirectWeight };
// Contiguous rows; x and out may alias. Weight must not alias output.
tp::host::Status rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int rows, int hidden_dim, float eps,
    NormWeightMode mode, cudaStream_t stream);
inline tp::host::Status rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* out, int rows, int dim, NormWeightMode mode, cudaStream_t stream) {
    return rmsnorm_bf16(x, w, out, rows, dim, 1e-6f, mode, stream);
}
tp::host::Status rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
    __nv_bfloat16* out, int rows, int hidden_dim, const tp::abi::NormContract& contract,
    cudaStream_t stream);
// Contiguous 4096-element rows with BF16 rounding at the residual boundary.
// The two outputs must be disjoint, and weight must not alias either output.
tp::host::Status residual_add_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* delta,
    const __nv_bfloat16* weight, __nv_bfloat16* out_sum, __nv_bfloat16* out_norm,
    int rows, cudaStream_t stream);
tp::host::Status gated_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight,
    const __nv_bfloat16* z, __nv_bfloat16* out, int rows, int hidden_dim,
    float eps, cudaStream_t stream);
tp::host::Status swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
}
