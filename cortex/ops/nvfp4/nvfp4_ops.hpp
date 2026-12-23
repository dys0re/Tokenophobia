#pragma once
#include "cortex/ops/bf16/bf16_gemm.hpp"
#include "core/abi/tensor.hpp"

#include <cmath>
namespace tp::ops {
// Non-owning canonical RowMajorLowNibbleFirst/group-16 view. scale_2 is a
// device FP32 scalar; all fused projection partners may point to the same scalar.
struct Nvfp4Weight {
    const std::uint8_t* packed{};
    const std::uint8_t* scales{};
    const float* scale_2{};
    int n{}, k{};
};
// Canonical oracle ordering: E2M1 * RN_FP32(E4M3 * scale_2).
__host__ __device__ inline float e4m3_to_fp32(unsigned u) {
    unsigned e=(u>>3)&15, m=u&7;
    float v = e ? ldexpf(1.0f+float(m)*0.125f,int(e)-7) : float(m)*0.001953125f;
    if ((u&127)==127) v=NAN;
    return copysignf(v,(u&128)?-1.0f:1.0f);
}
tp::host::Status nvfp4_dequant(Nvfp4Weight, void* output, abi::DType, cudaStream_t = nullptr);
tp::host::Status nvfp4_gemv_decode(Nvfp4Weight, const __nv_bfloat16* x, __nv_bfloat16* y,
                                   int m, cudaStream_t = nullptr);
class Nvfp4PrefillPlan {
public:
    // Workspace is partitioned into BF16 tile and a bounded cuBLASLt suffix.
    // tile_rows is a startup tuning parameter, independent of GPU SM/VRAM size.
    tp::host::Status prepare(const abi::DeviceSpec&, const abi::TargetProfile&, Nvfp4Weight,
                            int m, const __nv_bfloat16* x, __nv_bfloat16* y,
                            void* workspace, std::size_t bytes, int tile_rows=256, cudaStream_t = nullptr);
    tp::host::Status run(Nvfp4Weight, const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t = nullptr) const;
private:
    Bf16GemmPlan main_, tail_;
    __nv_bfloat16* tile_{};
    int m_{}, n_{}, k_{}, tile_rows_{};
    bool ready_{};
};
tp::host::Status nvfp4_gemm_prefill(const Nvfp4PrefillPlan&, Nvfp4Weight,
                                     const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t);
}
