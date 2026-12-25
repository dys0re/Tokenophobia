#pragma once
#include "cortex/ops/bf16/bf16_gemm.hpp"
#include "core/abi/tensor.hpp"

#include "cortex/ops/nvfp4/nvfp4_decode.cuh"
namespace tp::ops {
// Non-owning canonical RowMajorLowNibbleFirst/group-16 view. scale_2 is a
// device FP32 scalar; all fused projection partners may point to the same scalar.
struct Nvfp4Weight {
    const std::uint8_t* packed{};
    const std::uint8_t* scales{};
    const float* scale_2{};
    int n{}, k{};
};
// Canonical dequant ordering is E2M1 * RN_FP32(E4M3 * scale_2).
tp::host::Status nvfp4_dequant(Nvfp4Weight, void* output, abi::DType, cudaStream_t = nullptr);
tp::host::Status nvfp4_gemv_decode(Nvfp4Weight, const __nv_bfloat16* x, __nv_bfloat16* y,
                                   int m, cudaStream_t = nullptr);
class Nvfp4PrefillPlan {
public:
    // Workspace is partitioned into BF16 tile and a bounded cuBLASLt suffix.
    // Zero tile_rows sizes the tile from caller workspace. Prepare a plan per exact
    // batch size before SEAL, then reuse it on the same stream without allocations.
    tp::host::Status prepare(const abi::DeviceSpec&, const abi::TargetProfile&, Nvfp4Weight,
                            int m, const __nv_bfloat16* x, __nv_bfloat16* y,
                            void* workspace, std::size_t bytes, int tile_rows=0, cudaStream_t = nullptr);
    tp::host::Status run(Nvfp4Weight, const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t = nullptr) const;
    bool single_tile() const noexcept { return ready_ && tile_rows_==n_; }
    std::size_t expanded_bytes() const noexcept { return std::size_t(n_)*std::size_t(k_)*sizeof(__nv_bfloat16); }
    tp::host::Status expand(const Nvfp4Weight&, __nv_bfloat16* tile, std::size_t tile_capacity,
                           cudaStream_t = nullptr) const;
    tp::host::Status run_expanded(const Nvfp4Weight&, const __nv_bfloat16* x, const __nv_bfloat16* tile,
                                 __nv_bfloat16* y, void* slot_base, std::size_t slot_bytes,
                                 cudaStream_t = nullptr) const;
private:
    Bf16GemmPlan main_, tail_;
    __nv_bfloat16* tile_{};
    int n_{}, k_{}, tile_rows_{};
    bool ready_{};
};
tp::host::Status nvfp4_gemm_prefill(const Nvfp4PrefillPlan&, Nvfp4Weight,
                                     const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t);
}
