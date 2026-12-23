#pragma once
#include "retina/vit/vit_loader.hpp"
#include "cortex/ops/bf16/bf16_gemm.hpp"
#include <memory>
namespace tp::retina {
inline constexpr int kVitPatches=3520, kVitHidden=1152, kVisualTokens=880;
// Fixed model grid (T,H,W)=(1,44,80), block-major (H/2,W/2,2,2).
// FP32 residual/norm/MLP state; high/low BF16 GEMMs preserve projection
// precision with checkpoint BF16 weights. Input/output boundaries are BF16.
// This is the FP32-state reference policy, not per-block BF16 residual rounding.
// Serialized on one stream, including all plan/workspace use.
class VitEncoder {
public:
    VitEncoder(); ~VitEncoder();
    VitEncoder(const VitEncoder&)=delete;
    VitEncoder& operator=(const VitEncoder&)=delete;
    void initialize(const VitWeights&);
    host::Status forward(const Bf16* patches, Bf16* output, cudaStream_t stream=nullptr);
    std::size_t workspace_bytes() const;
private:
    struct Impl; std::unique_ptr<Impl> impl_;
};
namespace detail {
// Host launch helpers shared with the merger; no RDC/device linkage required.
void layer_norm(const Bf16*, Bf16*, VitLinear, int rows, cudaStream_t);
void finish_linear(const float*, Bf16*, const Bf16* bias, int rows, int columns,
                   bool exact_gelu, cudaStream_t);
void check(host::Status);
void check(cudaError_t);
}
}
