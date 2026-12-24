#pragma once
#include "retina/vit/vit_loader.hpp"
#include "cortex/ops/bf16/bf16_gemm.hpp"
#include <memory>
namespace tp::retina {
inline constexpr int kVitPatches=3520, kVitHidden=1152, kVisualTokens=880;
enum class VitPrecisionPolicy { StandardBF16, MixedCompensated, ReferenceCompensated };
inline constexpr auto kDefaultVitPrecisionPolicy=VitPrecisionPolicy::MixedCompensated;
// Fixed model grid (T,H,W)=(1,44,80), block-major (H/2,W/2,2,2).
// FP32 residuals, Welford normalization and online softmax under all policies.
// Compensated blocks use high/low BF16 components for projections and attention.
// Input/output boundaries are BF16.
// Serialized on one stream, including all plan/workspace use.
class VitEncoder {
public:
    VitEncoder(); ~VitEncoder();
    VitEncoder(const VitEncoder&)=delete;
    VitEncoder& operator=(const VitEncoder&)=delete;
    void initialize(const VitWeights&, VitPrecisionPolicy policy=kDefaultVitPrecisionPolicy);
    VitPrecisionPolicy precision_policy() const;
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
