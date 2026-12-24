#pragma once
#include "motor/readout/readout_head.hpp"

namespace tp::motor {
inline constexpr std::uint32_t kFlagTargetAbsent = 1u << 0;
inline constexpr std::uint32_t kFlagTaskDone = 1u << 1;
inline constexpr std::uint32_t kFlagNeedAnnotate = 1u << 2;
// Channels [0:3] binary, [3:7] regression, [7:dim] categorical logits.
// Optional diagnostics [m,3*dim] contain raw, temperature-scaled, probabilities
// (regression channels in the last segment retain their raw values).
struct DecisionProbeConfig {
    int dimension = 8, max_m = 4;
    float temperature = 1.f;
    float thresholds[3] = {.5f,.5f,.5f};
    abi::ScoreSemantics semantics = abi::ScoreSemantics::PairwiseLogOdds;
};
// Single stream owner. Initialization uploads FP32 linear weights once; execute
// performs no allocations, decoding, or mutation of any model state.
class DecisionProbeHead final : public IReadoutHead {
public:
    DecisionProbeHead();
    ~DecisionProbeHead() override;
    DecisionProbeHead(const DecisionProbeHead&) = delete;
    DecisionProbeHead& operator=(const DecisionProbeHead&) = delete;
    host::Status initialize(const float* weights, const float* bias, DecisionProbeConfig = {});
    void bind_decisions(abi::DecisionResult* device_buffer) { bound_ = device_buffer; }
    abi::ReadoutKind kind() const override { return abi::ReadoutKind::DecisionProbe; }
    abi::ReadoutDescriptor descriptor() const override;
    std::size_t gpu_scratch_bytes() const override { return 0; }
    host::Status execute_decision(const __nv_bfloat16*, int, abi::DecisionResult*, float*, cudaStream_t);
    host::Status execute(const __nv_bfloat16*, int, const std::uint32_t*, HeadResult*, float*, cudaStream_t) override;
private:
    host::Status launch(const __nv_bfloat16*, int, abi::DecisionResult*, HeadResult*, float*, cudaStream_t);
    float *weights_{}, *bias_{};
    abi::DecisionResult* bound_{};
    DecisionProbeConfig config_{};
    bool ready_{};
};
}
