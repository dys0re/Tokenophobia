#pragma once
#include "core/host/status.hpp"
#include <cstddef>

namespace tp::cortex::gdn {
// All pointers are device pointers. Weights are contiguous FP32 or BF16.
// Calls enqueue on stream, allocate nothing, and return launch/argument errors.
enum class WeightType { FP32, BF16 };
struct Weight { const void* data{}; WeightType type{WeightType::FP32}; };
struct Shape {
    int tokens{}, key_heads{16}, value_heads{32}, key_dim{128}, value_dim{128};
    // Zero selects the contiguous token stride. Allows views into Q|K|V.
    std::size_t q_stride{}, k_stride{}, v_stride{};
};
struct Sequence {
    Shape shape;
    const float *q{}, *k{}, *v{}, *a{}, *b{}, *A_log{}, *dt_bias{}, *initial_state{};
};
struct Diagnostics { float *log_decay{}, *alpha{}, *beta{}; };
std::size_t workspace_bytes(Shape shape);
bool valid_shape(Shape shape);
// Causal depthwise convolution with four taps. Input/output and initial/final
// tail may each alias. The three tail rows are ordered oldest to newest.
tp::host::Status causal_conv1d(const float* input, Weight weight, const float* initial_tail,
    float* output, float* final_tail, int tokens, int channels, bool activation = true,
    cudaStream_t stream = nullptr);
// Same convolution with FP32 buffers, rounding the activated output and raw
// history to the BF16 boundary used between trunk operations.
tp::host::Status causal_conv1d_bf16_boundary(const float* input, Weight weight, const float* initial_tail,
    float* output, float* final_tail, int tokens, int channels, bool activation = true,
    cudaStream_t stream = nullptr);
tp::host::Status gates(const float* a, const float* b, const float* A_log,
    const float* dt_bias, Diagnostics out, int tokens, int heads, cudaStream_t stream = nullptr);
// Q and K outputs [T,H_v,K]; repeated adjacent value heads share a key head.
tp::host::Status normalize_qk(const Sequence& input, float* q, float* k,
    cudaStream_t stream = nullptr);
// Scratch layout: normalized Q, normalized K, log_decay, alpha, beta (FP32).
// Scratch must be float-aligned and disjoint from inputs/outputs. Initial/final
// state may alias; all other tensors must be disjoint. T=0 copies state unchanged.
tp::host::Status sequential(const Sequence& input, float* output, float* final_state,
    void* workspace, std::size_t bytes, Diagnostics diagnostics = {}, cudaStream_t stream = nullptr);
tp::host::Status gated_rmsnorm(const float* core, const float* z, Weight weight,
    float* output, int rows, int dim = 128, float eps = 1e-6f, cudaStream_t stream = nullptr);
}  // namespace tp::cortex::gdn
