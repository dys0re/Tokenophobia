#pragma once
#include "cortex/gdn/gdn_ops.hpp"
#include <cstdint>

namespace tp::cortex::scan {
// Configurable 32/64-token WY scan with double-precision cumulative log
// decays. Scratch holds the chunk factors, state snapshots, and update tiles.
// Scratch must be disjoint and float-aligned. State may alias initial_state.
std::size_t workspace_bytes(gdn::Shape shape, int chunk_size = 32);
tp::host::Status chunkwise(const gdn::Sequence& input, float* output, float* final_state,
    void* workspace, std::size_t bytes, int chunk_size = 32,
    gdn::Diagnostics diagnostics = {}, cudaStream_t stream = nullptr);
struct NVFP4Weight {
    const std::uint8_t *packed{}, *scales{}; // row-major, adjacent low/high nibble, group 16
    const float* scale_2{};                 // shared multiplicative device scalar
    int rows{}, columns{};
};
struct Layer0Weights {
    gdn::Weight input_norm, conv, gated_norm, A_log, dt_bias;
    NVFP4Weight qkv, z, out;
    gdn::Weight a, b; // [32, qkv.columns], BF16 or FP32
};
struct Layer0Input {
    const float *hidden{}, *initial_state{}, *initial_tail{};
    int tokens{}, hidden_dim{4096};
};
// Caller owns every output; dimensions are [T, width] unless noted.
struct Layer0Output {
    float *normalized{}, *qkv_projection{}, *z_projection{}, *a{}, *b{};
    float *conv_output{}, *conv_tail{}; // [3,8192] tail
    float *core_output{}, *final_state{}, *gated_output{};
    float *output_projection{}, *residual_output{};
};
enum class Mode { Sequential, Chunkwise };
std::size_t layer0_workspace_bytes(int tokens, int chunk_size = 32);
// Full layers.0 attention branch; projection columns can describe the sparse
// fixture subcircuit (64) or the full hidden width (4096). FP32 activations and
// accumulation, exact NVFP4 decode; no intermediate BF16 rounding.
tp::host::Status layer0(const Layer0Input& input, const Layer0Weights& weights,
    const Layer0Output& output, Mode mode, void* workspace, std::size_t bytes,
    int chunk_size = 32, cudaStream_t stream = nullptr);
}  // namespace tp::cortex::scan
