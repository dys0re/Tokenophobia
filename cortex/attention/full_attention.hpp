#pragma once
#include "core/abi/state.hpp"
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstddef>

namespace tp::cortex::attention {
tp::host::Status split_q_gate_bf16(const __nv_bfloat16* projection,
    __nv_bfloat16* q, __nv_bfloat16* gate, int tokens, int num_q_heads,
    int head_dim, cudaStream_t stream);
tp::host::Status apply_output_gate_bf16(const __nv_bfloat16* context,
    const __nv_bfloat16* gate, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
struct FullAttnKVCache {
    __nv_bfloat16* k = nullptr;
    __nv_bfloat16* v = nullptr;
    int max_seq_len = 0;
};
// Model-specialized 16:4 GQA, D=256, BF16 R1 cache. Cache must be disjoint
// from q/k/v/context. Appends at past_len; caller owns the valid-prefix length.
tp::host::Status causal_gqa_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, __nv_bfloat16* context, int tokens, int past_len,
    FullAttnKVCache cache, cudaStream_t stream);
// Row-major weight [out_cols,in_cols], x [tokens,x_stride], output contiguous.
// Handle is caller-owned, pre-created/pre-warmed; its stream and pointer mode
// are configured by this call. No allocation occurs in this implementation.
tp::host::Status linear_bf16(cublasHandle_t handle, const __nv_bfloat16* x,
    const __nv_bfloat16* weight, __nv_bfloat16* out, int tokens, int in_cols,
    int out_cols, int x_stride, cudaStream_t stream);
struct FullAttnLayerWeights {
    const __nv_bfloat16* input_layernorm = nullptr;
    const __nv_bfloat16* q_proj = nullptr;
    const __nv_bfloat16* k_proj = nullptr;
    const __nv_bfloat16* v_proj = nullptr;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    const __nv_bfloat16* o_proj = nullptr;
    int hidden_dim = 4096;
    int in_cols = 4096; // Prefix of normalized hidden; all other columns omitted.
    int o_rows = 4096;  // Prefix of residual hidden used by sliced outputs.
    float eps = 1e-6f;
};
struct FullAttnWorkspace { void* data = nullptr; std::size_t bytes = 0; };
// Views into workspace, valid until its next use. Null diagnostics is allowed.
struct FullAttnDiagnostics {
    const __nv_bfloat16* normalized = nullptr;
    const __nv_bfloat16* query_rope = nullptr;
    const __nv_bfloat16* key_rope = nullptr;
    const __nv_bfloat16* context = nullptr;
    const __nv_bfloat16* gated_context = nullptr;
};
std::size_t full_attn_workspace_bytes(int tokens, int hidden_dim = 4096);
// Attention branch plus residual only (no post-attention norm/MLP).
// Input, outputs, weights, cache and workspace must be disjoint; outputs [T,o_rows].
tp::host::Status full_attn_layer_forward(FullAttnWorkspace workspace,
    cublasHandle_t handle, const FullAttnLayerWeights& weights,
    const tp::abi::PositionPlan& positions, FullAttnKVCache cache,
    const __nv_bfloat16* input, __nv_bfloat16* output_projection,
    __nv_bfloat16* residual_output, int tokens, int past_len, cudaStream_t stream,
    FullAttnDiagnostics* diagnostics = nullptr);
}
