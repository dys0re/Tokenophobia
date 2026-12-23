#pragma once
#include "cortex/ops/bf16/bf16_gemm.hpp"
#include "core/abi/readout.hpp"

namespace tp::motor {
struct HeadResult { std::uint32_t best_compact_idx, token_id; float best_logit; };
struct CompactLexiconHead {
    const __nv_bfloat16* weights{}; // row-major [vocab,hidden]
    const std::uint32_t* token_ids{};
    int vocab{}, hidden{};
};
// Scratch contains M * ceil(vocab/4) tile-local HeadResults, not a logits matrix.
std::size_t compact_head_workspace_bytes(int m,int vocab);
// legal_mask is one shared ceil(vocab/32) bitset. Empty legal set returns
// {kInvalidToken,kInvalidToken,-inf}. Ties prefer the lowest compact index.
// full_logits, when present, is FP32 [M,vocab], including -inf at masked entries.
host::Status compact_head(CompactLexiconHead, const __nv_bfloat16* x, int m,
                          const std::uint32_t* legal_mask, HeadResult* output,
                          void* workspace, std::size_t bytes, float* full_logits=nullptr,
                          cudaStream_t = nullptr);
// Full vocabulary logits come from a startup-prepared FP32-output BF16 GEMM.
// Restricted mode scans compact IDs; mask uses compact indices. Unrestricted
// mode scans all vocab entries. Result index follows the selected index space.
host::Status full_head_argmax(const float* logits,int m,int vocab,
                              const std::uint32_t* compact_ids,int compact_vocab,
                              const std::uint32_t* legal_mask,HeadResult*,cudaStream_t = nullptr);
host::Status full_lm_head(const ops::Bf16GemmPlan&,const __nv_bfloat16* x,
                          const __nv_bfloat16* weights,float* logits,
                          const std::uint32_t* compact_ids,int compact_vocab,
                          const std::uint32_t* legal_mask,HeadResult*,cudaStream_t = nullptr);
}
