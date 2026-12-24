#pragma once
#include "cortex/delta/delta_journal.hpp"
namespace tp::cortex::delta {
enum class KVType : unsigned { FP32=4, BF16=2 };
// branch_kv is SoA [K/V][slot][layer][kv_head][dim]. Tape uses
// separate K/V arrays [token][layer][kv_head][dim]. Q/output: [layer][q_head][dim].
struct BranchKVOverlay {
    tp::abi::DeltaJournalView journal;
    unsigned layers=kFullAttnLayers, q_heads=kQHeads, kv_heads=kKvHeads, dim=kAttnHeadDim;
    KVType type=KVType::FP32;
    __host__ __device__ std::size_t token_elements() const { return std::size_t(layers)*kv_heads*dim; }
    std::size_t bytes() const { return 2*journal.capacity*token_elements()*unsigned(type); }
};
struct CommittedKV { void* keys; void* values; unsigned capacity, length; };
// All calls are stream ordered; nodes/slots must already be initialized.
cudaError_t write_branch_kv(BranchKVOverlay overlay,unsigned node,const void* k,const void* v,cudaStream_t stream=nullptr);
cudaError_t branch_attention(BranchKVOverlay overlay,CommittedKV tape,unsigned node,
                              const float* q,float* out,float scale,cudaStream_t stream=nullptr);
// accepted_len is explicit and verified against leaf depth on device.
cudaError_t commit_branch_kv(BranchKVOverlay overlay,CommittedKV tape,unsigned leaf,
                             unsigned accepted_len,cudaStream_t stream=nullptr);
// conv_input: [slot][channels]; tail: [3][channels], oldest first;
// weights: [channels][4], optional SiLU. Input and weights are FP32.
cudaError_t write_conv_input(tp::abi::DeltaJournalView journal,unsigned node,const float* x,
                             unsigned channels,cudaStream_t stream=nullptr);
cudaError_t causal_conv1d_branch_step(tp::abi::DeltaJournalView journal,unsigned node,
                                     const float* canonical_tail,const float* weights,float* out,
                                     unsigned channels,bool silu=false,cudaStream_t stream=nullptr);
cudaError_t commit_conv_tail(tp::abi::DeltaJournalView journal,unsigned leaf,float* canonical_tail,
                             unsigned channels,cudaStream_t stream=nullptr);
}
