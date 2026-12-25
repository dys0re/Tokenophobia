#pragma once
#include "cortex/trunk/checkpoint_loader.hpp"
#include "core/abi/state.hpp"
#include "cortex/tape/fp8_tape.hpp"
#include <cublas_v2.h>
#include <memory>
#include <vector>

namespace tp::cortex::trunk {
// Cache adapter appends K/V at past and writes causal attention context.
// Implementations must allocate nothing and must not advance the host cursor.
// The function-pointer boundary is once per attention layer, never per element.
struct AttentionContext {
    abi::DeviceSpec device{};
    tape::TapeAttentionWorkspace workspace{};
};
using KVAttention = host::Status (*)(const abi::TapeView&, unsigned layer,
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* context, int tokens, int past, const AttentionContext&, cudaStream_t);
inline constexpr std::uint32_t kContiguousBf16Tape = 0x42463136;
// Layout: [8,capacity,4,256], strides in bytes, not the FP8 Tape layout.
host::Status contiguous_bf16_attention(const abi::TapeView&, unsigned layer,
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
    __nv_bfloat16*, int tokens, int past, const AttentionContext&, cudaStream_t);
// Native FP8 tape adapter: append then causal split-KV attention.
host::Status fp8_tape_attention(const abi::TapeView&, unsigned layer,
    const __nv_bfloat16*, const __nv_bfloat16*, const __nv_bfloat16*,
    __nv_bfloat16*, int tokens, int past, const AttentionContext&, cudaStream_t);
class CortexTrunk {
public:
    CortexTrunk() = default;
    ~CortexTrunk();
    CortexTrunk(const CortexTrunk&) = delete;
    CortexTrunk& operator=(const CortexTrunk&) = delete;
    // Own one static workspace; weights and all state are externally owned.
    void initialize(const TrunkWeights&, int max_seq_len,
                    KVAttention adapter = contiguous_bf16_attention);
    void free() noexcept;
    std::size_t workspace_bytes() const { return workspace_bytes_; }
    // Exactly one of IDs/embeddings must be nonnull. Disjoint BF16 output [T,4096].
    // Positions are device i32; Frontier points at [24,32,128,128] FP32 S,
    // [24,3,8192] BF16 tails and [4096] BF16 last_hidden. Banks are selected by
    // the caller's addresses. On enqueue success only tape_pos is advanced;
    // stream completion is the caller's responsibility before state reuse.
    host::Status forward(const std::uint32_t* ids, const __nv_bfloat16* embeddings,
        int tokens, const abi::PositionPlan&, const abi::TapeView&,
        abi::FrontierView&, __nv_bfloat16* output, cudaStream_t = nullptr);
    // Install the fixed stream and workspace before beginning decode capture.
    host::Status prepare_forward_stream(cudaStream_t);
    // Capture or enqueue one FP8 decode at a device-selected position. The
    // caller owns the cursor and keeps the captured addresses and stream fixed.
    // control supplies tape_pos < tape capacity, reserved[0] as the token ID,
    // and reserved[1] as the signed RoPE position delta.
    host::Status forward_decode1_indirect(const abi::DeviceStepControlBlock*,
        const abi::TapeView&, const abi::FrontierView&, __nv_bfloat16* output, cudaStream_t);
private:
    host::Status forward_impl(const std::uint32_t* ids, const __nv_bfloat16* embeddings,
        int tokens, const abi::PositionPlan&, const abi::TapeView&,
        const abi::FrontierView&, __nv_bfloat16* output, const abi::DeviceStepControlBlock*,
        cudaStream_t);
    struct PrefillBucket {
        int rows{};
        ops::Nvfp4PrefillPlan qkv, square, expand, down;
    };
    std::vector<std::unique_ptr<PrefillBucket>> buckets_;
    TrunkWeights weights_{};
    void* workspace_{};
    std::size_t workspace_bytes_{};
    int max_seq_len_{};
    cublasHandle_t blas_{};
    KVAttention attention_{};
    AttentionContext attention_context_{};
};
}
