#pragma once
#include "core/abi/control.hpp"
#include "core/abi/state.hpp"
#include "core/abi/device_spec.hpp"
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>

namespace tp::cortex::tape {
// layout=0: contiguous [layer, head, token, dimension]; strides are bytes.
abi::TapeView make_tape_view(void* keys, void* values, void* key_scales,
                            void* value_scales, std::uint32_t capacity);
host::Status validate_tape_view(const abi::TapeView& tape);
// Inputs must be finite, with max(abs(input))/448 <= 65504 (oracle domain).
#define TP_TAPE_IO_DECL(name, type) \
host::Status name(const abi::TapeView&, std::uint32_t layer, std::uint32_t start, \
                  std::uint32_t count, type* k, type* v, cudaStream_t stream)
TP_TAPE_IO_DECL(tape_append_kv_bf16, const __nv_bfloat16);
TP_TAPE_IO_DECL(tape_append_kv_fp32, const float);
TP_TAPE_IO_DECL(tape_read_kv_bf16, __nv_bfloat16);
TP_TAPE_IO_DECL(tape_read_kv_fp32, float);
#undef TP_TAPE_IO_DECL
struct TapeAttentionWorkspace {
    void* data;
    std::size_t bytes;
    std::uint32_t wide_from=2048;
};
// Startup only. Borrows the projection scratch and zero query buffer.
host::Status tune_prefill(TapeAttentionWorkspace&, void* scratch, std::size_t bytes,
                          const __nv_bfloat16* q, __nv_bfloat16* out, std::uint32_t rows);
// Returns zero for invalid dimensions/device. Maxima must bound subsequent calls;
// allocation must be float aligned. No launch function allocates or synchronizes.
std::size_t tape_gqa_workspace_bytes(const abi::DeviceSpec&, std::uint32_t max_q_len,
                                    std::uint32_t max_context_len);
// Query and output layout is [q_len,16,256]. Query row i can attend through
// position q_start_pos+i. Prefill uses CTA-local tiles; decode uses the supplied
// workspace for split reductions when needed.
host::Status tape_gqa_attention_bf16(const abi::TapeView&, const abi::DeviceSpec&,
    TapeAttentionWorkspace, std::uint32_t layer, const __nv_bfloat16* q,
    __nv_bfloat16* out, std::uint32_t q_len, std::uint32_t q_start_pos,
    std::uint32_t context_len, cudaStream_t stream);
// Appends and attends at the device cursor. The caller must stage tape_pos < capacity.
host::Status tape_gqa_decode1_indirect_bf16(const abi::TapeView&, const abi::DeviceSpec&,
    const TapeAttentionWorkspace&, unsigned layer, const __nv_bfloat16* q,
    const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* out,
    const abi::DeviceStepControlBlock* control, cudaStream_t stream);
}
