#pragma once
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <cstdint>
namespace tp::cortex::trunk {
// Invalid IDs produce a zero row, never an out-of-bounds read. IDs are device u32.
host::Status embedding_lookup_bf16(const __nv_bfloat16* table,
    const std::uint32_t* ids, __nv_bfloat16* output, int tokens,
    cudaStream_t stream = nullptr);
}
