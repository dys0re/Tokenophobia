#pragma once
#include "core/abi/state.hpp"
#include "core/host/status.hpp"
#include <cuda_bf16.h>

namespace tp::cortex::rope {
struct MropeConfig {
    int head_dim = 256;
    int sections[3] = {11,11,10};
    float partial_rotary_factor = .25f;
    float theta = 10000000.f;
};
// In-place supported. Positions are device int32 arrays, indexed by local token.
tp::host::Status mrope_bf16(const __nv_bfloat16* x, __nv_bfloat16* out,
    int tokens, int heads, const tp::abi::PositionPlan& positions, cudaStream_t stream,
    MropeConfig config = {});
tp::host::Status mrope_fp32(const float* x, float* out,
    int tokens, int heads, const tp::abi::PositionPlan& positions, cudaStream_t stream,
    MropeConfig config = {});
}
