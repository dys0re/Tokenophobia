#include "cortex/ops/rope/rope_ops.hpp"
#include "core/device/numeric.cuh"
#include <cmath>

namespace tp::cortex::rope {
namespace {
__device__ float read(float x) { return x; }
__device__ float read(__nv_bfloat16 x) { return tp::device::to_fp32(x); }
__device__ void write(float* p, float x) { *p = x; }
__device__ void write(__nv_bfloat16* p, float x) { *p = tp::device::to_bf16(x); }
template<class T>
__global__ void rotate(const T* x, T* out, int heads, MropeConfig c, int rotary,
    const std::int32_t* pt, const std::int32_t* ph, const std::int32_t* pw) {
    const auto base = tp::device::index_64(blockIdx.x, c.head_dim);
    int token = blockIdx.x/heads, half = rotary/2;
    for (int p = threadIdx.x; p < half; p += blockDim.x) {
        int axis = 0;
        if (p%3 == 1 && p < c.sections[1]*3) axis = 1;
        if (p%3 == 2 && p < c.sections[2]*3) axis = 2;
        float inv = powf(c.theta, -2.f*p/rotary);
        float angle = static_cast<float>(axis == 0 ? pt[token] : (axis == 1 ? ph[token] : pw[token]))*inv;
        float cs = cosf(angle), sn = sinf(angle);
        float l = read(x[base+p]), r = read(x[base+p+half]);
        // Explicit roundings match NumPy's separate multiply/add operations.
        write(out+base+p, __fsub_rn(__fmul_rn(l,cs),__fmul_rn(r,sn)));
        write(out+base+p+half, __fadd_rn(__fmul_rn(r,cs),__fmul_rn(l,sn)));
    }
    for (int d = rotary+threadIdx.x; d < c.head_dim; d += blockDim.x) out[base+d] = x[base+d];
}
template<class T>
tp::host::Status launch(const T* x, T* out, int tokens, int heads,
    const tp::abi::PositionPlan& p, cudaStream_t stream, MropeConfig c) {
    if (!x || !out || tokens <= 0 || heads <= 0 || c.head_dim <= 0 ||
        !std::isfinite(c.partial_rotary_factor) || c.partial_rotary_factor <= 0 || c.partial_rotary_factor > 1 ||
        !std::isfinite(c.theta) || c.theta <= 0 || p.count < static_cast<unsigned>(tokens) ||
        !p.positions_t || !p.positions_h || !p.positions_w ||
        std::uint64_t(tokens)*heads > 2147483647ull)
        return {tp::host::StatusCode::kInvalidArgument, "invalid M-RoPE arguments"};
    int rotary = static_cast<int>(c.head_dim*c.partial_rotary_factor);
    if (!rotary || rotary%2 || c.sections[0] < 0 || c.sections[1] < 0 || c.sections[2] < 0 ||
        std::int64_t(c.sections[0])+c.sections[1]+c.sections[2] != rotary/2 ||
        (c.sections[1] && 1+3ll*(c.sections[1]-1) >= rotary/2) ||
        (c.sections[2] && 2+3ll*(c.sections[2]-1) >= rotary/2))
        return {tp::host::StatusCode::kInvalidArgument, "invalid M-RoPE sections"};
    rotate<<<tokens*heads,256,0,stream>>>(x,out,heads,c,rotary,
        reinterpret_cast<const std::int32_t*>(p.positions_t),
        reinterpret_cast<const std::int32_t*>(p.positions_h),
        reinterpret_cast<const std::int32_t*>(p.positions_w));
    return tp::host::Status::cuda(cudaGetLastError(), "M-RoPE");
}
}
tp::host::Status mrope_bf16(const __nv_bfloat16* x, __nv_bfloat16* out, int tokens,
    int heads, const tp::abi::PositionPlan& p, cudaStream_t stream, MropeConfig c) {
    return launch(x,out,tokens,heads,p,stream,c);
}
tp::host::Status mrope_fp32(const float* x, float* out, int tokens,
    int heads, const tp::abi::PositionPlan& p, cudaStream_t stream, MropeConfig c) {
    return launch(x,out,tokens,heads,p,stream,c);
}
}
