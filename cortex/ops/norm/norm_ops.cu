#include "cortex/ops/norm/norm_ops.hpp"
#include "core/device/primitives.cuh"
#include <cmath>

namespace tp::cortex::norm {
namespace {
__global__ void norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w,
    const __nv_bfloat16* z, __nv_bfloat16* out, int dim, float eps, float offset) {
    const auto base = tp::device::index_64(blockIdx.x, dim);
    float sum = 0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = tp::device::to_fp32(x[base+d]);
        sum += v*v;
    }
    float inv = rsqrtf(tp::device::block_reduce_sum(sum)/dim + eps);
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = tp::device::to_fp32(x[base+d])*inv*(offset+tp::device::to_fp32(w[d]));
        if (z) {
            float g = tp::device::to_fp32(z[base+d]);
            v *= g*tp::device::sigmoid(g);
        }
        out[base+d] = tp::device::to_bf16(v);
    }
}
constexpr int residual_dim=4096, residual_threads=256;
__global__ void residual_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* delta,
    const __nv_bfloat16* w, __nv_bfloat16* out_sum, __nv_bfloat16* out_norm) {
    const auto base=tp::device::index_64(blockIdx.x,residual_dim);
    float values[residual_dim/residual_threads], sum=0;
    #pragma unroll
    for (int i=0;i<residual_dim/residual_threads;++i) {
        const auto d=threadIdx.x+i*residual_threads;
        const auto rounded=tp::device::to_bf16(tp::device::to_fp32(x[base+d])+
                                               tp::device::to_fp32(delta[base+d]));
        out_sum[base+d]=rounded;
        const float v=tp::device::to_fp32(rounded);
        values[i]=v;
        sum+=v*v;
    }
    const float inv=rsqrtf(tp::device::block_reduce_sum(sum)/residual_dim+1e-6f);
    #pragma unroll
    for (int i=0;i<residual_dim/residual_threads;++i) {
        const auto d=threadIdx.x+i*residual_threads;
        out_norm[base+d]=tp::device::to_bf16(values[i]*inv*(1.f+tp::device::to_fp32(w[d])));
    }
}
__global__ void swiglu_kernel(const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* out, std::size_t count) {
    for (std::size_t i = tp::device::index_64(blockIdx.x, blockDim.x, threadIdx.x);
         i < count; i += std::size_t(gridDim.x)*blockDim.x) {
        float g = tp::device::to_fp32(gate[i]);
        out[i] = tp::device::to_bf16(g*tp::device::sigmoid(g)*tp::device::to_fp32(up[i]));
    }
}
tp::host::Status launch(const __nv_bfloat16* x, const __nv_bfloat16* w,
    const __nv_bfloat16* z, __nv_bfloat16* out, int rows, int dim,
    float eps, float offset, cudaStream_t stream) {
    if (!x || !w || !out || rows <= 0 || dim <= 0 || !std::isfinite(eps) || eps <= 0)
        return {tp::host::StatusCode::kInvalidArgument, "invalid RMSNorm arguments"};
    norm_kernel<<<rows, 256, 0, stream>>>(x,w,z,out,dim,eps,offset);
    return tp::host::Status::cuda(cudaGetLastError(), "RMSNorm");
}
}
tp::host::Status rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* out, int rows, int dim, float eps, NormWeightMode mode, cudaStream_t stream) {
    if (mode != NormWeightMode::WeightOffsetPlusOne && mode != NormWeightMode::DirectWeight)
        return {tp::host::StatusCode::kInvalidArgument, "invalid norm weight mode"};
    return launch(x,w,nullptr,out,rows,dim,eps,mode == NormWeightMode::WeightOffsetPlusOne ? 1.f : 0.f,stream);
}
tp::host::Status rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
    __nv_bfloat16* out, int rows, int dim, const tp::abi::NormContract& c, cudaStream_t stream) {
    if (c.kind != tp::abi::NormKind::RMSNorm || (c.weight_offset != 0.f && c.weight_offset != 1.f))
        return {tp::host::StatusCode::kInvalidArgument, "invalid RMSNorm contract"};
    return launch(x,w,nullptr,out,rows,dim,c.epsilon,c.weight_offset,stream);
}
tp::host::Status residual_add_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* delta,
    const __nv_bfloat16* w, __nv_bfloat16* out_sum, __nv_bfloat16* out_norm,
    int rows, cudaStream_t stream) {
    if (!x || !delta || !w || !out_sum || !out_norm || rows<=0)
        return {tp::host::StatusCode::kInvalidArgument, "invalid residual RMSNorm arguments"};
    residual_norm_kernel<<<rows,residual_threads,0,stream>>>(x,delta,w,out_sum,out_norm);
    return tp::host::Status::cuda(cudaGetLastError(), "residual RMSNorm");
}
tp::host::Status gated_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
    const __nv_bfloat16* z, __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream) {
    if (!z) return {tp::host::StatusCode::kInvalidArgument, "null RMSNorm gate"};
    return launch(x,w,z,out,rows,dim,eps,0.f,stream);
}
tp::host::Status swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up,
    __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
    if (!gate || !up || !out || !count)
        return {tp::host::StatusCode::kInvalidArgument, "invalid SwiGLU arguments"};
    unsigned blocks = static_cast<unsigned>(count/256 + (count%256 != 0));
    if (count/256 >= 65535) blocks = 65535;
    swiglu_kernel<<<blocks,256,0,stream>>>(gate,up,out,count);
    return tp::host::Status::cuda(cudaGetLastError(), "SwiGLU");
}
}
