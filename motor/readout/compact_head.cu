#include "motor/readout/compact_head.hpp"
#include <cstdint>
#include <math_constants.h>

namespace tp::motor {
namespace {
__device__ HeadResult empty() { return {abi::kInvalidToken,abi::kInvalidToken,-CUDART_INF_F}; }
__device__ HeadResult better(HeadResult a,HeadResult b) {
    return (b.best_logit>a.best_logit || (b.best_logit==a.best_logit && b.best_compact_idx<a.best_compact_idx))?b:a;
}
template<int M> __global__ void tiles(CompactLexiconHead h,const __nv_bfloat16* x,const std::uint32_t* mask,
                                     HeadResult* scratch,float* logits) {
    int lane=threadIdx.x&31, warp=threadIdx.x/32, v=int(blockIdx.x)*4+warp;
    bool legal=v<h.vocab && (!mask || ((mask[v/32]>>(v%32))&1));
    float sum[M]{};
    if (legal) {
        // BF16x2 vector loads. Each weight is read once and reused across M rows.
        for (int k=lane*2;k<h.hidden;k+=64) {
            float2 w=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h.weights+std::uint64_t(v)*h.hidden+k));
#pragma unroll
            for (int row=0;row<M;++row) {
                float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x+std::uint64_t(row)*h.hidden+k));
                sum[row]=fmaf(a.x,w.x,sum[row]); sum[row]=fmaf(a.y,w.y,sum[row]);
            }
        }
    }
    __shared__ HeadResult local[M*4];
#pragma unroll
    for (int row=0;row<M;++row) {
        for (int offset=16;offset;offset/=2) sum[row]+=__shfl_down_sync(0xffffffff,sum[row],offset);
        if (lane==0) {
            HeadResult r=empty();
            if (legal && !isnan(sum[row])) r={static_cast<std::uint32_t>(v),h.token_ids?h.token_ids[v]:static_cast<std::uint32_t>(v),sum[row]};
            local[row*4+warp]=r;
            // Preserve raw legal logits so downstream per-row masks can
            // distinguish NaN (ignored) from an actual negative infinity.
            if (logits && v<h.vocab) logits[std::uint64_t(row)*h.vocab+v]=legal?sum[row]:-CUDART_INF_F;
        }
    }
    __syncthreads();
    if (threadIdx.x<M) {
        HeadResult r=empty();
        for (int i=0;i<4;++i) r=better(r,local[threadIdx.x*4+i]);
        scratch[std::uint64_t(threadIdx.x)*gridDim.x+blockIdx.x]=r;
    }
}
__device__ HeadResult warp_best(HeadResult r) {
    for (int offset=16;offset;offset/=2) {
        HeadResult b{__shfl_down_sync(0xffffffff,r.best_compact_idx,offset),
                     __shfl_down_sync(0xffffffff,r.token_id,offset),__shfl_down_sync(0xffffffff,r.best_logit,offset)};
        r=better(r,b);
    }
    return r;
}
__global__ void finish(const HeadResult* scratch,int count,HeadResult* out) {
    HeadResult r=empty();
    for (int i=threadIdx.x;i<count;i+=blockDim.x) r=better(r,scratch[std::uint64_t(blockIdx.x)*count+i]);
    r=warp_best(r);
    __shared__ HeadResult warps[4];
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=r;
    __syncthreads();
    if (threadIdx.x<32) {
        r=threadIdx.x<4?warps[threadIdx.x]:empty(); r=warp_best(r);
        if (threadIdx.x==0) out[blockIdx.x]=r;
    }
}
__global__ void argmax(const float* logits,int vocab,const std::uint32_t* ids,int count,
                       const std::uint32_t* mask,HeadResult* out) {
    HeadResult r=empty();
    for (int i=threadIdx.x;i<count;i+=blockDim.x) {
        if (mask && !((mask[i/32]>>(i%32))&1)) continue;
        unsigned token=ids?ids[i]:static_cast<unsigned>(i);
        if (token>=static_cast<unsigned>(vocab)) continue;
        float v=logits[std::uint64_t(blockIdx.x)*vocab+token];
        if (!isnan(v)) r=better(r,{static_cast<unsigned>(i),token,v});
    }
    r=warp_best(r);
    __shared__ HeadResult warps[4];
    if ((threadIdx.x&31)==0) warps[threadIdx.x/32]=r;
    __syncthreads();
    if (threadIdx.x<32) {
        r=threadIdx.x<4?warps[threadIdx.x]:empty(); r=warp_best(r);
        if (threadIdx.x==0) out[blockIdx.x]=r;
    }
}
}
std::size_t compact_head_workspace_bytes(int m,int vocab) {
    return m>0 && vocab>0?std::size_t(m)*((std::size_t(vocab)+3)/4)*sizeof(HeadResult):0;
}
host::Status compact_head(CompactLexiconHead h,const __nv_bfloat16* x,int m,const std::uint32_t* mask,
                          HeadResult* output,void* workspace,std::size_t bytes,float* logits,cudaStream_t stream) {
    if (!h.weights || !x || !output || !workspace || h.vocab<=0 || h.hidden<=0 || h.hidden%2 || m<1 || m>16 ||
        bytes<compact_head_workspace_bytes(m,h.vocab) ||
        (reinterpret_cast<std::uintptr_t>(h.weights)&3) || (reinterpret_cast<std::uintptr_t>(x)&3) ||
        (reinterpret_cast<std::uintptr_t>(workspace)%alignof(HeadResult)))
        return {host::StatusCode::kInvalidArgument,"invalid compact head arguments/workspace/alignment"};
    auto* scratch=static_cast<HeadResult*>(workspace);
#define TP_HEAD(M) case M: tiles<M><<<(h.vocab+3)/4,128,0,stream>>>(h,x,mask,scratch,logits); break
    switch(m) { TP_HEAD(1); TP_HEAD(2); TP_HEAD(3); TP_HEAD(4); TP_HEAD(5); TP_HEAD(6); TP_HEAD(7); TP_HEAD(8);
                TP_HEAD(9); TP_HEAD(10); TP_HEAD(11); TP_HEAD(12); TP_HEAD(13); TP_HEAD(14); TP_HEAD(15); TP_HEAD(16); }
#undef TP_HEAD
    auto status=host::Status::cuda(cudaGetLastError(),"compact tile logits/argmax"); if (!status) return status;
    finish<<<m,128,0,stream>>>(scratch,(h.vocab+3)/4,output);
    return host::Status::cuda(cudaGetLastError(),"compact final argmax");
}
host::Status full_head_argmax(const float* logits,int m,int vocab,const std::uint32_t* ids,int count,
                              const std::uint32_t* mask,HeadResult* output,cudaStream_t stream) {
    if (!logits || !output || m<=0 || vocab<=0 || (ids && count<=0))
        return {host::StatusCode::kInvalidArgument,"invalid full head argmax arguments"};
    argmax<<<m,128,0,stream>>>(logits,vocab,ids,ids?count:vocab,mask,output);
    return host::Status::cuda(cudaGetLastError(),"full head argmax");
}
host::Status full_lm_head(const ops::Bf16GemmPlan& plan,const __nv_bfloat16* x,const __nv_bfloat16* w,float* logits,
                          const std::uint32_t* ids,int count,const std::uint32_t* mask,HeadResult* output,cudaStream_t stream) {
    if (!plan.shape().fp32_output) return {host::StatusCode::kInvalidArgument,"full head requires FP32 logits"};
    auto status=plan.run(x,w,logits,stream); if (!status) return status;
    return full_head_argmax(logits,plan.shape().m,plan.shape().n,ids,count,mask,output,stream);
}
}
