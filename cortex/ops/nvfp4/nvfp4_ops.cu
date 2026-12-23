#include "cortex/ops/nvfp4/nvfp4_ops.hpp"
#include "core/device/numeric.cuh"
#include <algorithm>

namespace tp::ops {
namespace {
using host::Status; using host::StatusCode;
bool valid(Nvfp4Weight w) { return w.packed && w.scales && w.scale_2 && w.n>0 && w.k>0 && w.k%16==0; }
__device__ float value(unsigned code, unsigned scale, float s2) {
    return device::decode_e2m1(code)*(e4m3_to_fp32(scale)*s2);
}
template<class T> __global__ void dequant(Nvfp4Weight w,T* out) {
    auto count=std::uint64_t(w.n)*w.k;
    for (auto i=std::uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=std::uint64_t(gridDim.x)*blockDim.x) {
        unsigned byte=w.packed[i/2], code=(i&1)?byte>>4:byte&15;
        float v=value(code,w.scales[i/16],*w.scale_2);
        if constexpr (std::is_same_v<T,float>) out[i]=v;
        else out[i]=__float2bfloat16_rn(v);
    }
}
// Each warp owns one output column and reuses packed weights over all M rows.
// uint32 packed loads + BF16x2 activation loads; FP32 FMA and warp reduction.
template<int M> __global__ void decode(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y) {
    int lane=threadIdx.x&31, warp=threadIdx.x/32, n=int(blockIdx.x)*4+warp;
    if (n>=w.n) return;
    float sums[M]{}; float s2=*w.scale_2;
    for (int k=lane*8;k<w.k;k+=32*8) {
        auto packed=*reinterpret_cast<const std::uint32_t*>(w.packed+std::uint64_t(n)*w.k/2+k/2);
        float scale=e4m3_to_fp32(w.scales[std::uint64_t(n)*(w.k/16)+k/16])*s2;
#pragma unroll
        for (int pair=0;pair<4;++pair) {
            unsigned codes=(packed>>(pair*8))&255;
            float lo=device::decode_e2m1(codes&15)*scale;
            float hi=device::decode_e2m1(codes>>4)*scale;
#pragma unroll
            for (int row=0;row<M;++row) {
                float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x+std::uint64_t(row)*w.k+k+pair*2));
                sums[row]=fmaf(a.x,lo,sums[row]); sums[row]=fmaf(a.y,hi,sums[row]);
            }
        }
    }
#pragma unroll
    for (int row=0;row<M;++row) {
        for (int offset=16;offset;offset/=2) sums[row]+=__shfl_down_sync(0xffffffff,sums[row],offset);
        if (lane==0) y[std::uint64_t(row)*w.n+n]=__float2bfloat16_rn(sums[row]);
    }
}
Nvfp4Weight slice(Nvfp4Weight w,int start,int count) {
    return {w.packed+std::uint64_t(start)*w.k/2,w.scales+std::uint64_t(start)*w.k/16,w.scale_2,count,w.k};
}
}
Status nvfp4_dequant(Nvfp4Weight w,void* out,abi::DType dtype,cudaStream_t stream) {
    if (!valid(w) || !out || (dtype!=abi::DType::FP32 && dtype!=abi::DType::BF16))
        return {StatusCode::kInvalidArgument,"invalid NVFP4 dequant arguments"};
    unsigned blocks=static_cast<unsigned>(std::min<std::uint64_t>((std::uint64_t(w.n)*w.k+255)/256,65535));
    if (dtype==abi::DType::FP32) dequant<<<blocks,256,0,stream>>>(w,static_cast<float*>(out));
    else dequant<<<blocks,256,0,stream>>>(w,static_cast<__nv_bfloat16*>(out));
    return Status::cuda(cudaGetLastError(),"NVFP4 dequant");
}
Status nvfp4_gemv_decode(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,int m,cudaStream_t stream) {
    if (!valid(w) || !x || !y || m<1 || m>8 ||
        (reinterpret_cast<std::uintptr_t>(w.packed)&3) || (reinterpret_cast<std::uintptr_t>(x)&3))
        return {StatusCode::kInvalidArgument,"invalid W4A16 decode arguments/alignment"};
#define TP_DECODE(M) case M: decode<M><<<(w.n+3)/4,128,0,stream>>>(w,x,y); break
    switch(m) { TP_DECODE(1); TP_DECODE(2); TP_DECODE(3); TP_DECODE(4); TP_DECODE(5); TP_DECODE(6); TP_DECODE(7); TP_DECODE(8); }
#undef TP_DECODE
    return Status::cuda(cudaGetLastError(),"W4A16 decode");
}
Status Nvfp4PrefillPlan::prepare(const abi::DeviceSpec& spec,const abi::TargetProfile& profile,Nvfp4Weight w,
                                int m,const __nv_bfloat16* x,__nv_bfloat16* y,void* workspace,std::size_t bytes,
                                int tile_rows,cudaStream_t stream) {
    if (tile_ || !valid(w) || m<=0 || !x || !y || !workspace || bytes>profile.workspace_bytes ||
        tile_rows<=0 || tile_rows%128 || (reinterpret_cast<std::uintptr_t>(workspace)&255))
        return {StatusCode::kInvalidArgument,"invalid prefill preparation"};
    tile_rows=std::min(tile_rows,w.n);
    std::size_t tile_bytes=abi::align_up_u64(std::uint64_t(tile_rows)*w.k*2);
    if (!tile_bytes || tile_bytes>bytes) return {StatusCode::kInsufficientMemory,"prefill BF16 tile exceeds workspace"};
    tile_=static_cast<__nv_bfloat16*>(workspace); m_=m; n_=w.n; k_=w.k; tile_rows_=tile_rows;
    auto* blas_workspace=static_cast<char*>(workspace)+tile_bytes;
    auto status=nvfp4_dequant(slice(w,0,tile_rows),tile_,abi::DType::BF16,stream); if (!status) return status;
    status=main_.prepare(spec,profile,{m,tile_rows,k_,k_,k_,n_,false},x,tile_,y,
                         blas_workspace,bytes-tile_bytes,stream); if (!status) return status;
    int tail=n_%tile_rows;
    if (tail) {
        int start=n_-tail;
        status=nvfp4_dequant(slice(w,start,tail),tile_,abi::DType::BF16,stream); if (!status) return status;
        status=tail_.prepare(spec,profile,{m,tail,k_,k_,k_,n_,false},x,tile_,y+start,
                             blas_workspace,bytes-tile_bytes,stream); if (!status) return status;
    }
    ready_=true;
    status=run(w,x,y,stream); if (!status) return status;
    return Status::cuda(cudaStreamSynchronize(stream),"prefill all-tile warmup");
}
Status Nvfp4PrefillPlan::run(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,cudaStream_t stream) const {
    if (!ready_ || !valid(w) || w.n!=n_ || w.k!=k_ || !x || !y)
        return {StatusCode::kInvalidPlan,"prefill shape mismatch/unprepared"};
    for (int start=0;start<n_;start+=tile_rows_) {
        int count=std::min(tile_rows_,n_-start);
        auto status=nvfp4_dequant(slice(w,start,count),tile_,abi::DType::BF16,stream); if (!status) return status;
        status=(count==tile_rows_?main_:tail_).run(x,tile_,y+start,stream); if (!status) return status;
    }
    return {};
}
Status nvfp4_gemm_prefill(const Nvfp4PrefillPlan& p,Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,cudaStream_t s) {
    return p.run(w,x,y,s);
}
}
