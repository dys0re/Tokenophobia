#include "cortex/ops/nvfp4/nvfp4_ops.hpp"
#include <mma.h>
#include <cstring>
#include <type_traits>
#include <algorithm>

namespace tp::ops {
namespace {
using host::Status; using host::StatusCode;
bool valid(Nvfp4Weight w) { return w.packed && w.scales && w.scale_2 && w.n>0 && w.k>0 && w.k%16==0; }
bool aligned(const void* p, unsigned bytes) {
    return (reinterpret_cast<std::uintptr_t>(p) & (bytes-1))==0;
}
__device__ __forceinline__ unsigned bf16_pair(float lo,float hi) {
    const __nv_bfloat162 pair=__floats2bfloat162_rn(lo,hi);
    unsigned bits;
    memcpy(&bits,&pair,sizeof(bits));
    return bits;
}
__device__ __forceinline__ float2 bf16_to_float2(unsigned pair) {
    return make_float2(__uint_as_float(pair<<16),__uint_as_float(pair&0xffff0000u));
}
// Convert four nibbles to two BF16 pairs. PRMT looks up the two bytes of
// each magnitude independently. The signs stay in registers throughout.
__device__ __forceinline__ uint2 e2m1_bf16_quad(unsigned codes,__nv_bfloat162 scale) {
    const unsigned selector=codes&0x7777u;
    const unsigned lo=__byte_perm(0xc0800000u,0xc0804000u,selector);
    const unsigned hi=__byte_perm(0x3f3f3f00u,0x40404040u,selector);
    const unsigned sign0=((codes&0x8u)<<12)|((codes&0x80u)<<24);
    const unsigned sign1=((codes&0x800u)<<4)|((codes&0x8000u)<<16);
    const auto scaled=[scale](unsigned bits) {
        __nv_bfloat162 value;
        memcpy(&value,&bits,sizeof(bits));
        value=__hmul2(value,scale);
        memcpy(&bits,&value,sizeof(bits));
        return bits;
    };
    return make_uint2(scaled(__byte_perm(lo,hi,0x5140)|sign0),scaled(__byte_perm(lo,hi,0x7362)|sign1));
}

template<bool Vector> __device__ __forceinline__ uint2 load_group(const std::uint8_t* p) {
    if constexpr (Vector) {
        return *reinterpret_cast<const uint2*>(p);
    } else {
        uint2 packed{};
#pragma unroll
        for (int i=0;i<4;++i) {
            packed.x |= unsigned(p[i]) << (8*i);
            packed.y |= unsigned(p[i+4]) << (8*i);
        }
        return packed;
    }
}

template<class T, bool PackedAligned, bool OutputAligned>
__global__ void dequant(Nvfp4Weight w,char* out) {
    const auto groups=std::uint64_t(w.n)*(w.k/16);
    const float s2=*w.scale_2;
    for (auto i=std::uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<groups;
         i+=std::uint64_t(gridDim.x)*blockDim.x) {
        const float scale=e4m3_to_fp32(w.scales[i])*s2;
        const uint2 packed=load_group<PackedAligned>(w.packed+i*8);
#pragma unroll
        for (int half=0;half<2;++half) {
            const unsigned codes=half ? packed.y : packed.x;
            if constexpr (std::is_same_v<T,float>) {
#pragma unroll
                for (int quad=0;quad<2;++quad) {
                    const unsigned c=codes>>(16*quad);
                    const float4 values=make_float4(e2m1_to_fp32(c)*scale,e2m1_to_fp32(c>>4)*scale,
                                                     e2m1_to_fp32(c>>8)*scale,e2m1_to_fp32(c>>12)*scale);
                    auto* dst=out+(i*16+half*8+quad*4)*sizeof(T);
                    if constexpr (OutputAligned) *reinterpret_cast<float4*>(dst)=values;
                    else memcpy(dst,&values,sizeof(values));
                }
            } else {
                auto* dst=out+(i*16+half*8)*sizeof(T);
                // PRMT maps four E2M1 magnitudes to twice their value.
                // Keep the final multiply in FP32 to avoid rounding the scale.
                const auto quad=[&](unsigned c) {
                    const unsigned twice=__byte_perm(0x03020100,0x0c080604,c&0x7777);
                    const auto value=[&](int j) {
                        float magnitude=float((twice>>(8*j))&255)*0.5f;
                        return __uint_as_float(__float_as_uint(magnitude) | (((c>>(4*j))&8)<<28))*scale;
                    };
                    return make_uint2(bf16_pair(value(0),value(1)),bf16_pair(value(2),value(3)));
                };
                const auto low=quad(codes), high=quad(codes>>16);
                const uint4 values=make_uint4(low.x,low.y,high.x,high.y);
                if constexpr (OutputAligned) *reinterpret_cast<uint4*>(dst)=values;
                else memcpy(dst,&values,sizeof(values));
            }
        }
    }
}

template<bool Vector>
__device__ __forceinline__ uint4 load_activation(const __nv_bfloat16* p) {
    if constexpr (Vector) {
        return *reinterpret_cast<const uint4*>(p);
    } else {
        const auto pair=[&](int i) { return unsigned(__bfloat16_as_ushort(p[i])) |
                                           (unsigned(__bfloat16_as_ushort(p[i+1]))<<16); };
        return make_uint4(pair(0),pair(2),pair(4),pair(6));
    }
}

template<class T>
void launch_dequant(Nvfp4Weight w,char* out,unsigned blocks,cudaStream_t stream) {
    if (aligned(w.packed,8)) {
        if (aligned(out,16)) dequant<T,true,true><<<blocks,128,0,stream>>>(w,out);
        else dequant<T,true,false><<<blocks,128,0,stream>>>(w,out);
    } else {
        if (aligned(out,16)) dequant<T,false,true><<<blocks,128,0,stream>>>(w,out);
        else dequant<T,false,false><<<blocks,128,0,stream>>>(w,out);
    }
}

// Four output channels share an activation tile. Each lane handles one
// 16-weight group and keeps independent partial sums for the two packed words.
template<int K, bool Aligned>
__global__ void decode_one(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y) {
    constexpr int groups_per_tile=128;
    __shared__ alignas(16) __nv_bfloat16 activation[groups_per_tile*16];
    const int groups=(K ? K : w.k)/16;
    const int lane=threadIdx.x%32, n=int(blockIdx.x)*4+threadIdx.x/32;
    const float s2=*w.scale_2;
    float sum0=0, sum1=0;
    for (int tile=0;tile<groups;tile+=groups_per_tile) {
        const int group_to_copy=tile+threadIdx.x;
        if (group_to_copy<groups) {
            const auto* src=x+group_to_copy*16;
            auto* dst=reinterpret_cast<uint4*>(activation)+2*threadIdx.x;
            dst[0]=load_activation<Aligned>(src);
            dst[1]=load_activation<Aligned>(src+8);
        }
        __syncthreads();
        if (n<w.n) {
#pragma unroll
            for (int step=0;step<groups_per_tile;step+=32) {
                const int group=tile+step+lane;
                if (K || group<groups) {
                    const auto i=std::uint64_t(n)*groups+group;
                    const uint2 packed=load_group<Aligned>(w.packed+i*8);
                    const float scale=e4m3_to_fp32(w.scales[i])*s2;
                    const auto* a=reinterpret_cast<const uint4*>(activation)+2*(step+lane);
                    const uint4 x0=a[0], x1=a[1];
                    const auto dot=[](uint4 act,unsigned codes) {
                        const float2 a0=bf16_to_float2(act.x);
                        const float2 a1=bf16_to_float2(act.y);
                        const float2 a2=bf16_to_float2(act.z);
                        const float2 a3=bf16_to_float2(act.w);
                        const float r0=fmaf(a0.y,e2m1_to_fp32(codes>>4),a0.x*e2m1_to_fp32(codes));
                        const float r1=fmaf(a1.y,e2m1_to_fp32(codes>>12),a1.x*e2m1_to_fp32(codes>>8));
                        const float r2=fmaf(a2.y,e2m1_to_fp32(codes>>20),a2.x*e2m1_to_fp32(codes>>16));
                        const float r3=fmaf(a3.y,e2m1_to_fp32(codes>>28),a3.x*e2m1_to_fp32(codes>>24));
                        return (r0+r1)+(r2+r3);
                    };
                    sum0=fmaf(dot(x0,packed.x),scale,sum0);
                    sum1=fmaf(dot(x1,packed.y),scale,sum1);
                }
            }
        }
        __syncthreads();
    }
    float sum=sum0+sum1;
    for (int offset=16;offset;offset/=2) sum+=__shfl_down_sync(0xffffffff,sum,offset);
    if (lane==0 && n<w.n) y[n]=__float2bfloat16_rn(sum);
}

// Four warps split K for one 16-channel tile. Cache BF16 weights with the
// group scale applied (this product is exact), then apply scale_2 to the FP32
// reduction. A[:,K] is the weight tile and B[K,:] contains the batch rows.
template<int K, bool Aligned>
__global__ void decode_batch(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,int m) {
    using namespace nvcuda;
    constexpr int channels=16, chunk=128, per_warp=chunk/4;
    // Stagger the 32-byte fragments of consecutive rows across shared banks.
    constexpr int stride=chunk+16;
    __shared__ alignas(32) __nv_bfloat16 weight[channels][stride];
    __shared__ alignas(32) __nv_bfloat16 activation[16][stride];
    __shared__ alignas(32) float partial[4][16][channels];
    const int k=K ? K : w.k, groups=k/16;
    const int warp=threadIdx.x/32;
    const int local_n=threadIdx.x/(chunk/16), local_k=(threadIdx.x%(chunk/16))*16;
    const int n=blockIdx.x*channels+local_n;
    wmma::fragment<wmma::accumulator,16,16,16,float> sum;
    wmma::fill_fragment(sum,0.0f);
    for (int start=0;start<k;start+=chunk) {
        uint2 packed{};
        float scale=0;
        if (n<w.n && (K || start+local_k<k)) {
            const auto i=std::uint64_t(n)*groups+(start+local_k)/16;
            packed=load_group<Aligned>(w.packed+i*8);
            scale=e4m3_to_fp32(w.scales[i]);
        }
        auto* dst=reinterpret_cast<uint4*>(&weight[local_n][local_k]);
        const auto scale_pair=__float2bfloat162_rn(scale);
#pragma unroll
        for (int half=0;half<2;++half) {
            const unsigned codes=half ? packed.y : packed.x;
            const auto lo=e2m1_bf16_quad(codes,scale_pair);
            const auto hi=e2m1_bf16_quad(codes>>16,scale_pair);
            dst[half]=make_uint4(lo.x,lo.y,hi.x,hi.y);
        }
        uint4 a0{},a1{};
        if (local_n<m && (K || start+local_k<k)) {
            const auto* src=x+std::uint64_t(local_n)*k+start+local_k;
            a0=load_activation<Aligned>(src);
            a1=load_activation<Aligned>(src+8);
        }
        auto* act=reinterpret_cast<uint4*>(&activation[local_n][local_k]);
        act[0]=a0; act[1]=a1;
        __syncthreads();
#pragma unroll
        for (int step=0;step<per_warp;step+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major> b;
            const int column=warp*per_warp+step;
            wmma::load_matrix_sync(a,&weight[0][column],stride);
            wmma::load_matrix_sync(b,&activation[0][column],stride);
            wmma::mma_sync(sum,a,b,sum);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&partial[warp][0][0],sum,channels,wmma::mem_col_major);
    __syncthreads();
    const int row=threadIdx.x/channels, col=threadIdx.x%channels;
    const int output=blockIdx.x*channels+col;
    if (row<m && output<w.n) {
        float result=(partial[0][row][col]+partial[1][row][col])+
                     (partial[2][row][col]+partial[3][row][col]);
        y[std::uint64_t(row)*w.n+output]=__float2bfloat16_rn(result*(*w.scale_2));
    }
}

template<int K, bool Aligned>
void launch_decode(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,int m,cudaStream_t stream) {
    if (m==1) decode_one<K,Aligned><<<(w.n-1)/4+1,128,0,stream>>>(w,x,y);
    else decode_batch<K,Aligned><<<(w.n-1)/16+1,128,0,stream>>>(w,x,y,m);
}
Nvfp4Weight slice(Nvfp4Weight w,int start,int count) {
    return {w.packed+std::uint64_t(start)*w.k/2,w.scales+std::uint64_t(start)*w.k/16,w.scale_2,count,w.k};
}
}
Status nvfp4_dequant(Nvfp4Weight w,void* out,abi::DType dtype,cudaStream_t stream) {
    if (!valid(w) || !out || (dtype!=abi::DType::FP32 && dtype!=abi::DType::BF16))
        return {StatusCode::kInvalidArgument,"invalid NVFP4 dequant arguments"};
    const auto groups=std::uint64_t(w.n)*(w.k/16);
    const auto blocks=static_cast<unsigned>(std::min<std::uint64_t>((groups+127)/128,65535));
    if (dtype==abi::DType::FP32) launch_dequant<float>(w,static_cast<char*>(out),blocks,stream);
    else launch_dequant<__nv_bfloat16>(w,static_cast<char*>(out),blocks,stream);
    return Status::cuda(cudaGetLastError(),"NVFP4 dequant");
}
Status nvfp4_gemv_decode(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,int m,cudaStream_t stream) {
    if (!valid(w) || !x || !y || m<1 || m>8)
        return {StatusCode::kInvalidArgument,"invalid W4A16 decode arguments"};
    if (aligned(w.packed,8) && aligned(x,16)) {
        if (w.k==4096) launch_decode<4096,true>(w,x,y,m,stream);
        else if (w.k==12288) launch_decode<12288,true>(w,x,y,m,stream);
        else launch_decode<0,true>(w,x,y,m,stream);
    } else {
        launch_decode<0,false>(w,x,y,m,stream);
    }
    return Status::cuda(cudaGetLastError(),"W4A16 decode");
}
Status Nvfp4PrefillPlan::prepare(const abi::DeviceSpec& spec,const abi::TargetProfile& profile,Nvfp4Weight w,
                                int m,const __nv_bfloat16* x,__nv_bfloat16* y,void* workspace,std::size_t bytes,
                                int tile_rows,cudaStream_t stream) {
    if (tile_ || !valid(w) || m<=0 || !x || !y || !workspace || bytes>profile.workspace_bytes ||
        tile_rows<0 || tile_rows%128 || (reinterpret_cast<std::uintptr_t>(workspace)&255))
        return {StatusCode::kInvalidArgument,"invalid prefill preparation"};
    if (tile_rows==0) {
        // Leave workspace for split-K and other cuBLASLt algorithms. Use a
        // power of two so that model projections reuse the full-tile plan.
        const std::size_t reserve=std::min<std::size_t>(bytes/4,8u<<20);
        const auto rows_for_budget=[w](std::size_t budget) {
            const auto max_rows=(budget&~std::size_t(255))/(std::size_t(w.k)*sizeof(__nv_bfloat16));
            if (std::size_t(w.n)<=max_rows) return w.n;
            return max_rows>=128 ? static_cast<int>(std::bit_floor(max_rows)) : 0;
        };
        tile_rows=rows_for_budget(bytes-reserve);
        if (!tile_rows) tile_rows=rows_for_budget(bytes);
        if (!tile_rows) return {StatusCode::kInsufficientMemory,"prefill workspace cannot hold a BF16 tile"};
    }
    tile_rows=std::min(tile_rows,w.n);
    std::size_t tile_bytes=abi::align_up_u64(std::uint64_t(tile_rows)*w.k*2);
    if (!tile_bytes || tile_bytes>bytes) return {StatusCode::kInsufficientMemory,"prefill BF16 tile exceeds workspace"};
    tile_=static_cast<__nv_bfloat16*>(workspace); n_=w.n; k_=w.k; tile_rows_=tile_rows;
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
    status=run(w,x,y,stream);
    if (status) status=Status::cuda(cudaStreamSynchronize(stream),"prefill all-tile warmup");
    ready_=status.ok();
    return status;
}
Status Nvfp4PrefillPlan::run(Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,cudaStream_t stream) const {
    if (!ready_ || !valid(w) || w.n!=n_ || w.k!=k_ || !x || !y)
        return {StatusCode::kInvalidPlan,"prefill shape mismatch/unprepared"};
    for (int start=0;start<n_;) {
        int count=std::min(tile_rows_,n_-start);
        auto status=nvfp4_dequant(slice(w,start,count),tile_,abi::DType::BF16,stream); if (!status) return status;
        status=(count==tile_rows_?main_:tail_).run(x,tile_,y+start,stream); if (!status) return status;
        start+=count;
    }
    return {};
}
Status Nvfp4PrefillPlan::expand(const Nvfp4Weight& w,__nv_bfloat16* tile,std::size_t capacity,cudaStream_t stream) const {
    if (!single_tile() || !valid(w) || w.n!=n_ || w.k!=k_ || !tile ||
        !aligned(tile,alignof(__nv_bfloat16)) || capacity<expanded_bytes())
        return {StatusCode::kInvalidPlan,"invalid NVFP4 expansion slot or shape"};
    return nvfp4_dequant(w,tile,abi::DType::BF16,stream);
}
Status Nvfp4PrefillPlan::run_expanded(const Nvfp4Weight& w,const __nv_bfloat16* x,const __nv_bfloat16* tile,
                                     __nv_bfloat16* y,void* slot,std::size_t bytes,cudaStream_t stream) const {
    // Match prepare's workspace alignment for matrices with an unaligned size.
    const auto expanded=abi::align_up_u64(expanded_bytes());
    if (!single_tile() || !valid(w) || w.n!=n_ || w.k!=k_ || !slot || slot!=tile || bytes<expanded)
        return {StatusCode::kInvalidPlan,"invalid expanded NVFP4 GEMM slot or shape"};
    return main_.run_with_workspace(x,tile,y,static_cast<char*>(slot)+expanded,bytes-expanded,stream);
}
Status nvfp4_gemm_prefill(const Nvfp4PrefillPlan& p,Nvfp4Weight w,const __nv_bfloat16* x,__nv_bfloat16* y,cudaStream_t s) {
    return p.run(w,x,y,s);
}
}
