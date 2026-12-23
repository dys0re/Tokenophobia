#include "cortex/tape/fp8_tape.hpp"
#include "core/device/numeric.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>
#include <algorithm>
#include <limits>

namespace tp::cortex::tape {
namespace {
using U = std::uint64_t;
using host::Status;
Status invalid() { return {host::StatusCode::kInvalidArgument, "invalid FP8 tape arguments"}; }
__device__ float decode(unsigned char b) {
#if __CUDA_ARCH__ >= 890
    __nv_fp8_e4m3 x; x.__x = b;
    return static_cast<float>(x);
#else
    unsigned e = (b >> 3) & 15, m = b & 7;
    float a = (b & 127) == 127 ? nanf("") : e == 0 ? float(m)*0x1p-9f : ldexpf(1.0f+float(m)*0.125f, int(e)-7);
    return copysignf(a, (b & 128) ? -1.0f : 1.0f);
#endif
}
__device__ unsigned char encode(float x) {
#if __CUDA_ARCH__ >= 890
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    float a = fminf(fabsf(x), 448.0f);
    unsigned lo = 0, hi = 126;
    while (lo < hi) { unsigned mid = (lo+hi)/2; if (decode(mid) < a) lo=mid+1; else hi=mid; }
    unsigned prev = lo ? lo-1 : 0;
    float dl=a-decode(prev), dh=decode(lo)-a;
    unsigned b = (dh < dl || (dh == dl && !(lo & 1))) ? lo : prev;
    return static_cast<unsigned char>(b | (signbit(x) ? 128 : 0));
#endif
}
__device__ float as_float(float x) { return x; }
__device__ float as_float(__nv_bfloat16 x) { return __bfloat162float(x); }
template<class T> __device__ T output(float x);
template<> __device__ float output(float x) { return x; }
template<> __device__ __nv_bfloat16 output(float x) { return __float2bfloat16_rn(x); }
__device__ U scale_index(abi::TapeView t, U layer, U head, U pos) {
    return (layer*U{4}+head)*U{t.capacity}+pos;
}
template<class T, bool Write>
__global__ void io_kernel(abi::TapeView t, U layer, U start, U count, T* k, T* v) {
    __shared__ float reduction[256];
    for (U row=U{blockIdx.x}; row<count*U{4}; row+=U{gridDim.x}) {
        U d=U{threadIdx.x}, head=row%U{4}, pos=start+row/U{4};
        U s=scale_index(t,layer,head,pos), off=s*U{256}+d, in=row*U{256}+d;
        for (unsigned which=0; which<2; ++which) {
            auto* bytes=reinterpret_cast<unsigned char*>(which ? t.values : t.keys);
            auto* scales=reinterpret_cast<__half*>(which ? t.value_scales : t.key_scales);
            T* ptr=which ? v : k;
            if constexpr (Write) {
                float x=as_float(ptr[in]); reduction[d]=fabsf(x); __syncthreads();
                for (unsigned stride=128; stride; stride/=2) {
                    if (d<stride) reduction[d]=fmaxf(reduction[d],reduction[d+stride]);
                    __syncthreads();
                }
                __half scale=__float2half_rn(reduction[0]==0 ? 1.0f : fmaxf(__fdiv_rn(reduction[0],448.0f),0x1p-24f));
                if (d==0) scales[s]=scale;
                bytes[off]=encode(__fdiv_rn(x,__half2float(scale)));
                __syncthreads();
            } else {
                ptr[in]=output<T>(decode(bytes[off])*__half2float(scales[s]));
            }
        }
    }
}
Status range(const abi::TapeView& t, unsigned layer, unsigned start, unsigned count) {
    auto s=validate_tape_view(t); if (!s.ok()) return s;
    return layer>=8 || U{start}+U{count}>U{t.capacity} ? invalid() : Status{};
}
template<class T, bool Write>
Status launch_io(const abi::TapeView& t, unsigned layer, unsigned start, unsigned count, T* k, T* v, cudaStream_t stream) {
    auto s=range(t,layer,start,count); if (!s.ok()) return s;
    if (!count) return {};
    if (!k || !v) return invalid();
    io_kernel<T,Write><<<static_cast<unsigned>(std::min(U{count}*4,U{65535})),256,0,stream>>>(t,layer,start,count,k,v);
    return Status::cuda(cudaGetLastError(),"tape IO");
}
U splits(const abi::DeviceSpec& dev, U q, U ctx) {
    return std::min((ctx+255)/256, std::max(U{1},(U{dev.sm_count}*8+q*16-1)/(q*16)));
}
__global__ void partial_attention(abi::TapeView t, U layer, const __nv_bfloat16* q,
    U qlen, U start, U ctx, U split, float* work) {
    U lane=U{threadIdx.x}%32;
    for (U task=U{blockIdx.x}*4+U{threadIdx.x}/32; task<qlen*16*split; task+=U{gridDim.x}*4) {
        U part=task%split, head=(task/split)%16, qi=task/(split*16);
        U begin=ctx*part/split, end=min(ctx*(part+1)/split,start+qi+1);
        // Compensate the many tiny background contributions in long contexts.
        // Corrections rescale with the online-softmax maximum just like sums.
        float query[8], acc[8]={}, correction[8]={}, m=-CUDART_INF_F, l=0, lc=0;
        for (U j=0;j<8;++j) query[j]=__bfloat162float(q[(qi*16+head)*256+lane+j*32]);
        for (U pos=begin;pos<end;++pos) {
            U s=scale_index(t,layer,head/4,pos), off=s*256;
            float ks=__half2float(reinterpret_cast<const __half*>(t.key_scales)[s]);
            float vs=__half2float(reinterpret_cast<const __half*>(t.value_scales)[s]);
            float dot=0;
            for (U j=0;j<8;++j) dot += query[j]*(decode(reinterpret_cast<const unsigned char*>(t.keys)[off+lane+j*32])*ks);
            for (unsigned delta=16;delta;delta/=2) dot+=__shfl_down_sync(0xffffffff,dot,delta);
            dot=__shfl_sync(0xffffffff,dot,0)*0.0625f;
            float nm=fmaxf(m,dot), a=expf(m-nm), b=expf(dot-nm);
            float old=__fmul_rn(l,a), term=__fsub_rn(b,__fmul_rn(lc,a));
            l=__fadd_rn(old,term); lc=__fsub_rn(__fsub_rn(l,old),term); m=nm;
            for (U j=0;j<8;++j) {
                float value=decode(reinterpret_cast<const unsigned char*>(t.values)[off+lane+j*32])*vs;
                old=__fmul_rn(acc[j],a);
                term=__fsub_rn(__fmul_rn(b,value),__fmul_rn(correction[j],a));
                acc[j]=__fadd_rn(old,term);
                correction[j]=__fsub_rn(__fsub_rn(acc[j],old),term);
            }
        }
        U base=task*258;
        if (!lane) { work[base]=m; work[base+1]=l; }
        for (U j=0;j<8;++j) work[base+2+lane+j*32]=acc[j];
    }
}
__global__ void merge_attention(const float* w, U qlen, U split, __nv_bfloat16* out) {
    for (U row=U{blockIdx.x};row<qlen*16;row+=U{gridDim.x}) {
        U d=U{threadIdx.x}; float m=-CUDART_INF_F,l=0,acc=0;
        for (U p=0;p<split;++p) {
            U base=(row*split+p)*258; float pl=w[base+1]; if (pl==0) continue;
            float pm=w[base],nm=fmaxf(m,pm),a=expf(m-nm),b=expf(pm-nm);
            acc=acc*a+w[base+2+d]*b; l=l*a+pl*b; m=nm;
        }
        out[row*256+d]=__float2bfloat16_rn(l > 0 ? acc/l : 0.0f);
    }
}
}
abi::TapeView make_tape_view(void* k, void* v, void* ks, void* vs, std::uint32_t cap) {
    return {reinterpret_cast<U>(k),reinterpret_cast<U>(v),reinterpret_cast<U>(ks),reinterpret_cast<U>(vs),cap,8,4,256,256,static_cast<std::uint32_t>(U{cap}*4*256),1,0};
}
host::Status validate_tape_view(const abi::TapeView& t) {
    if (!t.capacity || t.capacity>262144 || t.layer_count!=8 || t.kv_heads!=4 || t.head_dim!=256 || t.scale_block_tokens!=1 || t.layout!=0 || t.token_stride!=256 || U{t.layer_stride}!=U{t.capacity}*4*256 || !t.keys || !t.values || !t.key_scales || !t.value_scales || (t.key_scales%2) || (t.value_scales%2)) return invalid();
    const U sizes[4]={U{t.capacity}*8*4*256,U{t.capacity}*8*4*256,U{t.capacity}*8*4*2,U{t.capacity}*8*4*2};
    const U ptrs[4]={t.keys,t.values,t.key_scales,t.value_scales};
    for (unsigned i=0;i<4;++i) {
        if (ptrs[i]>std::numeric_limits<U>::max()-sizes[i]) return invalid();
        for (unsigned j=0;j<i;++j) if (ptrs[i]<ptrs[j]+sizes[j] && ptrs[j]<ptrs[i]+sizes[i]) return invalid();
    }
    return {};
}
#define TP_IMPL(name, type, write) \
host::Status name(const abi::TapeView& t, std::uint32_t l, std::uint32_t s, std::uint32_t n, type* k, type* v, cudaStream_t stream) { return launch_io<type,write>(t,l,s,n,k,v,stream); }
TP_IMPL(tape_append_kv_bf16, const __nv_bfloat16, true)
TP_IMPL(tape_append_kv_fp32, const float, true)
TP_IMPL(tape_read_kv_bf16, __nv_bfloat16, false)
TP_IMPL(tape_read_kv_fp32, float, false)
#undef TP_IMPL
std::size_t tape_gqa_workspace_bytes(const abi::DeviceSpec& dev, std::uint32_t q, std::uint32_t ctx) {
    if (dev.sm_arch<80 || !dev.sm_count || !q || !ctx || ctx>262144 || q>ctx) return 0;
    // Exact maximum over all query lengths. Splits are monotonic in context,
    // so evaluating max_context suffices for every smaller valid context.
    U parts=0;
    for (U n=1;n<=U{q};++n) parts=std::max(parts,n*16*splits(dev,n,ctx));
    return static_cast<std::size_t>(parts*258*sizeof(float));
}
host::Status tape_gqa_attention_bf16(const abi::TapeView& t, const abi::DeviceSpec& dev,
    TapeAttentionWorkspace w, std::uint32_t layer, const __nv_bfloat16* q, __nv_bfloat16* out,
    std::uint32_t qlen, std::uint32_t start, std::uint32_t ctx, cudaStream_t stream) {
    auto s=range(t,layer,start,qlen); if (!s.ok()) return s;
    if (!q || !out || !qlen || !ctx || ctx>t.capacity || U{start}+U{qlen}>ctx || dev.sm_arch<80 || !dev.sm_count || !w.data || reinterpret_cast<U>(w.data)%alignof(float)) return invalid();
    U split=splits(dev,qlen,ctx), tasks=U{qlen}*16*split;
    if (w.bytes<tasks*258*sizeof(float)) return invalid();
    unsigned blocks=static_cast<unsigned>(std::min((tasks+3)/4,U{dev.sm_count}*4));
    partial_attention<<<blocks,128,0,stream>>>(t,layer,q,qlen,start,ctx,split,static_cast<float*>(w.data));
    s=Status::cuda(cudaGetLastError(),"tape attention partial"); if (!s.ok()) return s;
    merge_attention<<<static_cast<unsigned>(std::min(U{qlen}*16,U{65535})),256,0,stream>>>(static_cast<float*>(w.data),qlen,split,out);
    return Status::cuda(cudaGetLastError(),"tape attention merge");
}
}
