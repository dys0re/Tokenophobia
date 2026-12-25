#include "cortex/tape/fp8_tape.hpp"
#include "core/device/numeric.cuh"
#include <cuda_fp8.h>
#include <math_constants.h>
#include <algorithm>
#include <limits>

namespace tp::cortex::tape {
namespace {
using U = std::uint64_t;
constexpr unsigned kMaxSplitDecodeQueries = 8;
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
U legacy_splits(const abi::DeviceSpec& dev, U q, U ctx) {
    return std::min((ctx+255)/256, std::max(U{1},(U{dev.sm_count}*8+q*16-1)/(q*16)));
}
U decode_splits(const abi::DeviceSpec& dev,U q,U ctx) {
    if (ctx<=128) return 1;
    return std::min((ctx+63)/64,std::max(U{1},(U{dev.sm_count}*24+q*4-1)/(q*4)));
}
using BF = __nv_bfloat16;
constexpr int kStride=264;

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
__device__ std::uint32_t fp8_pair_to_bf16(std::uint32_t packed) {
    // Two E4M3 bytes in separate 16-bit lanes. Normal numbers need only an
    // exponent rebias and mantissa shift. A byte lookup covers subnormals.
    unsigned mag=packed&0x007f007f;
    unsigned normal=(mag<<4)+0x3c003c00;
    unsigned mask=__vcmpltu2(mag,0x00080008);
    unsigned m0=mag&7,m1=(mag>>16)&7,select=m0|(m1<<8);
    unsigned lo=__byte_perm(0xc0800000,0x60402000,select);
    unsigned hi=__byte_perm(0x3b3b3b00,0x3c3c3c3c,select);
    unsigned sub=__byte_perm(lo,hi,0x6240);
    unsigned bits=(normal&~mask)|(sub&mask);
    unsigned nan=__vcmpeq2(mag,0x007f007f);
    return (bits&~nan)|(0x7fc07fc0&nan)|((packed&0x00800080)<<8);
}

#endif

__device__ uint2 load_matrix_a(const BF* ptr, unsigned& a2, unsigned& a3) {
    uint2 a;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x),"=r"(a.y),"=r"(a2),"=r"(a3) : "r"(addr));
    return a;
}

__device__ uint2 load_matrix_b(const BF* ptr) {
    uint2 b;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x),"=r"(b.y) : "r"(addr));
    return b;
}

__device__ uint2 load_key_matrix(const BF* ptr) {
    uint2 b;
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x),"=r"(b.y) : "r"(addr));
    return b;
}

__device__ void multiply_value(float (&acc)[4], uint2 a, unsigned a2, unsigned a3, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]),"+f"(acc[1]),"+f"(acc[2]),"+f"(acc[3])
        : "r"(a.x),"r"(a.y),"r"(a2),"r"(a3),"r"(b.x),"r"(b.y));
}

// A CTA handles one KV head and all four associated query heads. Cap
// registers so the long-query tile can sustain two resident CTAs when shared
// memory permits.
template<unsigned QueryRows,unsigned KeyRows>
__global__ void __launch_bounds__(QueryRows*4,2) tiled_attention(abi::TapeView tape, U layer,
    const BF* q, BF* out, unsigned qlen, unsigned start) {
    constexpr unsigned ProbStride=KeyRows+8, Tokens=QueryRows/4;
    union Tiles {
        BF q[QueryRows*kStride];
        struct { BF k[KeyRows*kStride], v[KeyRows*kStride]; } kv;
    };
    __shared__ __align__(32) Tiles tiles;
    union SoftmaxTile {
        float logits[QueryRows*KeyRows];
        struct { BF prob[QueryRows*ProbStride], residual[QueryRows*ProbStride]; } pv;
    };
    __shared__ __align__(32) SoftmaxTile softmax;
    __shared__ float ks[KeyRows],vs[KeyRows],max_logit[QueryRows],sum[QueryRows],rescale[QueryRows];
    unsigned tid=threadIdx.x, warp=tid/32, lane=tid%32, base=blockIdx.x*Tokens, group=blockIdx.y;
    for (unsigned i=tid;i<QueryRows*256;i+=blockDim.x) {
        unsigned row=i/256, qi=base+row/4;
        tiles.q[row*kStride+i%256]=qi<qlen ? q[(U{qi}*16+group*4+row%4)*256+i%256] : __float2bfloat16_rn(0);
    }
    if (tid<QueryRows) {
        max_logit[tid]=-CUDART_INF_F;
        sum[tid]=0;
    }
    __syncthreads();
    uint4 query[16];
    #pragma unroll
    for (int d=0;d<16;++d) {
        unsigned q0=(warp/2)*16+lane%16,q1=d*16+lane/16*8;
        unsigned a2,a3;
        uint2 a=load_matrix_a(tiles.q+q0*kStride+q1,a2,a3);
        query[d]=make_uint4(a.x,a.y,a2,a3);
    }
    __syncthreads();

    float acc[16][4]={};
    unsigned limit=start+min(base+Tokens,qlen);
    U scale_base=scale_index(tape,layer,group,0);
    const auto* keys=reinterpret_cast<const unsigned char*>(tape.keys)+scale_base*256;
    const auto* values=reinterpret_cast<const unsigned char*>(tape.values)+scale_base*256;
    bool aligned=((tape.keys|tape.values)&15)==0;
    for (unsigned pos=0;pos<limit;pos+=KeyRows) {
        if (tid<KeyRows) {
            unsigned token=pos+tid;
            ks[tid]=token<limit ? __half2float(reinterpret_cast<const __half*>(tape.key_scales)[scale_base+token]) : 0;
            vs[tid]=token<limit ? __half2float(reinterpret_cast<const __half*>(tape.value_scales)[scale_base+token]) : 0;
        }
        for (unsigned i=tid*16;i<KeyRows*256;i+=blockDim.x*16) {
            unsigned row=i/256,token=pos+row,d=i%256;
            uint4 kp{},vp{};
            if (token<limit) {
                const unsigned char* k=keys+U{token}*256+d;
                const unsigned char* v=values+U{token}*256+d;
                if (aligned) {
                    kp=*reinterpret_cast<const uint4*>(k);
                    vp=*reinterpret_cast<const uint4*>(v);
                } else {
                    auto pack=[](const unsigned char* x) {
                        return unsigned(x[0])|(unsigned(x[1])<<8)|(unsigned(x[2])<<16)|(unsigned(x[3])<<24);
                    };
                    kp=make_uint4(pack(k),pack(k+4),pack(k+8),pack(k+12));
                    vp=make_uint4(pack(v),pack(v+4),pack(v+8),pack(v+12));
                }
            }
            auto convert=[](std::uint32_t p) {
#if __CUDA_ARCH__ >= 890
                auto pair=[](unsigned x) {
                    __half2 h(__nv_cvt_fp8x2_to_halfraw2(x,__NV_E4M3));
                    __nv_bfloat162 bf=__float22bfloat162_rn(__half22float2(h));
                    unsigned bits;
                    memcpy(&bits,&bf,sizeof(bits));
                    return bits;
                };
                return make_uint2(pair(p),pair(p>>16));
#else
                return make_uint2(fp8_pair_to_bf16(__byte_perm(p,0,0x4140)),
                                  fp8_pair_to_bf16(__byte_perm(p,0,0x4342)));
#endif
            };
            auto store=[](BF* dest,uint2 a,uint2 b) {
                *reinterpret_cast<uint4*>(dest)=make_uint4(a.x,a.y,b.x,b.y);
            };
            BF* kd=tiles.kv.k+row*kStride+d;
            BF* vd=tiles.kv.v+row*kStride+d;
            store(kd,convert(kp.x),convert(kp.y));
            store(kd+8,convert(kp.z),convert(kp.w));
            store(vd,convert(vp.x),convert(vp.y));
            store(vd+8,convert(vp.z),convert(vp.w));
        }
        __syncthreads();
        if (warp%2<KeyRows/16) {
            float score[2][4]={};
            unsigned key=(warp%2)*16+lane%8;
            #pragma unroll
            for (int d=0;d<16;++d) {
                const BF* k=tiles.kv.k+key*kStride+d*16+(lane/8%2)*8;
                uint2 b0=load_key_matrix(k),b1=load_key_matrix(k+8*kStride);
                uint4 a=query[d];
                multiply_value(score[0],make_uint2(a.x,a.y),a.z,a.w,b0);
                multiply_value(score[1],make_uint2(a.x,a.y),a.z,a.w,b1);
            }
            // m16n8 output assigns two adjacent columns in rows r and r+8.
            unsigned r=(warp/2)*16+lane/4,c=(warp%2)*16+(lane%4)*2;
            #pragma unroll
            for (int j=0;j<2;++j) {
                softmax.logits[r*KeyRows+c+j*8]=score[j][0];
                softmax.logits[r*KeyRows+c+j*8+1]=score[j][1];
                softmax.logits[(r+8)*KeyRows+c+j*8]=score[j][2];
                softmax.logits[(r+8)*KeyRows+c+j*8+1]=score[j][3];
            }
        }
        __syncthreads();

        const unsigned row=tid/4, sub=lane%4;
        float score_row[KeyRows/4], peak=-CUDART_INF_F;
        unsigned causal=start+base+row/4;
        #pragma unroll
        for (unsigned j=0;j<KeyRows/4;++j) {
            unsigned key=sub+j*4;
            float s=pos+key<=causal && pos+key<limit ? softmax.logits[row*KeyRows+key]*(ks[key]*0.0625f) : -CUDART_INF_F;
            score_row[j]=s;
            peak=fmaxf(peak,s);
        }
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,2,4));
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,1,4));
        float old=max_logit[row], top=fmaxf(peak,old);
        float a=expf(old-top), l=0;
        // The probability tile reuses the logit storage. All lanes consume
        // their scores into registers before any lane writes the probabilities.
        __syncthreads();
        #pragma unroll
        for (unsigned j=0;j<KeyRows/4;++j) {
            unsigned key=sub+j*4;
            float p=expf(score_row[j]-top);
            l+=p;
            // Fold the FP16 scale into P. The FP8 payload is exactly
            // representable in BF16, and a second component retains the
            // low bits of the scaled probability in the value product.
            float weight=p*vs[key];
            BF hi=__float2bfloat16_rn(weight);
            softmax.pv.prob[row*ProbStride+key]=hi;
            softmax.pv.residual[row*ProbStride+key]=__float2bfloat16_rn(weight-__bfloat162float(hi));
        }
        l+=__shfl_xor_sync(0xffffffff,l,2,4);
        l+=__shfl_xor_sync(0xffffffff,l,1,4);
        if (!sub) {
            rescale[row]=a;
            max_logit[row]=top;
            sum[row]=fmaf(sum[row],a,l);
        }
        __syncthreads();
        unsigned row_group=(warp/2)*16+lane/4, col_base=(warp%2)*128;
        float a0=rescale[row_group],a1=rescale[row_group+8];
        #pragma unroll
        for (int d=0;d<16;++d) {
            acc[d][0]*=a0; acc[d][1]*=a0;
            acc[d][2]*=a1; acc[d][3]*=a1;
        }
        #pragma unroll
        for (unsigned key=0;key<KeyRows;key+=16) {
            unsigned offset=((warp/2)*16+lane%16)*ProbStride+key+(lane/16)*8;
            unsigned a2,a3,r2,r3;
            uint2 a_hi=load_matrix_a(softmax.pv.prob+offset,a2,a3);
            uint2 a_lo=load_matrix_a(softmax.pv.residual+offset,r2,r3);
            #pragma unroll
            for (int d=0;d<16;++d) {
                uint2 b=load_matrix_b(tiles.kv.v+(key+lane%16)*kStride+col_base+d*8);
                multiply_value(acc[d],a_lo,r2,r3,b);
                multiply_value(acc[d],a_hi,a2,a3,b);
            }
        }
        __syncthreads();
    }
    const unsigned row=(warp/2)*16+lane/4,col=(warp%2)*128+(lane%4)*2;
    #pragma unroll
    for (int half=0;half<2;++half) {
        unsigned r=row+half*8, qi=base+r/4;
        if (qi<qlen) {
            BF* dest=out+(U{qi}*16+group*4+r%4)*256+col;
            float inv=1.f/sum[r];
            #pragma unroll
            for (int d=0;d<16;++d) {
                dest[d*8]=__float2bfloat16_rn(acc[d][half*2]*inv);
                dest[d*8+1]=__float2bfloat16_rn(acc[d][half*2+1]*inv);
            }
        }
    }
}

__device__ std::uint32_t load_fp8x4(const unsigned char* bytes, bool aligned) {
    if (aligned) return *reinterpret_cast<const std::uint32_t*>(bytes);
    return unsigned(bytes[0])|(unsigned(bytes[1])<<8)|(unsigned(bytes[2])<<16)|(unsigned(bytes[3])<<24);
}
__device__ void unpack_fp8x4(std::uint32_t packed,float* dest) {
    #pragma unroll
    for (unsigned j=0;j<2;++j) {
        auto raw=__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed>>(16*j)),__NV_E4M3);
        float2 v=__half22float2(__half2(raw));
        dest[j*2]=v.x; dest[j*2+1]=v.y;
    }
}
template<bool Single, bool Compensated>
__global__ void partial_attention(abi::TapeView t, U layer, const BF* q,
    U qlen, U start, U ctx, U split, float* work, BF* out) {
    U lane=U{threadIdx.x}%32;
    bool aligned=((t.keys|t.values)&3)==0;
    for (U task=U{blockIdx.x}*4+U{threadIdx.x}/32; task<qlen*16*split; task+=U{gridDim.x}*4) {
        U part=task%split, head=(task/split)%16, qi=task/(split*16);
        U begin=ctx*part/split, end=min(ctx*(part+1)/split,start+qi+1);
        float query[8], acc[8]={}, correction[8]={}, m=-CUDART_INF_F, l=0, lc=0;
        #pragma unroll
        for (int j=0;j<8;++j)
            query[j]=__bfloat162float(q[(qi*16+head)*256+lane*4+(j/4)*128+j%4]);
        for (U pos=begin;pos<end;++pos) {
            U s=scale_index(t,layer,head/4,pos), off=s*256+lane*4;
            float ks=__half2float(reinterpret_cast<const __half*>(t.key_scales)[s]);
            float vs=__half2float(reinterpret_cast<const __half*>(t.value_scales)[s]);
            const auto* kb=reinterpret_cast<const unsigned char*>(t.keys)+off;
            const auto* vb=reinterpret_cast<const unsigned char*>(t.values)+off;
            float key[8],value[8],dot=0;
            unpack_fp8x4(load_fp8x4(kb,aligned),key);
            unpack_fp8x4(load_fp8x4(kb+128,aligned),key+4);
            unpack_fp8x4(load_fp8x4(vb,aligned),value);
            unpack_fp8x4(load_fp8x4(vb+128,aligned),value+4);
            #pragma unroll
            for (int j=0;j<8;++j) dot=fmaf(query[j],key[j],dot);
            for (unsigned delta=16;delta;delta/=2) dot+=__shfl_down_sync(0xffffffff,dot,delta);
            dot=__shfl_sync(0xffffffff,dot,0)*(ks*0.0625f);
            float nm=fmaxf(m,dot), a=expf(m-nm), b=expf(dot-nm);
            m=nm;
            if constexpr (Compensated) {
                float old=__fmul_rn(l,a), term=__fsub_rn(b,__fmul_rn(lc,a));
                l=__fadd_rn(old,term); lc=__fsub_rn(__fsub_rn(l,old),term);
                #pragma unroll
                for (int j=0;j<8;++j) {
                    old=__fmul_rn(acc[j],a);
                    term=__fsub_rn(__fmul_rn(b*vs,value[j]),__fmul_rn(correction[j],a));
                    acc[j]=__fadd_rn(old,term);
                    correction[j]=__fsub_rn(__fsub_rn(acc[j],old),term);
                }
            } else {
                l=fmaf(l,a,b);
                #pragma unroll
                for (int j=0;j<8;++j) acc[j]=fmaf(b*vs,value[j],acc[j]*a);
            }
        }
        U base=task*258;
        if constexpr (Single) {
            float inv=1.f/l;
            #pragma unroll
            for (int j=0;j<8;++j)
                out[task*256+lane*4+(j/4)*128+j%4]=__float2bfloat16_rn(acc[j]*inv);
        } else {
            if (!lane) { work[base]=m; work[base+1]=l; }
            #pragma unroll
            for (int j=0;j<8;++j) work[base+2+lane*4+(j/4)*128+j%4]=acc[j];
        }
    }
}

__global__ void grouped_attention(abi::TapeView t, U layer, const BF* q,
    U qlen, U start, U ctx, U split, float* work, BF* out) {
    U lane=U{threadIdx.x}%32;
    bool aligned=((t.keys|t.values)&3)==0;
    for (U task=U{blockIdx.x}*4+U{threadIdx.x}/32; task<qlen*4*split; task+=U{gridDim.x}*4) {
        U part=task%split, group=(task/split)%4, qi=task/(split*4);
        U begin=ctx*part/split, end=min(ctx*(part+1)/split,start+qi+1);
        float query[4][8], acc[4][8]={}, m[4], l[4]={};
        #pragma unroll
        for (int h=0;h<4;++h) {
            m[h]=-CUDART_INF_F;
            #pragma unroll
            for (int j=0;j<8;++j)
                query[h][j]=__bfloat162float(q[(qi*16+group*4+h)*256+lane*4+(j/4)*128+j%4]);
        }
        for (U pos=begin;pos<end;++pos) {
            U s=scale_index(t,layer,group,pos), off=s*256+lane*4;
            float ks=__half2float(reinterpret_cast<const __half*>(t.key_scales)[s]);
            float vs=__half2float(reinterpret_cast<const __half*>(t.value_scales)[s]);
            const auto* kb=reinterpret_cast<const unsigned char*>(t.keys)+off;
            const auto* vb=reinterpret_cast<const unsigned char*>(t.values)+off;
            float key[8],value[8];
            unpack_fp8x4(load_fp8x4(kb,aligned),key);
            unpack_fp8x4(load_fp8x4(kb+128,aligned),key+4);
            unpack_fp8x4(load_fp8x4(vb,aligned),value);
            unpack_fp8x4(load_fp8x4(vb+128,aligned),value+4);
            float dot[4]={};
            #pragma unroll
            for (int h=0;h<4;++h) {
                #pragma unroll
                for (int j=0;j<8;++j) dot[h]=fmaf(query[h][j],key[j],dot[h]);
            }
            #pragma unroll
            for (unsigned delta=16;delta;delta/=2) {
                #pragma unroll
                for (int h=0;h<4;++h) dot[h]+=__shfl_down_sync(0xffffffff,dot[h],delta);
            }
            #pragma unroll
            for (int h=0;h<4;++h) {
                float score=__shfl_sync(0xffffffff,dot[h],0)*(ks*0.0625f);
                float nm=fmaxf(m[h],score), a=expf(m[h]-nm), b=expf(score-nm);
                m[h]=nm;
                l[h]=fmaf(l[h],a,b);
                #pragma unroll
                for (int j=0;j<8;++j) acc[h][j]=fmaf(b*vs,value[j],acc[h][j]*a);
            }
        }
        #pragma unroll
        for (int h=0;h<4;++h) {
            U base=((qi*16+group*4+h)*split+part)*258;
            if (!lane) { work[base]=m[h]; work[base+1]=l[h]; }
            #pragma unroll
            for (int j=0;j<8;++j) work[base+2+lane*4+(j/4)*128+j%4]=acc[h][j];
        }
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
    // Keep the existing workspace size guarantees for clients that reserve for
    // every query length up to q. Tiled prefill itself uses CTA-local storage.
    U parts=0;
    for (U n=1;n<=U{q};++n) {
        U split=legacy_splits(dev,n,ctx);
        if (n<=kMaxSplitDecodeQueries) split=std::max(split,decode_splits(dev,n,ctx));
        parts=std::max(parts,n*16*split);
    }
    return static_cast<std::size_t>(parts*258*sizeof(float));
}
host::Status tune_prefill(TapeAttentionWorkspace& w, const abi::DeviceSpec& dev,
                          void* scratch, std::size_t bytes, const BF* q, BF* out, unsigned rows) {
    // Load every dispatch target before the runtime seals, even when the
    // projection scratch is too small to run the timing trials.
    const void* kernels[]={
        reinterpret_cast<const void*>(partial_attention<true,false>),
        reinterpret_cast<const void*>(partial_attention<false,true>),
        reinterpret_cast<const void*>(grouped_attention),
        reinterpret_cast<const void*>(merge_attention),
        reinterpret_cast<const void*>(tiled_attention<32,32>),
        reinterpret_cast<const void*>(tiled_attention<64,32>),
    };
    for (const auto* kernel:kernels) {
        cudaFuncAttributes attributes{};
        auto status=Status::cuda(cudaFuncGetAttributes(&attributes,kernel),"preload tape attention kernel");
        if (!status) return status;
    }
    constexpr unsigned capacity=4096;
    constexpr std::size_t payload=8ull*4*capacity*256, scales=payload/128;
    if (rows<512 || bytes<2*(payload+scales)) return {};
    auto* base=static_cast<unsigned char*>(scratch);
    auto tape=make_tape_view(base,base+payload,base+2*payload,base+2*payload+scales,capacity);
    auto status=Status::cuda(cudaMemset(base,0,2*(payload+scales)),"attention tuning input");
    if (!status) return status;
    struct Timing {
        cudaEvent_t start{}, stop{};
        ~Timing() { if(start) cudaEventDestroy(start); if(stop) cudaEventDestroy(stop); }
    } events;
    status=Status::cuda(cudaEventCreate(&events.start),"attention timing start");
    if (!status) return status;
    status=Status::cuda(cudaEventCreate(&events.stop),"attention timing stop");
    if (!status) return status;

    auto time_launches=[&](auto launch,unsigned trials,float& ms) {
        auto timed=launch();
        if (!timed) return timed;
        timed=Status::cuda(cudaEventRecord(events.start),"attention timing record");
        if (!timed) return timed;
        for (unsigned i=0;i<trials;++i) {
            timed=launch();
            if (!timed) return timed;
        }
        timed=Status::cuda(cudaEventRecord(events.stop),"attention timing end");
        if (!timed) return timed;
        timed=Status::cuda(cudaEventSynchronize(events.stop),"attention timing sync");
        if (!timed) return timed;
        return Status::cuda(cudaEventElapsedTime(&ms,events.start,events.stop),"attention timing");
    };
    rows=std::min(rows,896u);
    float narrow_ms{},wide_ms{};
    status=time_launches([&] {
        tiled_attention<32,32><<<dim3((rows+7)/8,4),128>>>(tape,0,q,out,rows,capacity-rows);
        return Status::cuda(cudaGetLastError(),"narrow prefill tuning launch");
    },2,narrow_ms);
    if (!status) return status;
    status=time_launches([&] {
        tiled_attention<64,32><<<dim3((rows+15)/16,4),256>>>(tape,0,q,out,rows,capacity-rows);
        return Status::cuda(cudaGetLastError(),"wide prefill tuning launch");
    },2,wide_ms);
    if (!status) return status;
    if (wide_ms<narrow_ms) w.wide_from=512;

    constexpr auto never_split=std::numeric_limits<std::uint32_t>::max();
    auto tiled=w;
    tiled.wide_from=never_split;
    tiled.split8_from=never_split;
    auto split=w;
    split.split8_from=0;
    auto launch_decode=[&](TapeAttentionWorkspace workspace) {
        constexpr auto queries=kMaxSplitDecodeQueries;
        // Include the merge in the timing and use the production split count.
        return tape_gqa_attention_bf16(tape,dev,workspace,0,q,out,queries,capacity-queries,capacity,nullptr);
    };
    float tiled_ms{},split_ms{};
    status=time_launches([&] { return launch_decode(tiled); },8,tiled_ms);
    if (!status) return status;
    status=time_launches([&] { return launch_decode(split); },8,split_ms);
    if (!status) return status;
    w.split8_from=split_ms<tiled_ms?0u:never_split;
    return {};
}
host::Status tape_gqa_attention_bf16(const abi::TapeView& t, const abi::DeviceSpec& dev,
    TapeAttentionWorkspace w, std::uint32_t layer, const __nv_bfloat16* q, __nv_bfloat16* out,
    std::uint32_t qlen, std::uint32_t start, std::uint32_t ctx, cudaStream_t stream) {
    auto s=range(t,layer,start,qlen); if (!s.ok()) return s;
    if (!q || !out || !qlen || !ctx || ctx>t.capacity || U{start}+U{qlen}>ctx || dev.sm_arch<80 || !dev.sm_count || !w.data || reinterpret_cast<U>(w.data)%alignof(float)) return invalid();
    if (w.bytes<U{qlen}*16*legacy_splits(dev,qlen,ctx)*258*sizeof(float)) return invalid();
    const U active=U{start}+qlen;
    if (qlen>kMaxSplitDecodeQueries || (qlen==kMaxSplitDecodeQueries && active<w.split8_from)) {
        if (qlen>=w.wide_from)
            tiled_attention<64,32><<<dim3((qlen+15)/16,4),256,0,stream>>>(t,layer,q,out,qlen,start);
        else
            tiled_attention<32,32><<<dim3((qlen+7)/8,4),128,0,stream>>>(t,layer,q,out,qlen,start);
        return Status::cuda(cudaGetLastError(),"tiled tape attention");
    }
    // Existing callers with smaller scratch can still use the workspace-sized
    // split count. A current workspace lets short contexts use more warps.
    const U split=std::min(decode_splits(dev,qlen,active),w.bytes/(U{qlen}*16*258*sizeof(float)));
    const U tasks=U{qlen}*16*split;
    unsigned blocks=static_cast<unsigned>(std::min((tasks+3)/4,U{dev.sm_count}*6));
    auto* scratch=static_cast<float*>(w.data);
    if (split==1) {
        partial_attention<true,false><<<blocks,128,0,stream>>>(t,layer,q,qlen,start,active,split,scratch,out);
        return Status::cuda(cudaGetLastError(),"single-split tape attention");
    }
    if (active/split>1024)
        partial_attention<false,true><<<blocks,128,0,stream>>>(t,layer,q,qlen,start,active,split,scratch,out);
    else
        grouped_attention<<<std::min<unsigned>(blocks,qlen*split),128,0,stream>>>(t,layer,q,qlen,start,active,split,scratch,out);
    s=Status::cuda(cudaGetLastError(),"tape attention partial"); if (!s.ok()) return s;
    merge_attention<<<qlen*16,256,0,stream>>>(scratch,qlen,split,out);
    return Status::cuda(cudaGetLastError(),"tape attention merge");
}
}
