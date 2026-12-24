#include "retina/vit/vit_encoder.hpp"
#include "core/host/device_probe.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace tp::retina {
namespace {
using B=Bf16;
__device__ float f(float v) { return v; }
__device__ float f(B v) { return __bfloat162float(v); }
__device__ B b(float v) { return __float2bfloat16_rn(v); }
struct Moments { float mean, m2, count; };
__device__ Moments combine(Moments a,Moments c) {
    float total=a.count+c.count,delta=c.mean-a.mean;
    if(a.count==0) return c;
    if(c.count==0) return a;
    float ratio=c.count/total;
    return {a.mean+delta*ratio,a.m2+c.m2+delta*delta*a.count*ratio,total};
}
template<class T,bool Compensated=false,bool Packed=true> __global__ void norm_kernel(const T* x,B* y,const B* w,const B* bias,B* low=nullptr) {
    __shared__ Moments partial[4];
    int row=blockIdx.x,tid=threadIdx.x;
    Moments m{0,0,0};
    for(int base=tid*4;base<1152;base+=128*4) {
        for(int j=0;j<4;++j) {
            float v=f(x[row*1152+base+j]),delta=v-m.mean;
            m.count+=1; m.mean+=delta/m.count; m.m2+=delta*(v-m.mean);
        }
    }
    for(int delta=16;delta;delta/=2) {
        Moments other{__shfl_down_sync(0xffffffff,m.mean,delta),__shfl_down_sync(0xffffffff,m.m2,delta),__shfl_down_sync(0xffffffff,m.count,delta)};
        if((tid%32)+delta<32) m=combine(m,other);
    }
    if(tid%32==0) partial[tid/32]=m;
    __syncthreads();
    if(tid<32) {
        m=tid<4 ? partial[tid]:Moments{0,0,0};
        for(int delta=16;delta;delta/=2) {
            Moments other{__shfl_down_sync(0xffffffff,m.mean,delta),__shfl_down_sync(0xffffffff,m.m2,delta),__shfl_down_sync(0xffffffff,m.count,delta)};
            if(tid+delta<32) m=combine(m,other);
        }
        if(tid==0) partial[0]=m;
    }
    __syncthreads(); m=partial[0];
    float inv=rsqrtf(m.m2/1152+1e-6f);
    // Each lane handles two neighboring channels for packed BF16 loads/stores.
    for(int d=tid*2;d<1152;d+=256) {
        int i=row*1152+d;
        float2 value;
        if constexpr (std::is_same_v<T,B>)
            value=Packed ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x+i)):
                           make_float2(f(x[i]),f(x[i+1]));
        else
            value=*reinterpret_cast<const float2*>(x+i);
        float2 weight=Packed ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(w+d)):
                               make_float2(f(w[d]),f(w[d+1]));
        float2 offset=Packed ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias+d)):
                               make_float2(f(bias[d]),f(bias[d+1]));
        value={(value.x-m.mean)*inv*weight.x+offset.x,(value.y-m.mean)*inv*weight.y+offset.y};
        auto high=__float22bfloat162_rn(value);
        *reinterpret_cast<__nv_bfloat162*>(y+i)=high;
        if constexpr (Compensated) {
            float2 rounded=__bfloat1622float2(high);
            *reinterpret_cast<__nv_bfloat162*>(low+i)=__floats2bfloat162_rn(value.x-rounded.x,value.y-rounded.y);
        }
    }
}
template<class T,bool Compensated=false>
void launch_norm(const T* x,B* y,VitLinear w,int rows,cudaStream_t s,B* low=nullptr) {
    auto addresses=reinterpret_cast<std::uintptr_t>(x) |
                   reinterpret_cast<std::uintptr_t>(w.weight) |
                   reinterpret_cast<std::uintptr_t>(w.bias);
    if(addresses%4==0)
        norm_kernel<T,Compensated><<<rows,128,0,s>>>(x,y,w.weight,w.bias,low);
    else
        norm_kernel<T,Compensated,false><<<rows,128,0,s>>>(x,y,w.weight,w.bias,low);
}
// Merger linears have BF16 boundaries, with exact (erf) GELU after fc1.
template<bool Gelu,bool Packed>
__global__ void finish_kernel(const float* x,B* y,const B* bias,int size,int cols) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*(Packed ? 2:1);
    if(i>=size) return;
    if constexpr (Packed) {
        float2 value=*reinterpret_cast<const float2*>(x+i);
        float2 offset=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias+i%cols));
        auto high=__floats2bfloat162_rn(value.x+offset.x,value.y+offset.y);
        if constexpr (Gelu) {
            value=__bfloat1622float2(high);
            high=__floats2bfloat162_rn(.5f*value.x*(1+erff(value.x*.7071067811865475f)),
                                       .5f*value.y*(1+erff(value.y*.7071067811865475f)));
        }
        *reinterpret_cast<__nv_bfloat162*>(y+i)=high;
    } else {
        float value=f(b(x[i]+f(bias[i%cols])));
        if constexpr (Gelu) value=.5f*value*(1+erff(value*.7071067811865475f));
        y[i]=b(value);
    }
}
__global__ void position_kernel(const B* table,const int* indices,const float* coefficients,float* positions) {
    int i=blockIdx.x*256+threadIdx.x; if(i>=3520*1152) return;
    int t=i/1152,d=i%1152;
    float v=__fmul_rn(f(table[indices[t*4]*1152+d]),coefficients[t*4]);
    for(int j=1;j<4;++j) v=__fadd_rn(v,__fmul_rn(f(table[indices[t*4+j]*1152+d]),coefficients[t*4+j]));
    positions[i]=v;
}
__global__ void initialize_hidden(const float2* patch,const B* bias,const float2* pos,float2* hidden) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=3520*576) return;
    int d=2*(i%576);
    float2 value=patch[i],position=pos[i];
    hidden[i]={(value.x+f(bias[d]))+position.x,(value.y+f(bias[d+1]))+position.y};
}
template<bool Packed>
__global__ void output_kernel(const float2* hidden,B* output) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=3520*576) return;
    float2 value=hidden[i];
    if constexpr (Packed) reinterpret_cast<__nv_bfloat162*>(output)[i]=__float22bfloat162_rn(value);
    else { output[2*i]=b(value.x); output[2*i+1]=b(value.y); }
}
template<bool Compensated>
__device__ void cast_pair(float2 value,B* high,B* low,int i) {
    auto rounded=__float22bfloat162_rn(value);
    reinterpret_cast<__nv_bfloat162*>(high)[i]=rounded;
    if constexpr (Compensated) {
        float2 fp=__bfloat1622float2(rounded);
        reinterpret_cast<__nv_bfloat162*>(low)[i]=__floats2bfloat162_rn(value.x-fp.x,value.y-fp.y);
    }
}
template<bool Compensated>
__device__ float2 add_bias(const float2* high,const float2* low,const B* bias,int i,int d) {
    float2 value=high[i];
    if constexpr (Compensated) {
        float2 delta=low[i];
        value.x+=delta.x; value.y+=delta.y;
    }
    return {value.x+f(bias[2*d]),value.y+f(bias[2*d+1])};
}
template<bool Compensated>
__global__ void add_residual(const float2* high,const float2* low,const B* bias,float2* hidden) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=3520*576) return;
    float2 branch=add_bias<Compensated>(high,low,bias,i,i%576),residual=hidden[i];
    hidden[i]={residual.x+branch.x,residual.y+branch.y};
}
__device__ float gelu_tanh(float x) {
    return .5f*x*(1+tanhf(.7978845608028654f*(x+.044715f*x*x*x)));
}
template<bool Compensated,bool Split=Compensated>
__global__ void gelu_pytorch_tanh(const float2* high,const float2* low,const B* bias,B* xhi,B* xlo) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=3520*2152) return;
    float2 x=add_bias<Compensated>(high,low,bias,i,i%2152);
    cast_pair<Split>({gelu_tanh(x.x),gelu_tanh(x.y)},xhi,xlo,i);
}

// Q/K/V head-major, padded head dimension 80. Each thread rotates both
// halves of a pair of axial frequencies, reusing their input and tables.
template<bool Compensated,bool Split=Compensated>
__global__ void rope_kernel(const float2* projected,const float2* low,const B* bias,
                            const float2* rope,B* q,B* k,B* v,B* qlo,B* klo,B* vlo) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=16*3520*20) return;
    int d=i%20,t=(i/20)%3520,h=i/(20*3520),dst=(h*3520+t)*40+d;
    if(d>=18) {
        cast_pair<Split>({},q,qlo,dst+18); cast_pair<Split>({},k,klo,dst+18); cast_pair<Split>({},v,vlo,dst+18);
        cast_pair<Split>({},q,qlo,dst+20); cast_pair<Split>({},k,klo,dst+20); cast_pair<Split>({},v,vlo,dst+20);
        return;
    }
    int channel=h*36+d,base=t*1728;
    float2 cs0=rope[t*36+2*d],cs1=rope[t*36+2*d+1];
    auto rotate=[&](int offset,B* high,B* tail) {
        int j=offset+channel;
        float2 left=add_bias<Compensated>(projected,low,bias,base+j,j);
        float2 right=add_bias<Compensated>(projected,low,bias,base+j+18,j+18);
        float2 first={__fadd_rn(__fmul_rn(left.x,cs0.x),__fmul_rn(right.x,-cs0.y)),
                      __fadd_rn(__fmul_rn(left.y,cs1.x),__fmul_rn(right.y,-cs1.y))};
        float2 second={__fadd_rn(__fmul_rn(right.x,cs0.x),__fmul_rn(left.x,cs0.y)),
                       __fadd_rn(__fmul_rn(right.y,cs1.x),__fmul_rn(left.y,cs1.y))};
        cast_pair<Split>(first,high,tail,dst);
        cast_pair<Split>(second,high,tail,dst+18);
    };
    rotate(0,q,qlo); rotate(576,k,klo);
    cast_pair<Split>(add_bias<Compensated>(projected,low,bias,base+1152+channel,1152+channel),v,vlo,dst);
    cast_pair<Split>(add_bias<Compensated>(projected,low,bias,base+1152+channel+18,1152+channel+18),v,vlo,dst+18);
}
// The m16n8k16 warp matrix operation exposes the accumulator's row mapping.
// Each four-lane group owns two query rows (eight rows apart). The same
// lanes reduce both softmax rows and rescale their register-resident PV sums.
struct WarpA { unsigned x[4]; };
struct WarpB { unsigned x[2]; };
struct WarpC { float x[4]; };

__device__ __forceinline__ WarpB load_matrix_b(const B* ptr) {
    WarpB tile;
    unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(tile.x[0]),"=r"(tile.x[1]) : "r"(address) : "memory");
    return tile;
}
__device__ __forceinline__ WarpB load_matrix_b_transposed(const B* ptr) {
    WarpB tile;
    unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(tile.x[0]),"=r"(tile.x[1]) : "r"(address) : "memory");
    return tile;
}
__device__ __forceinline__ void matrix_product(WarpC& c,const WarpA& a,const WarpB& w) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x[0]),"+f"(c.x[1]),"+f"(c.x[2]),"+f"(c.x[3])
        : "r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(w.x[0]),"r"(w.x[1]));
}
__device__ __forceinline__ unsigned pack(float x,float y) {
    auto raw=static_cast<__nv_bfloat162_raw>(__floats2bfloat162_rn(x,y));
    return unsigned(raw.x) | (unsigned(raw.y)<<16);
}
__device__ __forceinline__ unsigned pack_low(float x,float y) {
    float2 hi=__bfloat1622float2(__floats2bfloat162_rn(x,y));
    return pack(x-hi.x,y-hi.y);
}
__device__ __forceinline__ WarpA load_query(const B* ptr) {
    auto* words=reinterpret_cast<const unsigned*>(ptr);
    return {{words[0],words[8*40],words[4],words[8*40+4]}};
}

template<bool QKCompensated,bool PVCompensated>
__global__ void tiled_attention(const B* q,const B* k,const B* v,
                                const B* qlo,const B* klo,const B* vlo,B* out,B* out_low) {
    constexpr int stride=88,keys=64,warps=4,head_dim=72;
    // Each 8x8 ldmatrix tile sees eight distinct four-bank groups.
    __shared__ __align__(16) B ks[keys*stride],vs[keys*stride];
    __shared__ __align__(16) B kl[QKCompensated ? keys*stride:1],vl[PVCompensated ? keys*stride:1];

    int tid=threadIdx.x,lane=tid%32,r=lane/4,d=lane%4*2;
    int start=blockIdx.x*(warps*16)+tid/32*16;
    int head=blockIdx.y*3520*80;
    const B* query=q+head+(start+r)*80+d;
    WarpA qa[5],ql[QKCompensated ? 5:1];
    #pragma unroll
    for(int j=0;j<5;++j) {
        qa[j]=load_query(query+j*16);
        if constexpr (QKCompensated) ql[j]=load_query(qlo+head+(start+r)*80+d+j*16);
    }

    WarpC acc[head_dim/8]{};
    float m0=-INFINITY,m1=-INFINITY,l0=0,l1=0;
    for(int kb=0;kb<3520;kb+=keys) {
        int base=head+kb*80;
        for(int i=tid;i<keys*10;i+=warps*32) {
            int index=i/10*(stride/8)+i%10;
            reinterpret_cast<uint4*>(ks)[index]=reinterpret_cast<const uint4*>(k+base)[i];
            reinterpret_cast<uint4*>(vs)[index]=reinterpret_cast<const uint4*>(v+base)[i];
            if constexpr (QKCompensated) reinterpret_cast<uint4*>(kl)[index]=reinterpret_cast<const uint4*>(klo+base)[i];
            if constexpr (PVCompensated) reinterpret_cast<uint4*>(vl)[index]=reinterpret_cast<const uint4*>(vlo+base)[i];
        }
        __syncthreads();

        WarpC scores[keys/8]{};
        #pragma unroll
        for(int i=0;i<keys/8;++i) {
            #pragma unroll
            for(int j=0;j<5;++j) {
                int index=(i*8+lane%8)*stride+(lane%16/8)*8+j*16;
                auto key=load_matrix_b(ks+index);
                matrix_product(scores[i],qa[j],key);
                if constexpr (QKCompensated) {
                    matrix_product(scores[i],ql[j],key);
                    auto low_key=load_matrix_b(kl+index);
                    matrix_product(scores[i],qa[j],low_key);
                    matrix_product(scores[i],ql[j],low_key);
                }
            }
        }

        // Use base-2 exponentials with the attention scale applied in FP32.
        constexpr float scale=.11785113019775792f*1.4426950408889634f;
        float n0=m0,n1=m1;
        #pragma unroll
        for(auto& score:scores) {
            #pragma unroll
            for(auto& x:score.x) x*=scale;
            n0=fmaxf(n0,fmaxf(score.x[0],score.x[1]));
            n1=fmaxf(n1,fmaxf(score.x[2],score.x[3]));
        }
        #pragma unroll
        for(int i=2;i>0;i/=2) {
            n0=fmaxf(n0,__shfl_xor_sync(0xffffffff,n0,i));
            n1=fmaxf(n1,__shfl_xor_sync(0xffffffff,n1,i));
        }
        float a0=exp2f(m0-n0),a1=exp2f(m1-n1);
        m0=n0; m1=n1;
        float s0=0,s1=0;
        #pragma unroll
        for(auto& score:scores) {
            score.x[0]=exp2f(score.x[0]-m0);
            score.x[1]=exp2f(score.x[1]-m0);
            score.x[2]=exp2f(score.x[2]-m1);
            score.x[3]=exp2f(score.x[3]-m1);
            s0+=score.x[0]+score.x[1];
            s1+=score.x[2]+score.x[3];
        }
        #pragma unroll
        for(int i=2;i>0;i/=2) {
            s0+=__shfl_xor_sync(0xffffffff,s0,i);
            s1+=__shfl_xor_sync(0xffffffff,s1,i);
        }
        l0=l0*a0+s0; l1=l1*a1+s1;
        #pragma unroll
        for(auto& c:acc) {
            c.x[0]*=a0; c.x[1]*=a0;
            c.x[2]*=a1; c.x[3]*=a1;
        }

        #pragma unroll
        for(int j=0;j<keys/16;++j) {
            const auto& p=scores[j*2].x;
            const auto& next=scores[j*2+1].x;
            WarpA probs{{pack(p[0],p[1]),pack(p[2],p[3]),pack(next[0],next[1]),pack(next[2],next[3])}};
            WarpA lo;
            if constexpr (PVCompensated)
                lo={{pack_low(p[0],p[1]),pack_low(p[2],p[3]),pack_low(next[0],next[1]),pack_low(next[2],next[3])}};
            #pragma unroll
            for(int i=0;i<head_dim/8;++i) {
                int index=(j*16+lane%16)*stride+i*8;
                auto value=load_matrix_b_transposed(vs+index);
                matrix_product(acc[i],probs,value);
                if constexpr (PVCompensated) {
                    auto low_value=load_matrix_b_transposed(vl+index);
                    matrix_product(acc[i],lo,value);
                    matrix_product(acc[i],probs,low_value);
                    matrix_product(acc[i],lo,low_value);
                }
            }
        }
        __syncthreads();
    }
    float inv0=__frcp_rn(l0),inv1=__frcp_rn(l1);
    #pragma unroll
    for(int i=0;i<head_dim/8;++i) {
        int index=(start+r)*1152+blockIdx.y*head_dim+i*8+d;
        auto* dest=reinterpret_cast<unsigned*>(out+index);
        const auto& c=acc[i].x;
        dest[0]=pack(c[0]*inv0,c[1]*inv0);
        dest[8*1152/2]=pack(c[2]*inv1,c[3]*inv1);
        if(out_low) {
            auto* low=reinterpret_cast<unsigned*>(out_low+index);
            low[0]=pack_low(c[0]*inv0,c[1]*inv0);
            low[8*1152/2]=pack_low(c[2]*inv1,c[3]*inv1);
        }
    }
}

struct CompensationMasks {
    std::uint32_t qkv,proj,fc1,fc2,query_key,probability_value;

    bool any() const { return qkv || proj || fc1 || fc2 || query_key || probability_value; }
};

constexpr std::uint32_t all_layers=(1u<<27)-1;
// Bit i selects zero-based layer i. Early projection errors dominate the
// diagnostics, while QK rounding in layers 9–14 and 16 matters on the desktop.
constexpr CompensationMasks mixed_compensation{
    0x1ff,0x1ff,0x1ff,0x13f,0x17e00,0
};

}
namespace detail {
void check(host::Status s) { if(!s) throw std::runtime_error(s.message()); }
void check(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
void layer_norm(const B* x,B* y,VitLinear w,int rows,cudaStream_t s) {
    launch_norm(x,y,w,rows,s);
}
void finish_linear(const float* x,B* y,const B* bias,int rows,int cols,bool gelu,cudaStream_t s) {
    int size=rows*cols;
    if((reinterpret_cast<std::uintptr_t>(y) | reinterpret_cast<std::uintptr_t>(bias))%4==0) {
        if(gelu) finish_kernel<true,true><<<(size+511)/512,256,0,s>>>(x,y,bias,size,cols);
        else finish_kernel<false,true><<<(size+511)/512,256,0,s>>>(x,y,bias,size,cols);
    } else {
        if(gelu) finish_kernel<true,false><<<(size+255)/256,256,0,s>>>(x,y,bias,size,cols);
        else finish_kernel<false,false><<<(size+255)/256,256,0,s>>>(x,y,bias,size,cols);
    }
}
}
struct VitEncoder::Impl {
    VitWeights w{}; void* storage{}; std::size_t bytes{};
    VitPrecisionPolicy policy{};
    CompensationMasks compensation{};
    B *xhi{},*xlo{},*q{},*k{},*v{},*qlo{},*klo{},*vlo{};
    float *hidden{},*pos{},*projected{},*projected_low{};
    float2* rope{};
    void* gemm_workspace{};
    ops::Bf16GemmPlan patch,qkv_plan,proj,fc1,fc2;
    ~Impl() { if(storage) cudaFree(storage); }
};
VitEncoder::VitEncoder() = default;
VitEncoder::~VitEncoder() = default;
std::size_t VitEncoder::workspace_bytes() const { return impl_ ? impl_->bytes : 0; }
VitPrecisionPolicy VitEncoder::precision_policy() const { return impl_ ? impl_->policy:kDefaultVitPrecisionPolicy; }
void VitEncoder::initialize(const VitWeights& weights,VitPrecisionPolicy policy) {
    if(impl_) throw std::runtime_error("ViT already initialized");
    auto p=std::make_unique<Impl>(); p->w=weights; p->policy=policy;
    switch(policy) {
    case VitPrecisionPolicy::StandardBF16: break;
    case VitPrecisionPolicy::MixedCompensated: p->compensation=mixed_compensation; break;
    case VitPrecisionPolicy::ReferenceCompensated:
        p->compensation={all_layers,all_layers,all_layers,all_layers,all_layers,all_layers};
        break;
    default: throw std::invalid_argument("invalid ViT precision policy");
    }
    constexpr std::size_t gemm_bytes=32ull<<20;
    constexpr std::size_t hidden=3520ull*1152, projection=3520ull*4304, head=16ull*3520*80;
    std::size_t offset=0;
    auto reserve=[&](std::size_t n) { auto o=offset; offset=(offset+n+255)&~std::size_t(255); return o; };
    auto hi=reserve(hidden*sizeof(float)),po=reserve(hidden*sizeof(float));
    auto fp=reserve(projection*sizeof(float)),ws=reserve(gemm_bytes);
    auto xhi=reserve(projection*sizeof(B));
    auto q=reserve(head*sizeof(B)),k=reserve(head*sizeof(B)),v=reserve(head*sizeof(B));
    auto ro=reserve(3520ull*36*sizeof(float2));
    bool compensated=p->compensation.any();
    auto xlo=reserve(compensated ? projection*sizeof(B):0);
    auto flo=reserve(compensated ? projection*sizeof(float):0);
    auto qlo=reserve(compensated ? head*sizeof(B):0);
    auto klo=reserve(compensated ? head*sizeof(B):0);
    auto vlo=reserve(compensated ? head*sizeof(B):0);
    detail::check(cudaMalloc(&p->storage,offset)); p->bytes=offset;
    auto ptr=[&](std::size_t o) { return static_cast<char*>(p->storage)+o; };
    p->hidden=reinterpret_cast<float*>(ptr(hi)); p->pos=reinterpret_cast<float*>(ptr(po));
    p->projected=reinterpret_cast<float*>(ptr(fp)); p->gemm_workspace=ptr(ws);
    p->xhi=reinterpret_cast<B*>(ptr(xhi));
    p->q=reinterpret_cast<B*>(ptr(q)); p->k=reinterpret_cast<B*>(ptr(k)); p->v=reinterpret_cast<B*>(ptr(v));
    p->rope=reinterpret_cast<float2*>(ptr(ro));
    if(compensated) {
        p->xlo=reinterpret_cast<B*>(ptr(xlo));
        p->projected_low=reinterpret_cast<float*>(ptr(flo));
        p->qlo=reinterpret_cast<B*>(ptr(qlo)); p->klo=reinterpret_cast<B*>(ptr(klo)); p->vlo=reinterpret_cast<B*>(ptr(vlo));
    }
    abi::DeviceSpec spec{}; int device{}; detail::check(cudaGetDevice(&device)); detail::check(host::probe_device(device,spec));
    abi::TargetProfile profile{}; profile.workspace_bytes=gemm_bytes;
    auto prepare=[&](ops::Bf16GemmPlan& plan,int n,int kdim,const B* x,const B* w) {
        detail::check(plan.prepare(spec,profile,{3520,n,kdim,kdim,kdim,n,true},x,w,p->projected,p->gemm_workspace,gemm_bytes));
    };
    prepare(p->patch,1152,1536,p->xhi,weights.patch.weight);
    prepare(p->qkv_plan,3456,1152,p->xhi,weights.blocks[0].qkv.weight);
    prepare(p->proj,1152,1152,p->xhi,weights.blocks[0].proj.weight);
    prepare(p->fc1,4304,1152,p->xhi,weights.blocks[0].fc1.weight);
    prepare(p->fc2,1152,4304,p->xhi,weights.blocks[0].fc2.weight);
    std::vector<int> indices(3520*4); std::vector<float> coefficients(3520*4);
    std::vector<float2> rope(3520*36);
    float frequencies[18];
    for(int j=0;j<18;++j) frequencies[j]=1.0f/std::pow(10000.0f,float(2*j)/36.0f);
    // torch.linspace on CPU computes the second half from the endpoint.
    auto lin=[](int i,int n) { float step=47.0f/float(n-1); return i<n/2 ? float(i)*step : std::fma(-float(n-i-1),step,47.0f); };
    for(int t=0;t<3520;++t) {
        int r=t/4/40*2+t%4/2,c=t/4%40*2+t%2;
        for(int j=0;j<36;++j) {
            float phase=(j<18 ? r:c)*frequencies[j%18];
            rope[t*36+j]={std::cos(phase),std::sin(phase)};
        }
        float y=lin(r,44),x=lin(c,80),dy=y-int(y),dx=x-int(x);
        int yl=int(y),yh=std::min(yl+1,47),xl=int(x),xh=std::min(xl+1,47);
        int ix[4]={yl*48+xl,yl*48+xh,yh*48+xl,yh*48+xh};
        float cs[4]={(1-dy)*(1-dx),(1-dy)*dx,dy*(1-dx),dy*dx};
        for(int j=0;j<4;++j) { indices[t*4+j]=ix[j]; coefficients[t*4+j]=cs[j]; }
    }
    detail::check(cudaMemcpy(p->rope,rope.data(),rope.size()*sizeof(float2),cudaMemcpyHostToDevice));
    int* di{}; float* dc{};
    try {
        detail::check(cudaMalloc(&di,indices.size()*sizeof(int))); detail::check(cudaMalloc(&dc,coefficients.size()*sizeof(float)));
        detail::check(cudaMemcpy(di,indices.data(),indices.size()*sizeof(int),cudaMemcpyHostToDevice));
        detail::check(cudaMemcpy(dc,coefficients.data(),coefficients.size()*sizeof(float),cudaMemcpyHostToDevice));
        position_kernel<<<(3520*1152+255)/256,256>>>(weights.pos_embed,di,dc,p->pos);
        detail::check(cudaDeviceSynchronize());
    } catch(...) { cudaFree(di); cudaFree(dc); throw; }
    detail::check(cudaFree(di)); detail::check(cudaFree(dc));
    impl_=std::move(p);
}
host::Status VitEncoder::forward(const B* patches,B* output,cudaStream_t s) {
    if(!impl_ || !patches || !output) return {host::StatusCode::kInvalidArgument,"ViT requires initialized weights and nonnull fixed-grid tensors"};
    auto& p=*impl_;
    const auto* projected=reinterpret_cast<const float2*>(p.projected);
    const auto* low=reinterpret_cast<const float2*>(p.projected_low);
    auto* hidden=reinterpret_cast<float2*>(p.hidden);
    constexpr int hidden_blocks=3520*576/256;
    auto block=[&](const VitBlockWeights& w,std::uint32_t layer) -> host::Status {
        const auto& masks=p.compensation;
        bool qkv=masks.qkv & layer,proj=masks.proj & layer;
        bool fc1=masks.fc1 & layer,fc2=masks.fc2 & layer;
        bool qk=masks.query_key & layer,pv=masks.probability_value & layer;
        auto linear=[&](const ops::Bf16GemmPlan& plan,VitLinear weights,bool compensated) {
            auto status=plan.run(p.xhi,weights.weight,p.projected,s);
            if(compensated && status) status=plan.run(p.xlo,weights.weight,p.projected_low,s);
            return status;
        };
        auto norm=[&](VitLinear weights,bool compensated) {
            if(compensated) launch_norm<float,true>(p.hidden,p.xhi,weights,3520,s,p.xlo);
            else launch_norm(p.hidden,p.xhi,weights,3520,s);
        };
        auto rope=[&]<bool Compensated> {
            constexpr int blocks=16*3520*20/256;
            if(qk || pv)
                rope_kernel<Compensated,true><<<blocks,256,0,s>>>(projected,low,w.qkv.bias,p.rope,p.q,p.k,p.v,p.qlo,p.klo,p.vlo);
            else
                rope_kernel<Compensated,false><<<blocks,256,0,s>>>(projected,low,w.qkv.bias,p.rope,p.q,p.k,p.v,nullptr,nullptr,nullptr);
        };
        auto attention=[&]<bool QK,bool PV> {
            tiled_attention<QK,PV><<<dim3(55,16),128,0,s>>>(p.q,p.k,p.v,p.qlo,p.klo,p.vlo,p.xhi,proj ? p.xlo:nullptr);
        };
        auto residual=[&](VitLinear weights,bool compensated) {
            if(compensated) add_residual<true><<<hidden_blocks,256,0,s>>>(projected,low,weights.bias,hidden);
            else add_residual<false><<<hidden_blocks,256,0,s>>>(projected,low,weights.bias,hidden);
        };
        auto gelu=[&]<bool Compensated> {
            constexpr int blocks=3520*2152/256;
            if(fc2) gelu_pytorch_tanh<Compensated,true><<<blocks,256,0,s>>>(projected,low,w.fc1.bias,p.xhi,p.xlo);
            else gelu_pytorch_tanh<Compensated,false><<<blocks,256,0,s>>>(projected,low,w.fc1.bias,p.xhi,nullptr);
        };

        norm(w.norm1,qkv);
        auto status=linear(p.qkv_plan,w.qkv,qkv); if(!status) return status;
        if(qkv) rope.operator()<true>(); else rope.operator()<false>();
        if(qk) {
            if(pv) attention.operator()<true,true>(); else attention.operator()<true,false>();
        } else {
            if(pv) attention.operator()<false,true>(); else attention.operator()<false,false>();
        }
        status=linear(p.proj,w.proj,proj); if(!status) return status;
        residual(w.proj,proj);
        norm(w.norm2,fc1);
        status=linear(p.fc1,w.fc1,fc1); if(!status) return status;
        if(fc1) gelu.operator()<true>(); else gelu.operator()<false>();
        status=linear(p.fc2,w.fc2,fc2); if(!status) return status;
        residual(w.fc2,fc2);
        return status;
    };
    // The plan was prepared with a 256-byte aligned input. Reuse activation
    // storage as a staging buffer only when the caller's view is less aligned.
    if(reinterpret_cast<std::uintptr_t>(patches)%256!=0) {
        auto st=cudaMemcpyAsync(p.xhi,patches,3520ull*1536*sizeof(B),cudaMemcpyDeviceToDevice,s);
        if(st!=cudaSuccess) return host::Status::cuda(st,"patch copy");
        patches=p.xhi;
    }
    auto status=p.patch.run(patches,p.w.patch.weight,p.projected,s); if(!status) return status;
    initialize_hidden<<<hidden_blocks,256,0,s>>>(projected,p.w.patch.bias,reinterpret_cast<const float2*>(p.pos),hidden);
    for(std::size_t i=0;i<p.w.blocks.size();++i) {
        const auto& w=p.w.blocks[i];
        status=block(w,1u<<i);
        if(!status) return status;
    }
    if(reinterpret_cast<std::uintptr_t>(output)%4==0)
        output_kernel<true><<<hidden_blocks,256,0,s>>>(hidden,output);
    else
        output_kernel<false><<<hidden_blocks,256,0,s>>>(hidden,output);
    return host::Status::cuda(cudaGetLastError(),"ViT output");
}
}
