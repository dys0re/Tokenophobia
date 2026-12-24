#include "cortex/scan/gdn_scan.hpp"
#include "core/device/numeric.cuh"
#include <algorithm>
#include <mma.h>
#include <cstdint>

namespace tp::cortex::scan {
namespace {
using tp::host::Status;
Status invalid(const char* s) { return {tp::host::StatusCode::kInvalidArgument,s}; }
namespace mma = nvcuda::wmma;
using BF = __nv_bfloat16;
using Left = mma::fragment<mma::matrix_a,16,16,16,BF,mma::row_major>;
using Right = mma::fragment<mma::matrix_b,16,16,16,BF,mma::row_major>;
using Acc = mma::fragment<mma::accumulator,16,16,16,float>;

struct Matrix {
    BF* hi;
    BF* lo;
    __device__ void set(int i, float x) const {
        BF top=__float2bfloat16_rn(x);
        hi[i]=top;
        lo[i]=__float2bfloat16_rn(x-__bfloat162float(top));
    }
    __host__ __device__ Matrix offset(std::size_t n) const { return {hi+n,lo+n}; }
};

// Three products of the two BF16 components retain FP32 accumulation
// and avoid the FP16 exponent restriction on state and decay operands.
__device__ void multiply(Acc& acc, Matrix a, int lda, Matrix b, int ldb) {
    Left ah,al;
    Right bh,bl;
    mma::load_matrix_sync(ah,a.hi,lda);
    mma::load_matrix_sync(al,a.lo,lda);
    mma::load_matrix_sync(bh,b.hi,ldb);
    mma::load_matrix_sync(bl,b.lo,ldb);
    mma::mma_sync(acc,al,bh,acc);
    mma::mma_sync(acc,ah,bl,acc);
    mma::mma_sync(acc,ah,bh,acc);
}

struct Scratch {
    Matrix w, end_k, query, causal, correction, history;
    float* raw;
    float* decay;
};

__global__ void build_chunks(gdn::Sequence x, const float* q, const float* k,
                             const float* g, const float* beta, Scratch ws,
                             int C, int K, int V) {
    const auto s=x.shape;
    const int t=threadIdx.x, h=blockIdx.y, start=blockIdx.x*C, L=min(C,s.tokens-start);
    const std::size_t chunk=std::size_t(blockIdx.x)*s.value_heads+h;
    Matrix w=ws.w.offset(chunk*C*K), ek=ws.end_k.offset(chunk*C*K);
    Matrix query=ws.query.offset(chunk*C*K), causal=ws.causal.offset(chunk*C*C);
    float* u=ws.raw+chunk*C*(V+(C==64 ? K : 0));
    // Accumulate in double; every exponent is a nonpositive log interval.
    __shared__ double gamma[64];
    __shared__ float prefix[64], end[64], gate[64];
    extern __shared__ float lower[];
    float* solved=lower+C*C;
    if (t==0) {
        double sum=0;
        for (int i=0;i<L;++i) {
            sum+=g[std::size_t(start+i)*s.value_heads+h];
            gamma[i]=sum;
        }
        ws.decay[chunk]=expf(float(sum));
    }
    __syncthreads();
    if (t<C) {
        prefix[t]=t<L ? expf(float(gamma[t])) : 0;
        end[t]=t<L ? expf(float(gamma[L-1]-gamma[t])) : 0;
        gate[t]=t<L ? beta[std::size_t(start+t)*s.value_heads+h] : 0;
    }
    __syncthreads();
    for (int ij=t/32;ij<C*C;ij+=blockDim.x/32) {
        const int i=ij/C,j=ij%C;
        const auto ri=(std::size_t(start+i)*s.value_heads+h)*s.key_dim;
        const auto rj=(std::size_t(start+j)*s.value_heads+h)*s.key_dim;
        float kk=0,qk=0;
        if (i<L && j<=i) {
            for (int d=t%32; d<s.key_dim; d+=32) {
                float key=k[rj+d];
                kk=fmaf(k[ri+d],key,kk);
                qk=fmaf(q[ri+d],key,qk);
            }
            for (int delta=16; delta; delta/=2) {
                kk+=__shfl_down_sync(0xffffffff,kk,delta);
                qk+=__shfl_down_sync(0xffffffff,qk,delta);
            }
        }
        if (t%32==0) {
            float decay=i<L && j<=i ? expf(float(gamma[i]-gamma[j])) : 0;
            lower[ij]=j<i ? gate[i]*decay*kk : 0;
            causal.set(ij,decay*qk);
        }
    }
    const std::size_t vstride=s.v_stride ? s.v_stride : std::size_t(s.value_heads)*s.value_dim;
    for (int i=t;i<C*K;i+=blockDim.x) {
        const int row=i/K,d=i%K;
        std::size_t off=(std::size_t(start+row)*s.value_heads+h)*s.key_dim+d;
        ek.set(d*C+row,row<L && d<s.key_dim ? end[row]*k[off] : 0);
        query.set(i,row<L && d<s.key_dim ? prefix[row]*q[off] : 0);
    }
    __syncthreads();
    // Each thread exclusively owns one K and one V column.
    float* wfp=C==32 ? solved : u+C*V;
    float* ufp=C==32 ? solved+C*K : u;
    for (int i=0;i<C;++i) {
        const std::size_t row=std::size_t(start+i)*s.value_heads+h;
        if (t<K) {
            float value=i<L && t<s.key_dim ? gate[i]*prefix[i]*k[row*s.key_dim+t] : 0;
            for (int j=0;j<i && i<L;++j) value=fmaf(-lower[i*C+j],wfp[j*K+t],value);
            wfp[i*K+t]=value;
            w.set(i*K+t,value);
        }
        if (t<V) {
            float value=i<L && t<s.value_dim ? gate[i]*x.v[std::size_t(start+i)*vstride+h*s.value_dim+t] : 0;
            for (int j=0;j<i && i<L;++j) value=fmaf(-lower[i*C+j],ufp[j*V+t],value);
            ufp[i*V+t]=value;
            if (C==32) u[i*V+t]=value;
        }
    }
}

using RightCol = mma::fragment<mma::matrix_b,16,16,16,BF,mma::col_major>;
__device__ void chunk_dot(Acc& acc, const Left& ah, const Left& al,
                          const RightCol& bh, const RightCol& bl) {
    mma::mma_sync(acc,al,bh,acc);
    mma::mma_sync(acc,ah,bl,acc);
    mma::mma_sync(acc,ah,bh,acc);
}

__global__ void build_chunks32(gdn::Sequence x, gdn::Diagnostics diagnostics, Scratch ws) {
    constexpr int C=32,K=128,V=128;
    const auto s=x.shape;
    const int t=threadIdx.x,h=blockIdx.y,start=blockIdx.x*C,L=min(C,s.tokens-start);
    const std::size_t id=std::size_t(blockIdx.x)*s.value_heads+h;
    Matrix w=ws.w.offset(id*C*K), ek=ws.end_k.offset(id*C*K);
    Matrix query=ws.query.offset(id*C*K), causal=ws.causal.offset(id*C*C);
    float* raw=ws.raw+id*C*V;
    // Two packed matrices and a padded transpose that reuses the Q region.
    __shared__ __align__(32) BF normalized[4*C*K+2*C];
    __shared__ __align__(32) float kk[C*C],qk[C*C];
    __shared__ double gamma[C];
    __shared__ float prefix[C],end[C],gate[C];
    if (t<L) {
        std::size_t row=std::size_t(start+t)*s.value_heads+h;
        float g=-expf(x.A_log[h])*tp::device::softplus(x.a[row]+x.dt_bias[h]);
        float beta=tp::device::sigmoid(x.b[row]);
        gamma[t]=g; gate[t]=beta;
        if (diagnostics.log_decay) diagnostics.log_decay[row]=g;
        if (diagnostics.alpha) diagnostics.alpha[row]=expf(g);
        if (diagnostics.beta) diagnostics.beta[row]=beta;
    } else if (t<C) {
        gate[t]=0;
    }
    __syncthreads();
    if (!t) {
        double total=0;
        for (int i=0;i<L;++i) {
            total+=gamma[i];
            gamma[i]=total;
        }
        ws.decay[id]=expf(float(total));
    }
    __syncthreads();
    if (t<C) {
        prefix[t]=t<L ? expf(float(gamma[t])) : 0;
        end[t]=t<L ? expf(float(gamma[L-1]-gamma[t])) : 0;
    }
    __syncthreads();
    Matrix sk{normalized,normalized+C*K};
    Matrix sq=sk.offset(2*C*K);
    const int kh=h/(s.value_heads/s.key_heads),lane=t%32;
    const std::size_t qs=s.q_stride ? s.q_stride : std::size_t(s.key_heads)*K;
    const std::size_t ks=s.k_stride ? s.k_stride : std::size_t(s.key_heads)*K;
    for (int r=t/32;r<C;r+=4) {
        const std::size_t token=std::size_t(start+r);
        float qv[4]={},kv[4]={},qsum=0,ksum=0;
        if (r<L) {
            #pragma unroll
            for (int j=0;j<4;++j) {
                int d=lane+32*j;
                qv[j]=x.q[token*qs+kh*K+d];
                kv[j]=x.k[token*ks+kh*K+d];
                qsum=fmaf(qv[j],qv[j],qsum);
                ksum=fmaf(kv[j],kv[j],ksum);
            }
        }
        for (int delta=16;delta;delta/=2) {
            qsum+=__shfl_down_sync(0xffffffff,qsum,delta);
            ksum+=__shfl_down_sync(0xffffffff,ksum,delta);
        }
        float qi=rsqrtf(__shfl_sync(0xffffffff,qsum,0)+1e-6f)*(1.f/sqrtf(128.f));
        float ki=rsqrtf(__shfl_sync(0xffffffff,ksum,0)+1e-6f);
        #pragma unroll
        for (int j=0;j<4;++j) {
            int i=r*K+lane+32*j;
            sk.set(i,kv[j]*ki);
            sq.set(i,qv[j]*qi);
            query.set(i,qv[j]*qi*prefix[r]);
        }
    }
    __syncthreads();
    int warp=t/32;
    int row=(warp/2)*16,col=(warp%2)*16;
    if (col<=row) {
        Acc a,b;
        mma::fill_fragment(a,0.f); mma::fill_fragment(b,0.f);
        #pragma unroll
        for (int d=0;d<K;d+=16) {
            Left kh,kl,qh,ql;
            RightCol rh,rl;
            mma::load_matrix_sync(kh,sk.hi+row*K+d,K);
            mma::load_matrix_sync(kl,sk.lo+row*K+d,K);
            mma::load_matrix_sync(qh,sq.hi+row*K+d,K);
            mma::load_matrix_sync(ql,sq.lo+row*K+d,K);
            mma::load_matrix_sync(rh,sk.hi+col*K+d,K);
            mma::load_matrix_sync(rl,sk.lo+col*K+d,K);
            chunk_dot(a,kh,kl,rh,rl);
            chunk_dot(b,qh,ql,rh,rl);
        }
        mma::store_matrix_sync(kk+row*C+col,a,C,mma::mem_row_major);
        mma::store_matrix_sync(qk+row*C+col,b,C,mma::mem_row_major);
    }
    __syncthreads();
    for (int i=t;i<C*C;i+=blockDim.x) {
        const int r=i/C,j=i%C;
        const bool active=r<L && j<=r;
        float decay=active ? expf(float(gamma[r]-gamma[j])) : 0;
        kk[i]=active && j<r ? gate[r]*decay*kk[i] : 0;
        causal.set(i,active ? decay*qk[i] : 0);
    }
    // Read the key rows coalesced, then transpose the weighted end keys
    // for the state-update GEMM. The packed query tile is now dead.
    float* transposed=reinterpret_cast<float*>(sq.hi);
    __syncthreads();
    for (int i=t;i<K*C;i+=blockDim.x) {
        const int d=i%K,r=i/K;
        float key=__bfloat162float(sk.hi[i])+__bfloat162float(sk.lo[i]);
        transposed[r*(K+1)+d]=end[r]*key;
    }
    __syncthreads();
    for (int i=t;i<K*C;i+=blockDim.x) ek.set(i,transposed[(i%C)*(K+1)+i/C]);
    // Invert the unit-lower matrix once, then apply it to all K/V
    // columns with two tensor-core products.
    Matrix inverse{reinterpret_cast<BF*>(qk),reinterpret_cast<BF*>(qk)+C*C};
    if (t<C) {
        float solved[C];
        #pragma unroll
        for (int i=0;i<C;++i) {
            float v=i==t ? 1.f : 0.f;
            #pragma unroll
            for (int j=0;j<i;++j) v=fmaf(-kk[i*C+j],solved[j],v);
            solved[i]=v;
            inverse.set(i*C+t,v);
        }
    }
    __syncthreads();
    const std::size_t stride=s.v_stride ? s.v_stride : std::size_t(s.value_heads)*V;
    Matrix wrhs{normalized,normalized+C*K},urhs=wrhs.offset(2*C*K);
    for (int i=t;i<C*K;i+=blockDim.x) {
        int r=i/K,d=i%K;
        std::size_t token=std::size_t(start+r);
        float key=__bfloat162float(sk.hi[i])+__bfloat162float(sk.lo[i]);
        wrhs.set(i,gate[r]*prefix[r]*key);
        urhs.set(i,r<L ? gate[r]*x.v[token*stride+h*V+d] : 0);
    }
    __syncthreads();
    row=(warp/2)*16;
    col=(warp%2)*16;
    for (int d=col;d<K;d+=32) {
        Acc pred,value;
        mma::fill_fragment(pred,0.f); mma::fill_fragment(value,0.f);
        #pragma unroll
        for (int j=0;j<C;j+=16) {
            Matrix a=inverse.offset(row*C+j);
            multiply(pred,a,C,wrhs.offset(j*K+d),K);
            multiply(value,a,C,urhs.offset(j*V+d),V);
        }
        mma::store_matrix_sync(raw+row*V+d,value,V,mma::mem_row_major);
        mma::store_matrix_sync(kk+warp*256,pred,16,mma::mem_row_major);
        __syncwarp();
        for (int i=t%32;i<256;i+=32)
            w.set((row+i/16)*K+d+i%16,kk[warp*256+i]);
        __syncwarp();
    }
}
template<bool Model>
__global__ void carry_chunks(gdn::Sequence x, float* final, Scratch ws, int chunks,
                             int chunk_size, int key_dim, int value_dim) {
    const int C=Model ? 32 : chunk_size,K=Model ? 128 : key_dim,V=Model ? 128 : value_dim;
    const auto s=x.shape;
    const int h=blockIdx.x, col=blockIdx.y*16, t=threadIdx.x, warp=t/32;
    // State is owned by this CTA for the whole recurrence. Shared memory
    // stages its packed GEMM operands and its exact FP32 final writeback.
    __shared__ __align__(32) BF shi[128*16],slo[128*16],uhi[64*16],ulo[64*16];
    __shared__ __align__(32) float corr[64*16];
    Matrix state{shi,slo}, update{uhi,ulo};
    // Each warp owns two 16x16 state fragments for a full 128x16 tile.
    Acc live[2];
    for (int i=0;i<2;++i) mma::fill_fragment(live[i],0.f);
    __shared__ __align__(32) float sf[128*16];
    for (int i=t;i<K*16;i+=blockDim.x) {
        const int d=i/16,v=col+i%16;
        float value=d<s.key_dim && v<s.value_dim && x.initial_state
            ? x.initial_state[(std::size_t(h)*s.key_dim+d)*s.value_dim+v] : 0;
        state.set(i,value);
        sf[i]=value;
    }
    __syncthreads();
    for (int group=0;group<2;++group) {
        int d=(warp+4*group)*16;
        if (d<K) mma::load_matrix_sync(live[group],sf+d*16,16,mma::mem_row_major);
    }
    for (int c=0;c<chunks;++c) {
        const std::size_t id=std::size_t(c)*s.value_heads+h;
        Matrix history=ws.history.offset(id*K*V+col), delta=ws.correction.offset(id*C*V+col);
        for (int i=t*8;i<K*16;i+=blockDim.x*8) {
            const int dst=(i/16)*V+i%16;
            *reinterpret_cast<uint4*>(history.hi+dst)=*reinterpret_cast<const uint4*>(state.hi+i);
            *reinterpret_cast<uint4*>(history.lo+dst)=*reinterpret_cast<const uint4*>(state.lo+i);
        }
        if (warp*16<C) {
            Acc prediction;
            mma::fill_fragment(prediction,0.f);
            Matrix w=ws.w.offset((id*C+warp*16)*K);
            for (int d=0;d<K;d+=16) multiply(prediction,w.offset(d),K,state.offset(d*16),16);
            mma::store_matrix_sync(corr+warp*256,prediction,16,mma::mem_row_major);
        }
        __syncthreads();
        const float* raw=ws.raw+id*C*(V+(C==64 ? K : 0))+col;
        for (int i=t*4;i<C*16;i+=blockDim.x*4) {
            const int dst=(i/16)*V+i%16;
            float4 r=*reinterpret_cast<const float4*>(raw+dst);
            float4 p=*reinterpret_cast<const float4*>(corr+i);
            update.set(i,r.x-p.x); update.set(i+1,r.y-p.y);
            update.set(i+2,r.z-p.z); update.set(i+3,r.w-p.w);
            *reinterpret_cast<uint2*>(delta.hi+dst)=*reinterpret_cast<const uint2*>(update.hi+i);
            *reinterpret_cast<uint2*>(delta.lo+dst)=*reinterpret_cast<const uint2*>(update.lo+i);
        }
        __syncthreads();
        float decay=ws.decay[id];
        for (int group=0;group<2;++group) {
            int d=(warp+4*group)*16;
            if (d<K) {
                for (int e=0;e<live[group].num_elements;++e) live[group].x[e]*=decay;
                Matrix key=ws.end_k.offset((id*K+d)*C);
                for (int j=0;j<C;j+=16) multiply(live[group],key.offset(j),C,update.offset(j*16),16);
                mma::store_matrix_sync(sf+d*16,live[group],16,mma::mem_row_major);
            }
        }
        __syncthreads();
        if (c+1<chunks)
            for (int i=t;i<K*16;i+=blockDim.x) state.set(i,sf[i]);
        __syncthreads();
    }
    for (int i=t;i<K*16;i+=blockDim.x) {
        int d=i/16,v=col+i%16;
        if (d<s.key_dim && v<s.value_dim)
            final[(std::size_t(h)*s.key_dim+d)*s.value_dim+v]=sf[i];
    }
}

template<bool Model>
__global__ void reconstruct(gdn::Shape s, float* out, Scratch ws, int chunk_size, int key_dim, int value_dim) {
    const int C=Model ? 32 : chunk_size,K=Model ? 128 : key_dim,V=Model ? 128 : value_dim;
    const int start=blockIdx.x*C,h=blockIdx.y,warp=threadIdx.x/32;
    const int row=(warp/2)*16, col=blockIdx.z*32+(warp%2)*16;
    const std::size_t id=std::size_t(blockIdx.x)*s.value_heads+h;
    __shared__ __align__(32) float result[4*256];
    for (int i=row;i<C;i+=32) {
        if (col<V) {
            Acc y;
            mma::fill_fragment(y,0.f);
            Matrix q=ws.query.offset((id*C+i)*K), state=ws.history.offset(id*K*V+col);
            Matrix p=ws.causal.offset((id*C+i)*C), u=ws.correction.offset(id*C*V+col);
            for (int d=0;d<K;d+=16) multiply(y,q.offset(d),K,state.offset(d*V),V);
            for (int j=0;j<=i && j<C;j+=16) multiply(y,p.offset(j),C,u.offset(j*V),V);
            mma::store_matrix_sync(result+warp*256,y,16,mma::mem_row_major);
            __syncwarp();
            for (int e=threadIdx.x%32;e<256;e+=32) {
                int t=start+i+e/16,v=col+e%16;
                if (t<s.tokens && v<s.value_dim)
                    out[(std::size_t(t)*s.value_heads+h)*s.value_dim+v]=result[warp*256+e];
            }
            __syncwarp();
        }
    }
}

struct Layout {
    int K, V, chunks;
    std::size_t count;
    bool model;
    Layout(gdn::Shape s,int C)
        : K((s.key_dim+15)/16*16),V((s.value_dim+15)/16*16),
          chunks(s.tokens/C+bool(s.tokens%C)),count(std::size_t(chunks)*s.value_heads),
          model(C==32 && s.key_dim==128 && s.value_dim==128) {}
};
__device__ float load(gdn::Weight w, std::size_t i) {
    return w.type==gdn::WeightType::BF16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(w.data)[i]) : static_cast<const float*>(w.data)[i];
}
__device__ float fp8(std::uint8_t x) {
    int e=(x>>3)&15, m=x&7;
    float v=e ? ldexpf(1+float(m)/8,e-7) : ldexpf(float(m),-9);
    return (x&128) ? -v : v;
}
__global__ void norm_input(Layer0Input x, gdn::Weight w, float* out) {
    for (int t=blockIdx.x;t<x.tokens;t+=gridDim.x) {
        float sum=0;
        for (int d=0;d<x.hidden_dim;++d) { float v=x.hidden[std::size_t(t)*x.hidden_dim+d]; sum=__fadd_rn(sum,__fmul_rn(v,v)); }
        float norm=sqrtf(sum/x.hidden_dim+1e-6f);
        for (int d=0;d<x.hidden_dim;++d) out[std::size_t(t)*x.hidden_dim+d]=(x.hidden[std::size_t(t)*x.hidden_dim+d]/norm)*(load(w,d)+1);
    }
}
// Generic small-M GEMM: each thread owns one output, accumulates FP32 in
// increasing K order. No architecture-specific instructions or library workspace.
__global__ void nv_gemm(const float* x, int T, int stride, NVFP4Weight w, float* out) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(T)*w.rows;i+=std::size_t(gridDim.x)*blockDim.x) {
        std::size_t t=i/w.rows,r=i%w.rows;
        float sum=0;
        for (int c=0;c<w.columns;++c) {
            std::size_t wi=r*w.columns+c;
            unsigned code=(w.packed[wi/2]>>((wi%2)*4))&15;
            float weight=tp::device::decode_e2m1(code)*(fp8(w.scales[wi/16])*(*w.scale_2));
            sum=__fadd_rn(sum,__fmul_rn(x[t*stride+c],weight));
        }
        out[i]=sum;
    }
}
__global__ void dense_gemm(const float* x, int T, int stride, int columns, gdn::Weight w, float* out) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(T)*32;i+=std::size_t(gridDim.x)*blockDim.x) {
        float sum=0;
        for (int c=0;c<columns;++c) sum=__fadd_rn(sum,__fmul_rn(x[(i/32)*stride+c],load(w,(i%32)*columns+c)));
        out[i]=sum;
    }
}
__global__ void residual(const float* hidden, const float* proj, float* out, int T, int stride, int rows) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<std::size_t(T)*rows;i+=std::size_t(gridDim.x)*blockDim.x)
        out[i]=hidden[(i/rows)*stride+i%rows]+proj[i];
}
// A_log/dt_bias may be BF16 in checkpoints; convert into fixed scratch.
__global__ void gate_weights(gdn::Weight a, gdn::Weight dt, float* out) {
    int i=threadIdx.x; if (i<32) { out[i]=load(a,i); out[32+i]=load(dt,i); }
}
unsigned blocks(std::size_t n) { return unsigned(std::min<std::size_t>((n+127)/128,65535)); }
bool nv_valid(NVFP4Weight w) { return w.packed && w.scales && w.scale_2 && w.rows>0 && w.columns>0 && w.columns%16==0; }
}
std::size_t workspace_bytes(gdn::Shape s, int C) {
    if (!gdn::valid_shape(s) || (C!=32 && C!=64)) return 0;
    Layout l(s,C);
    const std::size_t elements=C*(3*l.K+C+2*l.V+(C==64 ? l.K : 0))+l.K*l.V+1;
    // WMMA requires 32-byte alignment even when the caller supplies a
    // merely float-aligned workspace (as permitted by the public contract).
    return (l.model ? 0 : gdn::workspace_bytes(s))+32+l.count*elements*sizeof(float);
}
Status chunkwise(const gdn::Sequence& x, float* out, float* state, void* workspace, std::size_t bytes,
                 int C, gdn::Diagnostics diag, cudaStream_t stream) {
    const auto s=x.shape;
    std::size_t required=workspace_bytes(s,C);
    if (!required || !workspace || bytes<required || !state ||
        (s.tokens && (!out || !x.q || !x.k || !x.v || !x.a || !x.b || !x.A_log || !x.dt_bias)))
        return invalid("invalid scan shape/buffers/workspace");
    if (!s.tokens) return gdn::sequential(x,out,state,workspace,bytes,diag,stream);

    Layout l(s,C);
    auto* q=static_cast<float*>(workspace);
    float *k=nullptr,*g=nullptr,*beta=nullptr;
    auto address=reinterpret_cast<std::uintptr_t>(workspace);
    Status st;
    if (!l.model) {
        std::size_t n=std::size_t(s.tokens)*s.value_heads;
        k=q+n*s.key_dim;
        g=k+n*s.key_dim;
        float* alpha=g+n;
        beta=alpha+n;
        st=gdn::normalize_qk(x,q,k,stream); if (!st) return st;
        st=gdn::gates(x.a,x.b,x.A_log,x.dt_bias,{g,alpha,beta},s.tokens,s.value_heads,stream); if (!st) return st;
        float* dst[3]={diag.log_decay,diag.alpha,diag.beta}; float* src[3]={g,alpha,beta};
        for (int i=0;i<3;++i) if (dst[i]) {
            st=Status::cuda(cudaMemcpyAsync(dst[i],src[i],n*sizeof(float),cudaMemcpyDeviceToDevice,stream),"scan diagnostics"); if (!st) return st;
        }
        address=reinterpret_cast<std::uintptr_t>(beta+n);
    }

    auto* cursor=reinterpret_cast<BF*>((address+31)&~std::uintptr_t{31});
    auto take=[&](int elements) {
        std::size_t size=l.count*elements;
        Matrix m{cursor,cursor+size};
        cursor+=2*size;
        return m;
    };
    Scratch ws{take(C*l.K),take(C*l.K),take(C*l.K),take(C*C),take(C*l.V),take(l.K*l.V),
               reinterpret_cast<float*>(cursor),nullptr};
    ws.decay=ws.raw+l.count*C*(l.V+(C==64 ? l.K : 0));
    dim3 chunks(l.chunks,s.value_heads);
    unsigned shared=(C*C+(C==32 ? C*(l.K+l.V) : 0))*sizeof(float);
    if (l.model)
        build_chunks32<<<chunks,128,0,stream>>>(x,diag,ws);
    else
        build_chunks<<<chunks,128,shared,stream>>>(x,q,k,g,beta,ws,C,l.K,l.V);
    st=Status::cuda(cudaGetLastError(),"build WY chunks"); if (!st) return st;
    dim3 tiles(s.value_heads,l.V/16);
    if (l.model)
        carry_chunks<true><<<tiles,128,0,stream>>>(x,state,ws,l.chunks,C,l.K,l.V);
    else
        carry_chunks<false><<<tiles,128,0,stream>>>(x,state,ws,l.chunks,C,l.K,l.V);
    st=Status::cuda(cudaGetLastError(),"carry WY state"); if (!st) return st;
    chunks.z=(l.V+31)/32;
    if (l.model) reconstruct<true><<<chunks,128,0,stream>>>(s,out,ws,C,l.K,l.V);
    else reconstruct<false><<<chunks,128,0,stream>>>(s,out,ws,C,l.K,l.V);
    return Status::cuda(cudaGetLastError(),"reconstruct WY output");
}
std::size_t layer0_workspace_bytes(int T, int C) {
    auto bytes=workspace_bytes({T,16,32,128,128},C);
    return bytes ? bytes+64*sizeof(float) : 0;
}
Status layer0(const Layer0Input& x, const Layer0Weights& w, const Layer0Output& y, Mode mode,
              void* workspace, std::size_t bytes, int C, cudaStream_t stream) {
    std::size_t required=layer0_workspace_bytes(x.tokens,C);
    if (!required || !workspace || bytes<required || x.tokens<=0 || x.hidden_dim<=0 || !x.hidden ||
        !nv_valid(w.qkv) || !nv_valid(w.z) || !nv_valid(w.out) || w.qkv.rows!=8192 || w.z.rows!=4096 ||
        w.qkv.columns!=w.z.columns || w.qkv.columns>x.hidden_dim || w.out.columns!=4096 || w.out.rows>x.hidden_dim ||
        !w.input_norm.data || !w.conv.data || !w.gated_norm.data || !w.a.data || !w.b.data || !w.A_log.data || !w.dt_bias.data ||
        !y.normalized || !y.qkv_projection || !y.z_projection || !y.a || !y.b || !y.conv_output || !y.conv_tail ||
        !y.core_output || !y.final_state || !y.gated_output || !y.output_projection || !y.residual_output)
        return invalid("invalid layer0 contract");
    norm_input<<<std::min(x.tokens,65535),1,0,stream>>>(x,w.input_norm,y.normalized);
    nv_gemm<<<blocks(std::size_t(x.tokens)*8192),128,0,stream>>>(y.normalized,x.tokens,x.hidden_dim,w.qkv,y.qkv_projection);
    nv_gemm<<<blocks(std::size_t(x.tokens)*4096),128,0,stream>>>(y.normalized,x.tokens,x.hidden_dim,w.z,y.z_projection);
    dense_gemm<<<blocks(std::size_t(x.tokens)*32),128,0,stream>>>(y.normalized,x.tokens,x.hidden_dim,w.qkv.columns,w.a,y.a);
    dense_gemm<<<blocks(std::size_t(x.tokens)*32),128,0,stream>>>(y.normalized,x.tokens,x.hidden_dim,w.qkv.columns,w.b,y.b);
    auto st=Status::cuda(cudaGetLastError(),"layer0 projections"); if (!st) return st;
    st=gdn::causal_conv1d(y.qkv_projection,w.conv,x.initial_tail,y.conv_output,y.conv_tail,x.tokens,8192,true,stream); if (!st) return st;
    float* converted=static_cast<float*>(workspace);
    gate_weights<<<1,32,0,stream>>>(w.A_log,w.dt_bias,converted);
    gdn::Sequence seq{{x.tokens,16,32,128,128,8192,8192,8192},y.conv_output,y.conv_output+2048,y.conv_output+4096,
                      y.a,y.b,converted,converted+32,x.initial_state};
    void* scratch=converted+64; std::size_t scratch_bytes=bytes-64*sizeof(float);
    st=mode==Mode::Sequential ? gdn::sequential(seq,y.core_output,y.final_state,scratch,scratch_bytes,{},stream)
                            : chunkwise(seq,y.core_output,y.final_state,scratch,scratch_bytes,C,{},stream);
    if (!st) return st;
    st=gdn::gated_rmsnorm(y.core_output,y.z_projection,w.gated_norm,y.gated_output,x.tokens*32,128,1e-6f,stream); if (!st) return st;
    nv_gemm<<<blocks(std::size_t(x.tokens)*w.out.rows),128,0,stream>>>(y.gated_output,x.tokens,4096,w.out,y.output_projection);
    residual<<<blocks(std::size_t(x.tokens)*w.out.rows),128,0,stream>>>(x.hidden,y.output_projection,y.residual_output,x.tokens,x.hidden_dim,w.out.rows);
    return Status::cuda(cudaGetLastError(),"layer0 output");
}
}  // namespace tp::cortex::scan
