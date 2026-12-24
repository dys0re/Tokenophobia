#include "cortex/gdn/gdn_ops.hpp"
#include "core/device/numeric.cuh"
#include <cassert>
#include <limits>

namespace tp::cortex::gdn {
namespace {
using tp::host::Status;
Status invalid(const char* message) { return {tp::host::StatusCode::kInvalidArgument, message}; }
__device__ float load(Weight w, std::size_t i) {
    return w.type == WeightType::BF16 ? __bfloat162float(static_cast<const __nv_bfloat16*>(w.data)[i])
                                    : static_cast<const float*>(w.data)[i];
}
template<bool Round>
__global__ void in_place_conv(const float* x, Weight w, const float* tail, float* y,
                            float* next, int T, int C, bool activation) {
    for (std::size_t c = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; c < std::size_t(C);
         c += std::size_t(gridDim.x)*blockDim.x) {
        float window[3] = {tail ? tail[c] : 0, tail ? tail[C+c] : 0, tail ? tail[2ull*C+c] : 0};
        for (int t=0; t<T; ++t) {
            const std::size_t i=std::size_t(t)*C+c;
            float current=x[i];
            float sum=0;
            for (int j=0; j<3; ++j) sum=__fadd_rn(sum,__fmul_rn(window[j],load(w,4*c+j)));
            sum=__fadd_rn(sum,__fmul_rn(current,load(w,4*c+3)));
            float value=activation ? sum*tp::device::sigmoid(sum) : sum;
            y[i]=Round ? __bfloat162float(__float2bfloat16_rn(value)) : value;
            window[0]=window[1]; window[1]=window[2]; window[2]=current;
        }
        for (int j=0; j<3; ++j)
            next[std::size_t(j)*C+c]=Round ? __bfloat162float(__float2bfloat16_rn(window[j])) : window[j];
    }
}
__device__ float round_bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template<bool Round>
__device__ void write_tail(const float* x,const float* tail,float* next,int T,int C,std::size_t c) {
    float history[3];
    for (int j=0; j<3; ++j) {
        int t=T-3+j;
        float val=t>=0 ? x[std::size_t(t)*C+c] : tail ? tail[std::size_t(t+3)*C+c] : 0;
        history[j]=Round ? round_bf16(val) : val;
    }
    for (int j=0; j<3; ++j) next[std::size_t(j)*C+c]=history[j];
}

// An aliased history is published by a second launch, after every tile has
// consumed its original values.
template<bool Round, bool TailOnly>
__global__ void conv_kernel(const float* x, Weight w, const float* tail, float* y,
                            float* next, int T, int C, bool activation) {
    for (std::size_t c = std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; c < std::size_t(C);
         c += std::size_t(gridDim.x)*blockDim.x) {
        if constexpr (TailOnly) {
            write_tail<Round>(x,tail,next,T,C,c);
        } else {
            float weights[4];
            for (int j=0; j<4; ++j) weights[j]=load(w,4*c+j);
            for (std::size_t tile=blockIdx.y; tile*4<std::size_t(T); tile+=gridDim.y) {
                for (int t=int(tile*4); t<T && std::size_t(t)<tile*4+4; ++t) {
                    float sum=0;
                    for (int j=0; j<4; ++j) {
                        int pos=t-3+j;
                        float val=pos>=0 ? x[std::size_t(pos)*C+c] : tail ? tail[std::size_t(pos+3)*C+c] : 0;
                        sum=__fadd_rn(sum,__fmul_rn(val,weights[j]));
                    }
                    float value=activation ? sum*tp::device::sigmoid(sum) : sum;
                    y[std::size_t(t)*C+c]=Round ? round_bf16(value) : value;
                }
            }
            if (next && blockIdx.y==0) write_tail<Round>(x,tail,next,T,C,c);
        }
    }
}
__global__ void gate_kernel(const float* a, const float* b, const float* al, const float* dt,
                            Diagnostics out, std::size_t n, int H) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<n;
         i+=std::size_t(gridDim.x)*blockDim.x) {
        float g=-expf(al[i%H])*tp::device::softplus(a[i]+dt[i%H]);
        float alpha=expf(g), beta=tp::device::sigmoid(b[i]);
        assert(isfinite(g) && g<=0 && alpha>=0 && alpha<=1 && beta>=0 && beta<=1);
        if (out.log_decay) out.log_decay[i]=g;
        if (out.alpha) out.alpha[i]=alpha;
        if (out.beta) out.beta[i]=beta;
    }
}
__global__ void norm_kernel(Sequence x, float* qo, float* ko) {
    Shape s=x.shape;
    for (std::size_t row=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
         row<std::size_t(s.tokens)*s.value_heads; row+=std::size_t(gridDim.x)*blockDim.x) {
        std::size_t t=row/s.value_heads, h=(row%s.value_heads)/(s.value_heads/s.key_heads);
        const float* q=x.q+t*(s.q_stride ? s.q_stride : std::size_t(s.key_heads)*s.key_dim)+h*s.key_dim;
        const float* k=x.k+t*(s.k_stride ? s.k_stride : std::size_t(s.key_heads)*s.key_dim)+h*s.key_dim;
        float qs=0,ks=0;
        for (int d=0; d<s.key_dim; ++d) { qs=__fadd_rn(qs,__fmul_rn(q[d],q[d])); ks=__fadd_rn(ks,__fmul_rn(k[d],k[d])); }
        float qn=sqrtf(qs+1e-6f), kn=sqrtf(ks+1e-6f), scale=sqrtf(float(s.key_dim));
        for (int d=0; d<s.key_dim; ++d) { qo[row*s.key_dim+d]=(q[d]/qn)/scale; ko[row*s.key_dim+d]=k[d]/kn; }
    }
}
__device__ float warp_sum(float sum) {
    for (int delta=16;delta;delta/=2) sum+=__shfl_down_sync(0xffffffff,sum,delta);
    return __shfl_sync(0xffffffff,sum,0);
}
__global__ void warp_norm(Sequence x, float* qo, float* ko) {
    Shape s=x.shape;
    const int lane=threadIdx.x%32;
    for (std::size_t row=std::size_t(blockIdx.x)*4+threadIdx.x/32;
         row<std::size_t(s.tokens)*s.value_heads; row+=std::size_t(gridDim.x)*4) {
        std::size_t t=row/s.value_heads,h=(row%s.value_heads)/(s.value_heads/s.key_heads);
        const float* q=x.q+t*(s.q_stride ? s.q_stride : std::size_t(s.key_heads)*128)+h*128;
        const float* k=x.k+t*(s.k_stride ? s.k_stride : std::size_t(s.key_heads)*128)+h*128;
        float qs=0,ks=0,qv[4],kv[4];
        #pragma unroll
        for (int d=0;d<4;++d) {
            qv[d]=q[lane+d*32]; kv[d]=k[lane+d*32];
            qs=fmaf(qv[d],qv[d],qs); ks=fmaf(kv[d],kv[d],ks);
        }
        float qi=rsqrtf(warp_sum(qs)+1e-6f)*(1.f/sqrtf(128.f));
        float ki=rsqrtf(warp_sum(ks)+1e-6f);
        #pragma unroll
        for (int d=0;d<4;++d) {
            qo[row*128+lane+d*32]=qv[d]*qi; ko[row*128+lane+d*32]=kv[d]*ki;
        }
    }
}
__global__ void sequential_kernel(Sequence x, const float* q, const float* k,
                                  const float* alpha, const float* beta, float* out, float* state) {
    const Shape s=x.shape;
    const std::size_t h=blockIdx.x, v=threadIdx.x;
    if (v>=std::size_t(s.value_dim)) return;
    for (int d=0; d<s.key_dim; ++d) {
        std::size_t i=(h*s.key_dim+d)*s.value_dim+v;
        state[i]=x.initial_state ? x.initial_state[i] : 0;
    }
    for (int t=0; t<s.tokens; ++t) {
        std::size_t row=std::size_t(t)*s.value_heads+h;
        float prediction=0;
        for (int d=0; d<s.key_dim; ++d) {
            std::size_t i=(h*s.key_dim+d)*s.value_dim+v;
            float decayed=state[i]*alpha[row]; state[i]=decayed;
            prediction=__fadd_rn(prediction,__fmul_rn(decayed,k[row*s.key_dim+d]));
        }
        float delta=(x.v[std::size_t(t)*(s.v_stride ? s.v_stride : std::size_t(s.value_heads)*s.value_dim)+h*s.value_dim+v]-prediction)*beta[row];
        float y=0;
        for (int d=0; d<s.key_dim; ++d) {
            std::size_t i=(h*s.key_dim+d)*s.value_dim+v;
            float value=__fadd_rn(state[i],__fmul_rn(k[row*s.key_dim+d],delta)); state[i]=value;
            y=__fadd_rn(y,__fmul_rn(value,q[row*s.key_dim+d]));
        }
        out[row*s.value_dim+v]=y;
    }
}
// Four lanes per value column split the key dimension. Each lane keeps
// its 32 state elements live across every token.
__global__ void small_m_kernel(Sequence x, const float* q, const float* k,
                               const float* alpha, const float* beta, float* out, float* state) {
    const auto s=x.shape;
    const std::size_t h=blockIdx.x;
    const int col=blockIdx.y*16+threadIdx.x%16;
    const int key_group=threadIdx.x/16;
    const std::size_t state_base=h*128*128+(key_group*128)+col;
    float values[32];
    #pragma unroll
    for (int d=0; d<32; ++d)
        values[d]=x.initial_state ? x.initial_state[state_base+d*512] : 0;
    for (int t=0; t<s.tokens; ++t) {
        const std::size_t row=std::size_t(t)*s.value_heads+h;
        float prediction=0, y=0;
        float decay=alpha[row];
        float keys[32];
        #pragma unroll
        for (int d=0; d<32; ++d) {
            keys[d]=k[row*128+4*d+key_group];
            values[d]*=decay;
            prediction=fmaf(values[d],keys[d],prediction);
        }
        __shared__ float partial[64];
        partial[threadIdx.x]=prediction;
        __syncthreads();
        prediction=(partial[threadIdx.x%16]+partial[16+threadIdx.x%16])+
                   (partial[32+threadIdx.x%16]+partial[48+threadIdx.x%16]);
        const std::size_t stride=s.v_stride ? s.v_stride : std::size_t(s.value_heads)*128;
        float delta=(x.v[std::size_t(t)*stride+h*128+col]-prediction)*beta[row];
        #pragma unroll
        for (int d=0; d<32; ++d) {
            values[d]=fmaf(keys[d],delta,values[d]);
            y=fmaf(values[d],q[row*128+4*d+key_group],y);
        }
        __syncthreads();
        partial[threadIdx.x]=y;
        __syncthreads();
        if (key_group==0)
            out[row*128+col]=(partial[threadIdx.x]+partial[16+threadIdx.x])+
                             (partial[32+threadIdx.x]+partial[48+threadIdx.x]);
        __syncthreads();
    }
    #pragma unroll
    for (int d=0; d<32; ++d) state[state_base+d*512]=values[d];
}
__global__ void gated_kernel(const float* core, const float* z, Weight w, float* out,
                             std::size_t rows, int D, float eps) {
    for (std::size_t r=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; r<rows;
         r+=std::size_t(gridDim.x)*blockDim.x) {
        float sum=0;
        for (int d=0; d<D; ++d) { float x=core[r*D+d]; sum=__fadd_rn(sum,__fmul_rn(x,x)); }
        float norm=sqrtf(sum/D+eps);
        for (int d=0; d<D; ++d) {
            std::size_t i=r*D+d;
            out[i]=(core[i]/norm)*load(w,d)*(z[i]*tp::device::sigmoid(z[i]));
        }
    }
}
__global__ void warp_gated(const float* core, const float* z, Weight w,
                           float* out, std::size_t rows, float eps) {
    int lane=threadIdx.x%32;
    for (std::size_t r=std::size_t(blockIdx.x)*4+threadIdx.x/32;r<rows;r+=std::size_t(gridDim.x)*4) {
        float sum=0,x[4];
        #pragma unroll
        for (int j=0;j<4;++j) {
            x[j]=core[r*128+lane+j*32]; sum=fmaf(x[j],x[j],sum);
        }
        float inv=rsqrtf(warp_sum(sum)/128+eps);
        #pragma unroll
        for (int j=0;j<4;++j) {
            int d=lane+j*32;
            std::size_t i=r*128+d;
            float gate=z[i];
            out[i]=(x[j]*inv)*load(w,d)*(gate*tp::device::sigmoid(gate));
        }
    }
}
unsigned blocks(std::size_t n) { return unsigned(n/128+bool(n%128) > 65535 ? 65535 : n/128+bool(n%128)); }
}
bool valid_shape(Shape s) {
    return s.tokens>=0 && s.key_heads>0 && s.value_heads>0 && s.value_heads%s.key_heads==0 &&
        s.value_heads<=65535 && s.key_dim>0 && s.key_dim<=128 && s.value_dim>0 && s.value_dim<=128 &&
        (!s.q_stride || s.q_stride>=std::size_t(s.key_heads)*s.key_dim) &&
        (!s.k_stride || s.k_stride>=std::size_t(s.key_heads)*s.key_dim) &&
        (!s.v_stride || s.v_stride>=std::size_t(s.value_heads)*s.value_dim);
}
std::size_t workspace_bytes(Shape s) {
    if (!valid_shape(s)) return 0;
    return std::size_t(s.tokens)*s.value_heads*(2ull*s.key_dim+3)*sizeof(float);
}
template<bool Round>
Status launch_conv(const float* x, Weight w, const float* tail, float* y, float* next,
                   int T, int C, bool activation, cudaStream_t stream) {
    if (T<0 || C<=0 || !w.data || !next || (T && (!x || !y))) return invalid("invalid causal conv1d");
    if (T && x==y) {
        in_place_conv<Round><<<blocks(C),128,0,stream>>>(x,w,tail,y,next,T,C,activation);
    } else if (!T) {
        conv_kernel<Round,true><<<blocks(C),128,0,stream>>>(x,w,tail,y,next,T,C,activation);
    } else {
        unsigned tiles=(unsigned(T)+3)/4;
        dim3 grid(blocks(C),tiles<65535 ? tiles : 65535);
        conv_kernel<Round,false><<<grid,128,0,stream>>>(x,w,tail,y,tail==next ? nullptr : next,T,C,activation);
        if (tail==next) {
            auto st=Status::cuda(cudaGetLastError(),"conv1d output"); if (!st) return st;
            conv_kernel<Round,true><<<blocks(C),128,0,stream>>>(x,w,tail,y,next,T,C,activation);
        }
    }
    return Status::cuda(cudaGetLastError(),"conv1d");
}
Status causal_conv1d(const float* x, Weight w, const float* tail, float* y, float* next,
                     int T, int C, bool activation, cudaStream_t stream) {
    return launch_conv<false>(x,w,tail,y,next,T,C,activation,stream);
}
Status causal_conv1d_bf16_boundary(const float* x, Weight w, const float* tail, float* y, float* next,
                                   int T, int C, bool activation, cudaStream_t stream) {
    return launch_conv<true>(x,w,tail,y,next,T,C,activation,stream);
}

Status gates(const float* a, const float* b, const float* al, const float* dt, Diagnostics out,
             int T, int H, cudaStream_t stream) {
    if (T<0 || H<=0 || !al || !dt || (T && (!a || !b))) return invalid("invalid gates");
    if (T) gate_kernel<<<blocks(std::size_t(T)*H),128,0,stream>>>(a,b,al,dt,out,std::size_t(T)*H,H);
    return Status::cuda(cudaGetLastError(),"gates");
}
Status normalize_qk(const Sequence& x, float* q, float* k, cudaStream_t stream) {
    if (!valid_shape(x.shape) || (x.shape.tokens && (!x.q || !x.k || !q || !k))) return invalid("invalid Q/K");
    if (x.shape.tokens) {
        const std::size_t rows=std::size_t(x.shape.tokens)*x.shape.value_heads;
        if (x.shape.key_dim==128 && x.shape.tokens>8)
            warp_norm<<<blocks(rows*32),128,0,stream>>>(x,q,k);
        else
            norm_kernel<<<blocks(rows),128,0,stream>>>(x,q,k);
    }
    return Status::cuda(cudaGetLastError(),"normalize Q/K");
}
Status sequential(const Sequence& x, float* out, float* state, void* workspace, std::size_t bytes,
                  Diagnostics diag, cudaStream_t stream) {
    Shape s=x.shape;
    if (!valid_shape(s) || !state || (s.tokens && (!workspace || bytes<workspace_bytes(s) || !out || !x.v)))
        return invalid("invalid sequential buffers/workspace");
    float* q=static_cast<float*>(workspace);
    std::size_t n=std::size_t(s.tokens)*s.value_heads;
    // Avoid pointer arithmetic on null for empty sequences.
    float* k=s.tokens ? q+n*s.key_dim : q;
    float* g=s.tokens ? k+n*s.key_dim : q;
    float* alpha=s.tokens ? g+n : q; float* beta=s.tokens ? alpha+n : q;
    if (s.tokens) {
        auto st=normalize_qk(x,q,k,stream); if (!st) return st;
        st=gates(x.a,x.b,x.A_log,x.dt_bias,{g,alpha,beta},s.tokens,s.value_heads,stream); if (!st) return st;
        float* dst[3]={diag.log_decay,diag.alpha,diag.beta}; float* src[3]={g,alpha,beta};
        for (int i=0;i<3;++i) if (dst[i]) {
            st=Status::cuda(cudaMemcpyAsync(dst[i],src[i],n*sizeof(float),cudaMemcpyDeviceToDevice,stream),"diagnostics"); if (!st) return st;
        }
    }
    if (s.tokens && s.tokens<=8 && s.key_dim==128 && s.value_dim==128)
        small_m_kernel<<<dim3(s.value_heads,8),64,0,stream>>>(x,q,k,alpha,beta,out,state);
    else
        sequential_kernel<<<s.value_heads,128,0,stream>>>(x,q,k,alpha,beta,out,state);
    return Status::cuda(cudaGetLastError(),"sequential GDN");
}
Status gated_rmsnorm(const float* core, const float* z, Weight w, float* out,
                     int rows, int D, float eps, cudaStream_t stream) {
    if (rows<0 || D<=0 || !(eps>0) || !w.data || (rows && (!core || !z || !out))) return invalid("invalid gated RMSNorm");
    if (rows) {
        if (D==128 && rows>256) warp_gated<<<blocks(std::size_t(rows)*32),128,0,stream>>>(core,z,w,out,rows,eps);
        else gated_kernel<<<blocks(rows),128,0,stream>>>(core,z,w,out,rows,D,eps);
    }
    return Status::cuda(cudaGetLastError(),"gated RMSNorm");
}
}  // namespace tp::cortex::gdn
