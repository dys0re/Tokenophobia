#include "cortex/scan/gdn_scan.hpp"
#include "core/device/numeric.cuh"
#include <algorithm>

namespace tp::cortex::scan {
namespace {
using tp::host::Status;
Status invalid(const char* s) { return {tp::host::StatusCode::kInvalidArgument,s}; }
__global__ void wy_kernel(gdn::Sequence x, const float* q, const float* k,
                         const float* g, const float* beta, float* W, float* U,
                         float* out, float* state, int C) {
    __shared__ float M[64*64];
    // Double cumulative sums prevent subtractive cancellation of long/extreme
    // log decays. exp arguments are always <=0; exp(Gamma) may safely underflow.
    __shared__ double gamma[64];
    const auto s=x.shape;
    const int d=threadIdx.x;
    const std::size_t h=blockIdx.x;
    float* w=W+h*C*s.key_dim;
    float* u=U+h*C*s.value_dim;
    for (std::size_t i=d; i<std::size_t(s.key_dim)*s.value_dim; i+=blockDim.x)
        state[h*s.key_dim*s.value_dim+i]=x.initial_state ? x.initial_state[h*s.key_dim*s.value_dim+i] : 0;
    __syncthreads();
    for (int start=0; start<s.tokens;) {
        int L=min(C,s.tokens-start);
        if (d==0) {
            double sum=0;
            for (int i=0;i<L;++i) { sum+=g[std::size_t(start+i)*s.value_heads+h]; gamma[i]=sum; }
        }
        __syncthreads();
        for (int ij=d;ij<L*L;ij+=blockDim.x) {
            int i=ij/L,j=ij%L;
            float dot=0;
            if (j<i) for (int a=0;a<s.key_dim;++a)
                dot=__fadd_rn(dot,__fmul_rn(k[(std::size_t(start+i)*s.value_heads+h)*s.key_dim+a],
                                            k[(std::size_t(start+j)*s.value_heads+h)*s.key_dim+a]));
            M[i*C+j]=j<i ? beta[std::size_t(start+i)*s.value_heads+h]*float(exp(gamma[i]-gamma[j]))*dot : 0;
        }
        __syncthreads();
        // Unit-lower triangular forward substitution, independently per K/V column.
        for (int i=0;i<L;++i) {
            std::size_t row=std::size_t(start+i)*s.value_heads+h;
            if (d<s.key_dim) {
                float value=beta[row]*float(exp(gamma[i]))*k[row*s.key_dim+d];
                for (int j=0;j<i;++j) value=__fsub_rn(value,__fmul_rn(M[i*C+j],w[j*s.key_dim+d]));
                w[i*s.key_dim+d]=value;
            }
            if (d<s.value_dim) {
                float value=beta[row]*x.v[std::size_t(start+i)*(s.v_stride ? s.v_stride : std::size_t(s.value_heads)*s.value_dim)+h*s.value_dim+d];
                for (int j=0;j<i;++j) value=__fsub_rn(value,__fmul_rn(M[i*C+j],u[j*s.value_dim+d]));
                u[i*s.value_dim+d]=value;
            }
            __syncthreads();
        }
        if (d<s.value_dim) for (int i=0;i<L;++i) {
            float prediction=0;
            for (int a=0;a<s.key_dim;++a)
                prediction=__fadd_rn(prediction,__fmul_rn(w[i*s.key_dim+a],state[(h*s.key_dim+a)*s.value_dim+d]));
            u[i*s.value_dim+d]-=prediction;
        }
        __syncthreads();
        // Reuse triangular scratch for the causal QK output coefficients.
        for (int ij=d;ij<L*L;ij+=blockDim.x) {
            int i=ij/L,j=ij%L;
            float dot=0;
            if (j<=i) for (int a=0;a<s.key_dim;++a)
                dot=__fadd_rn(dot,__fmul_rn(q[(std::size_t(start+i)*s.value_heads+h)*s.key_dim+a],
                                            k[(std::size_t(start+j)*s.value_heads+h)*s.key_dim+a]));
            M[i*C+j]=j<=i ? float(exp(gamma[i]-gamma[j]))*dot : 0;
        }
        __syncthreads();
        if (d<s.value_dim) {
            for (int i=0;i<L;++i) {
                std::size_t row=std::size_t(start+i)*s.value_heads+h;
                float value=0;
                for (int a=0;a<s.key_dim;++a)
                    value=__fadd_rn(value,__fmul_rn(q[row*s.key_dim+a],state[(h*s.key_dim+a)*s.value_dim+d]));
                value*=float(exp(gamma[i]));
                for (int j=0;j<=i;++j) value=__fadd_rn(value,__fmul_rn(M[i*C+j],u[j*s.value_dim+d]));
                out[row*s.value_dim+d]=value;
            }
            for (int a=0;a<s.key_dim;++a) {
                std::size_t index=(h*s.key_dim+a)*s.value_dim+d;
                float value=float(exp(gamma[L-1]))*state[index];
                for (int j=0;j<L;++j) {
                    float key=float(exp(gamma[L-1]-gamma[j]))*k[(std::size_t(start+j)*s.value_heads+h)*s.key_dim+a];
                    value=__fadd_rn(value,__fmul_rn(key,u[j*s.value_dim+d]));
                }
                state[index]=value;
            }
        }
        __syncthreads();
        start+=L;
    }
}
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
    return gdn::workspace_bytes(s)+std::size_t(s.value_heads)*C*(s.key_dim+s.value_dim)*sizeof(float);
}
Status chunkwise(const gdn::Sequence& x, float* out, float* state, void* workspace, std::size_t bytes,
                 int C, gdn::Diagnostics diag, cudaStream_t stream) {
    auto s=x.shape; std::size_t required=workspace_bytes(s,C);
    if (!required || !workspace || bytes<required || !state || (s.tokens && (!out || !x.v))) return invalid("invalid scan shape/buffers/workspace");
    auto* q=static_cast<float*>(workspace);
    std::size_t n=std::size_t(s.tokens)*s.value_heads;
    float* k=q+n*s.key_dim; float* g=k+n*s.key_dim; float* alpha=g+n; float* beta=alpha+n;
    float* W=beta+n; float* U=W+std::size_t(s.value_heads)*C*s.key_dim;
    if (s.tokens) {
        auto st=gdn::normalize_qk(x,q,k,stream); if (!st) return st;
        st=gdn::gates(x.a,x.b,x.A_log,x.dt_bias,{g,alpha,beta},s.tokens,s.value_heads,stream); if (!st) return st;
        float* dst[3]={diag.log_decay,diag.alpha,diag.beta}; float* src[3]={g,alpha,beta};
        for (int i=0;i<3;++i) if (dst[i]) {
            st=Status::cuda(cudaMemcpyAsync(dst[i],src[i],n*sizeof(float),cudaMemcpyDeviceToDevice,stream),"scan diagnostics"); if (!st) return st;
        }
    }
    wy_kernel<<<s.value_heads,128,0,stream>>>(x,q,k,g,beta,W,U,out,state,C);
    return Status::cuda(cudaGetLastError(),"WY delta scan");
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
