#include "cortex/attention/full_attention.hpp"
#include "cortex/ops/norm/norm_ops.hpp"
#include "cortex/ops/rope/rope_ops.hpp"
#include "core/device/primitives.cuh"
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <limits>

namespace tp::cortex::attention {
namespace {
using tp::device::to_fp32;
using tp::device::to_bf16;
using tp::host::Status;
using tp::host::StatusCode;
__global__ void split(const __nv_bfloat16* x, __nv_bfloat16* q,
    __nv_bfloat16* gate, std::size_t n, int dim) {
    for (std::size_t i = tp::device::index_64(blockIdx.x,blockDim.x,threadIdx.x);
         i < n; i += std::size_t(gridDim.x)*blockDim.x) {
        std::size_t src = (i/dim)*(2*std::size_t(dim))+i%dim;
        q[i] = x[src]; gate[i] = x[src+dim];
    }
}
__global__ void gate_kernel(const __nv_bfloat16* x, const __nv_bfloat16* g,
    __nv_bfloat16* out, std::size_t n) {
    for (std::size_t i = tp::device::index_64(blockIdx.x,blockDim.x,threadIdx.x);
         i < n; i += std::size_t(gridDim.x)*blockDim.x)
        out[i] = to_bf16(to_fp32(x[i])*tp::device::sigmoid(to_fp32(g[i])));
}
// One block per Q head/token; each lane retains one FP32 output channel.
// Both softmax statistics and the dot product are FP32, without score storage.
__global__ void attend(const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, __nv_bfloat16* out, int past) {
    int t = blockIdx.x/16, h = blockIdx.x%16, d = threadIdx.x;
    auto qi = tp::device::index_64(blockIdx.x,256,d);
    float query = to_fp32(q[qi]);
    float m = -CUDART_INF_F, l = 0, acc = 0;
    for (int s = 0; s <= past+t; ++s) {
        auto ki = (std::uint64_t(s)*4+h/4)*256+d;
        float score = tp::device::block_reduce_sum(query*to_fp32(k[ki]))*(1.f/16.f);
        // Every warp must consume the broadcast before the next iteration
        // reuses the reduction primitive's shared scratch.
        __syncthreads();
        float next_m = fmaxf(m,score);
        float a = expf(m-next_m), b = expf(score-next_m);
        acc = acc*a + b*to_fp32(v[ki]);
        l = l*a+b; m = next_m;
    }
    out[qi] = to_bf16(acc/l);
}
__global__ void residual(const __nv_bfloat16* input, const __nv_bfloat16* proj,
    __nv_bfloat16* out, int rows, int hidden, std::size_t n) {
    for (std::size_t i = tp::device::index_64(blockIdx.x,blockDim.x,threadIdx.x);
         i < n; i += std::size_t(gridDim.x)*blockDim.x)
        out[i] = to_bf16(to_fp32(input[(i/rows)*hidden+i%rows])+to_fp32(proj[i]));
}
unsigned blocks(std::size_t n) { return static_cast<unsigned>(std::min<std::size_t>(65535, n/256+(n%256 != 0))); }
Status blas(cublasStatus_t s) {
    return s == CUBLAS_STATUS_SUCCESS ? Status{} : Status{StatusCode::kCudaError,"cuBLAS error " + std::to_string(static_cast<int>(s))};
}
}
Status split_q_gate_bf16(const __nv_bfloat16* x, __nv_bfloat16* q, __nv_bfloat16* g,
    int tokens, int heads, int dim, cudaStream_t stream) {
    if (!x || !q || !g || x == q || x == g || q == g || tokens <= 0 || heads <= 0 || dim <= 0)
        return {StatusCode::kInvalidArgument,"invalid Q/Gate split"};
    std::size_t n = std::size_t(tokens)*heads*dim;
    split<<<blocks(n),256,0,stream>>>(x,q,g,n,dim);
    return Status::cuda(cudaGetLastError(),"Q/Gate split");
}
Status apply_output_gate_bf16(const __nv_bfloat16* x, const __nv_bfloat16* g,
    __nv_bfloat16* out, std::size_t n, cudaStream_t stream) {
    if (!x || !g || !out || !n) return {StatusCode::kInvalidArgument,"invalid output gate"};
    gate_kernel<<<blocks(n),256,0,stream>>>(x,g,out,n);
    return Status::cuda(cudaGetLastError(),"output gate");
}
Status causal_gqa_bf16(const __nv_bfloat16* q, const __nv_bfloat16* k,
    const __nv_bfloat16* v, __nv_bfloat16* out, int tokens, int past,
    FullAttnKVCache cache, cudaStream_t stream) {
    if (!q || !k || !v || !out || !cache.k || !cache.v || tokens <= 0 || past < 0 ||
        cache.max_seq_len < tokens || past > cache.max_seq_len-tokens || tokens > 2147483647/16)
        return {StatusCode::kInvalidArgument,"invalid attention/cache extent"};
    auto offset = std::size_t(past)*1024, bytes = std::size_t(tokens)*1024*sizeof(__nv_bfloat16);
    auto s = Status::cuda(cudaMemcpyAsync(cache.k+offset,k,bytes,cudaMemcpyDeviceToDevice,stream),"K cache append");
    if (!s) return s;
    s = Status::cuda(cudaMemcpyAsync(cache.v+offset,v,bytes,cudaMemcpyDeviceToDevice,stream),"V cache append");
    if (!s) return s;
    attend<<<tokens*16,256,0,stream>>>(q,cache.k,cache.v,out,past);
    return Status::cuda(cudaGetLastError(),"causal GQA");
}
Status linear_bf16(cublasHandle_t handle, const __nv_bfloat16* x,
    const __nv_bfloat16* w, __nv_bfloat16* out, int tokens, int in_cols,
    int out_cols, int stride, cudaStream_t stream) {
    if (!handle || !x || !w || !out || tokens <= 0 || in_cols <= 0 || out_cols <= 0 || stride < in_cols)
        return {StatusCode::kInvalidArgument,"invalid linear projection"};
    auto s = blas(cublasSetStream(handle,stream)); if (!s) return s;
    s = blas(cublasSetPointerMode(handle,CUBLAS_POINTER_MODE_HOST)); if (!s) return s;
    const float alpha = 1, beta = 0;
    return blas(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,out_cols,tokens,in_cols,
        &alpha,w,CUDA_R_16BF,in_cols,x,CUDA_R_16BF,stride,&beta,out,CUDA_R_16BF,out_cols,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
std::size_t full_attn_workspace_bytes(int tokens, int hidden) {
    if (tokens <= 0 || hidden <= 0) return 0;
    const std::size_t width = std::size_t(hidden)+8192+4096+4096+1024+1024+4096+4096;
    if (std::size_t(tokens) > std::numeric_limits<std::size_t>::max()/sizeof(__nv_bfloat16)/width) return 0;
    return std::size_t(tokens)*width*sizeof(__nv_bfloat16);
}
Status full_attn_layer_forward(FullAttnWorkspace ws, cublasHandle_t handle,
    const FullAttnLayerWeights& w, const tp::abi::PositionPlan& positions,
    FullAttnKVCache cache, const __nv_bfloat16* input, __nv_bfloat16* projection,
    __nv_bfloat16* result, int tokens, int past, cudaStream_t stream, FullAttnDiagnostics* diag) {
    const auto needed = full_attn_workspace_bytes(tokens,w.hidden_dim);
    if (!needed || !ws.data || ws.bytes < needed || reinterpret_cast<std::uintptr_t>(ws.data)%alignof(__nv_bfloat16) ||
        !handle || !input || !projection || !result || !w.input_layernorm || !w.q_proj || !w.k_proj ||
        !w.v_proj || !w.q_norm || !w.k_norm || !w.o_proj || w.in_cols <= 0 || w.in_cols > w.hidden_dim ||
        w.o_rows <= 0 || w.o_rows > w.hidden_dim || tokens > 2147483647/16 ||
        !std::isfinite(w.eps) || w.eps <= 0 || !cache.k || !cache.v || past < 0 ||
        cache.max_seq_len < tokens || past > cache.max_seq_len-tokens || positions.count < static_cast<unsigned>(tokens) ||
        !positions.positions_t || !positions.positions_h || !positions.positions_w)
        return {StatusCode::kInvalidArgument,"invalid full attention layer arguments/workspace"};
    auto cursor = static_cast<__nv_bfloat16*>(ws.data);
    auto take = [&](int width) { auto p = cursor; cursor += std::size_t(tokens)*width; return p; };
    auto nx=take(w.hidden_dim), qg=take(8192), q=take(4096), g=take(4096);
    auto k=take(1024), v=take(1024), context=take(4096), gated=take(4096);
    using norm::NormWeightMode;
    auto s = norm::rmsnorm_bf16(input,w.input_layernorm,nx,tokens,w.hidden_dim,w.eps,NormWeightMode::WeightOffsetPlusOne,stream);
    if (!s) return s;
    s=linear_bf16(handle,nx,w.q_proj,qg,tokens,w.in_cols,8192,w.hidden_dim,stream); if (!s) return s;
    s=linear_bf16(handle,nx,w.k_proj,k,tokens,w.in_cols,1024,w.hidden_dim,stream); if (!s) return s;
    s=linear_bf16(handle,nx,w.v_proj,v,tokens,w.in_cols,1024,w.hidden_dim,stream); if (!s) return s;
    s=split_q_gate_bf16(qg,q,g,tokens,16,256,stream); if (!s) return s;
    s=norm::rmsnorm_bf16(q,w.q_norm,q,tokens*16,256,w.eps,NormWeightMode::WeightOffsetPlusOne,stream); if (!s) return s;
    s=norm::rmsnorm_bf16(k,w.k_norm,k,tokens*4,256,w.eps,NormWeightMode::WeightOffsetPlusOne,stream); if (!s) return s;
    s=rope::mrope_bf16(q,q,tokens,16,positions,stream); if (!s) return s;
    s=rope::mrope_bf16(k,k,tokens,4,positions,stream); if (!s) return s;
    s=causal_gqa_bf16(q,k,v,context,tokens,past,cache,stream); if (!s) return s;
    s=apply_output_gate_bf16(context,g,gated,std::size_t(tokens)*4096,stream); if (!s) return s;
    s=linear_bf16(handle,gated,w.o_proj,projection,tokens,4096,w.o_rows,4096,stream); if (!s) return s;
    std::size_t n = std::size_t(tokens)*w.o_rows;
    residual<<<blocks(n),256,0,stream>>>(input,projection,result,w.o_rows,w.hidden_dim,n);
    if (diag) *diag = {nx,q,k,context,gated};
    return Status::cuda(cudaGetLastError(),"attention residual");
}
}
