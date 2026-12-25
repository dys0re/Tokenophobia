#include "cortex/ops/bf16/bf16_gemm.hpp"
#include <limits>
#include <cstdint>
#include <string>

namespace tp::ops {
namespace {
using host::Status; using host::StatusCode;
Status lt(cublasStatus_t s, const char* op) {
    return s == CUBLAS_STATUS_SUCCESS ? Status{} : Status{StatusCode::kCudaError, std::string(op)+": cuBLAS status "+std::to_string(s)};
}
unsigned alignment(const void* p) {
    auto v = reinterpret_cast<std::uintptr_t>(p);
    unsigned a = 1;
    while (a < 256 && (v & (2*a-1)) == 0) a *= 2;
    return a;
}
}
Bf16GemmPlan::~Bf16GemmPlan() {
    if (c_) cublasLtMatrixLayoutDestroy(c_);
    if (b_) cublasLtMatrixLayoutDestroy(b_);
    if (a_) cublasLtMatrixLayoutDestroy(a_);
    if (op_) cublasLtMatmulDescDestroy(op_);
    if (handle_) cublasLtDestroy(handle_);
}
Status Bf16GemmPlan::prepare(const abi::DeviceSpec& spec, const abi::TargetProfile& profile,
                            GemmShape s, const __nv_bfloat16* x, const __nv_bfloat16* w, void* y,
                            void* workspace, std::size_t bytes, cudaStream_t stream) {
    if (handle_ || !x || !w || !y || s.m <= 0 || s.n <= 0 || s.k <= 0 ||
        spec.sm_arch < 80 || !spec.bf16_tc || (bytes && (!workspace ||
        (reinterpret_cast<std::uintptr_t>(workspace)&255))) || bytes > profile.workspace_bytes)
        return {StatusCode::kInvalidArgument, "invalid GEMM preparation or already prepared"};
    if (!s.x_stride) s.x_stride=s.k;
    if (!s.w_stride) s.w_stride=s.k;
    if (!s.y_stride) s.y_stride=s.n;
    if (s.x_stride<s.k || s.w_stride<s.k || s.y_stride<s.n)
        return {StatusCode::kInvalidArgument,"invalid GEMM strides"};
    shape_=s; spec_=spec; workspace_=workspace; workspace_bytes_=bytes;
    align_x_=alignment(x); align_w_=alignment(w); align_y_=alignment(y);
    auto status=Status::cuda(cudaGetDevice(&ordinal_),"GEMM device"); if (!status) return status;
    cudaDeviceProp prop{};
    status=Status::cuda(cudaGetDeviceProperties(&prop,ordinal_),"GEMM properties"); if (!status) return status;
    if (static_cast<unsigned>(prop.major*10+prop.minor)!=spec.sm_arch ||
        static_cast<unsigned>(prop.multiProcessorCount)!=spec.sm_count || prop.totalGlobalMem!=spec.vram_bytes)
        return {StatusCode::kInvalidArgument,"DeviceSpec does not describe current device"};
#define TP_LT(call) do { status=lt((call),#call); if (!status) return status; } while (false)
    TP_LT(cublasLtCreate(&handle_));
    TP_LT(cublasLtMatmulDescCreate(&op_,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    TP_LT(cublasLtMatmulDescSetAttribute(op_,CUBLASLT_MATMUL_DESC_TRANSB,&trans,sizeof(trans)));
    TP_LT(cublasLtMatrixLayoutCreate(&a_,CUDA_R_16BF,s.m,s.k,s.x_stride));
    TP_LT(cublasLtMatrixLayoutCreate(&b_,CUDA_R_16BF,s.n,s.k,s.w_stride));
    TP_LT(cublasLtMatrixLayoutCreate(&c_,s.fp32_output?CUDA_R_32F:CUDA_R_16BF,s.m,s.n,s.y_stride));
    cublasLtOrder_t order=CUBLASLT_ORDER_ROW;
    for (auto layout : {a_,b_,c_}) {
        TP_LT(cublasLtMatrixLayoutSetAttribute(layout,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)));
    }
    cublasLtMatmulPreference_t pref{};
    TP_LT(cublasLtMatmulPreferenceCreate(&pref));
    // Preference has independent lifetime, including all failure paths.
    struct Guard { cublasLtMatmulPreference_t p; ~Guard(){ cublasLtMatmulPreferenceDestroy(p); } } guard{pref};
    TP_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes)));
    TP_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,&align_x_,sizeof(align_x_)));
    TP_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,&align_w_,sizeof(align_w_)));
    TP_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,&align_y_,sizeof(align_y_)));
    TP_LT(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,&align_y_,sizeof(align_y_)));
    constexpr int requested=32, repetitions=3;
    const int max_candidates=s.m>=512 ? requested : 16;
    cublasLtMatmulHeuristicResult_t results[requested]{};
    int count=0;
    TP_LT(cublasLtMatmulAlgoGetHeuristic(handle_,op_,a_,b_,c_,c_,pref,requested,results,&count));
    struct TimingEvents {
        cudaEvent_t begin{}, end{};
        ~TimingEvents() {
            if (end) cudaEventDestroy(end);
            if (begin) cudaEventDestroy(begin);
        }
    } events;
    status=Status::cuda(cudaEventCreate(&events.begin),"GEMM timing start");
    if (!status) return status;
    status=Status::cuda(cudaEventCreate(&events.end),"GEMM timing stop");
    if (!status) return status;
    const float alpha=1, beta=0;
    float best=std::numeric_limits<float>::infinity();
    for (int i=0, candidates=0;i<count && candidates<max_candidates;++i) {
        const auto& candidate=results[i];
        if (candidate.state!=CUBLAS_STATUS_SUCCESS || candidate.workspaceSize>bytes) continue;
        auto launch=[&] {
            return cublasLtMatmul(handle_,op_,&alpha,x,a_,w,b_,&beta,y,c_,y,c_,&candidate.algo,
                                  workspace,bytes,stream);
        };
        if (launch()!=CUBLAS_STATUS_SUCCESS) continue;
        ++candidates;
        status=Status::cuda(cudaEventRecord(events.begin,stream),"GEMM timing start record");
        if (!status) return status;
        bool verified=true;
        for (int rep=0;rep<repetitions;++rep) {
            if (launch()!=CUBLAS_STATUS_SUCCESS) {
                verified=false;
                break;
            }
        }
        status=Status::cuda(cudaEventRecord(events.end,stream),"GEMM timing stop record");
        if (!status) return status;
        status=Status::cuda(cudaEventSynchronize(events.end),"GEMM real-buffer trial");
        if (!status) return status;
        if (!verified) continue;
        float elapsed{};
        status=Status::cuda(cudaEventElapsedTime(&elapsed,events.begin,events.end),"GEMM timing elapsed");
        if (!status) return status;
        if (elapsed<best) {
            best=elapsed;
            algo_=candidate.algo;
        }
    }
    if (best<std::numeric_limits<float>::infinity()) {
        ready_=true;
        return {};
    }
    return {StatusCode::kInvalidPlan,"no working cuBLASLt heuristic within workspace budget"};
#undef TP_LT
}
Status Bf16GemmPlan::run(const __nv_bfloat16* x, const __nv_bfloat16* w, void* y, cudaStream_t stream) const {
    return run_with_workspace(x,w,y,workspace_,workspace_bytes_,stream);
}
Status Bf16GemmPlan::run_with_workspace(const __nv_bfloat16* x, const __nv_bfloat16* w, void* y,
                                       void* workspace, std::size_t bytes, cudaStream_t stream) const {
    if (!ready_ || !x || !w || !y || alignment(x)<align_x_ || alignment(w)<align_w_ || alignment(y)<align_y_)
        return {StatusCode::kInvalidPlan,"GEMM unprepared or buffer alignment drift"};
    if (bytes<workspace_bytes_ || (bytes && (!workspace || alignment(workspace)<256)))
        return {StatusCode::kInvalidPlan,"GEMM workspace too small or misaligned"};
    int current=-1; auto s=Status::cuda(cudaGetDevice(&current),"GEMM current device"); if (!s) return s;
    if (current!=ordinal_) return {StatusCode::kInvalidPlan,"GEMM plan used on another device"};
    const float alpha=1, beta=0;
    return lt(cublasLtMatmul(handle_,op_,&alpha,x,a_,w,b_,&beta,y,c_,y,c_,&algo_,workspace,workspace_bytes_,stream),"cached GEMM");
}
Status bf16_gemm(const Bf16GemmPlan& p,const __nv_bfloat16* x,const __nv_bfloat16* w,void* y,cudaStream_t s) {
    return p.run(x,w,y,s);
}
}
