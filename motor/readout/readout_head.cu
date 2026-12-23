#include "motor/readout/readout_head.hpp"
#include "core/host/device_probe.hpp"
#include <array>
#include <cstring>
#include <math_constants.h>

namespace tp::motor {
namespace {
constexpr std::size_t weight_bytes=std::size_t(248320)*4096*2;
constexpr std::size_t chunk_bytes=std::size_t(3880)*4096*2;
constexpr std::size_t workspace_bytes=16*1024*1024;
host::Status invalid(const char* m) { return {host::StatusCode::kInvalidArgument,m}; }
abi::ReadoutDescriptor desc(abi::ReadoutKind kind,const void* weights,const void* ids,unsigned n) {
    abi::ReadoutDescriptor d{};
    d.weights=reinterpret_cast<abi::DeviceAddr>(weights); d.token_ids=reinterpret_cast<abi::DeviceAddr>(ids);
    d.hidden_dim=4096; d.output_dim=n; d.row_stride=4096; d.output_stride=n;
    d.kind=kind; d.semantics=abi::ScoreSemantics::RawLogits; d.weight_dtype=abi::DType::BF16; d.output_dtype=abi::DType::FP32; return d;
}
__device__ HeadResult empty_result() { return {abi::kInvalidToken,abi::kInvalidToken,-CUDART_INF_F}; }
__device__ HeadResult best(HeadResult a,HeadResult b) {
    return b.best_logit>a.best_logit || (b.best_logit==a.best_logit && b.best_compact_idx<a.best_compact_idx)?b:a;
}
__global__ void init_results(HeadResult* out,int m) { int i=int(threadIdx.x); if(i<m) out[i]=empty_result(); }
__global__ void merge_chunk(const float* logits,int rows,unsigned base,const unsigned* ids,const unsigned* mask,HeadResult* out) {
    HeadResult r=empty_result();
    int count=ids?512:rows;
    for(int i=int(threadIdx.x);i<count;i+=int(blockDim.x)) {
        unsigned token=ids?ids[i]:base+unsigned(i);
        if(token<base || token>=base+unsigned(rows) || (ids && mask && !((mask[i/32]>>(i%32))&1))) continue;
        float v=logits[std::size_t(blockIdx.x)*rows+token-base];
        if(!isnan(v)) r=best(r,{static_cast<unsigned>(i)+(ids?0:base),token,v});
    }
    __shared__ HeadResult shared[128]; shared[threadIdx.x]=r; __syncthreads();
    for(int step=64;step;step/=2) { if(threadIdx.x<unsigned(step)) shared[threadIdx.x]=best(shared[threadIdx.x],shared[threadIdx.x+step]); __syncthreads(); }
    if(threadIdx.x==0) out[blockIdx.x]=best(out[blockIdx.x],shared[0]);
}
}
#define TP_CUDA(call) do { auto status=host::Status::cuda((call),#call); if(!status) return status; } while(false)
struct CompactLexiconReadout::Impl {
    __nv_bfloat16* weights=nullptr; unsigned* ids=nullptr; void* scratch=nullptr;
    int max_m=0; bool own=false; std::size_t bytes=0;
    ~Impl() { if(scratch && own) cudaFree(scratch); if(ids) cudaFree(ids); if(weights) cudaFree(weights); }
};
CompactLexiconReadout::CompactLexiconReadout() = default;
CompactLexiconReadout::~CompactLexiconReadout() = default;
host::Status CompactLexiconReadout::initialize(const MotorLexicon& lex,int max_m,void* workspace,std::size_t bytes) {
    if(impl_ || !lex.ready() || max_m<1 || max_m>16 || (workspace && bytes<compact_head_workspace_bytes(max_m,512))) return invalid("invalid compact initialization");
    auto p=std::make_unique<Impl>(); p->max_m=max_m; p->bytes=compact_head_workspace_bytes(max_m,512);
    TP_CUDA(cudaMalloc(&p->weights,lex.weights.size()*2)); TP_CUDA(cudaMalloc(&p->ids,512*4));
    TP_CUDA(cudaMemcpy(p->weights,lex.weights.data(),lex.weights.size()*2,cudaMemcpyHostToDevice));
    TP_CUDA(cudaMemcpy(p->ids,lex.local_to_global.data(),512*4,cudaMemcpyHostToDevice));
    if(workspace) p->scratch=workspace;
    else { TP_CUDA(cudaMalloc(&p->scratch,p->bytes)); p->own=true; }
    impl_=std::move(p); return {};
}
abi::ReadoutDescriptor CompactLexiconReadout::descriptor() const { return desc(kind(),impl_?impl_->weights:nullptr,impl_?impl_->ids:nullptr,512); }
std::size_t CompactLexiconReadout::gpu_scratch_bytes() const { return impl_?impl_->bytes:0; }
host::Status CompactLexiconReadout::execute(const __nv_bfloat16* x,int m,const unsigned* mask,HeadResult* out,float* logits,cudaStream_t stream) {
    if(!impl_ || m<1 || m>impl_->max_m) return invalid("compact head not initialized or batch out of range");
    return compact_head({impl_->weights,impl_->ids,512,4096},x,m,mask,out,impl_->scratch,impl_->bytes,logits,stream);
}
struct FullVocabularyReadout::Impl {
    abi::ResidencyPolicy policy{}; int max_m=0; bool restricted=false;
    __nv_bfloat16* resident=nullptr; __nv_bfloat16* chunks[2]{};
    const __nv_bfloat16* host=nullptr; bool own_host=false;
    unsigned* ids=nullptr; float* logits=nullptr; void* workspace=nullptr;
    std::array<std::unique_ptr<ops::Bf16GemmPlan>,16> plans;
    cudaStream_t copy=nullptr,compute=nullptr;
    cudaEvent_t loaded[2]{},used[2]{},ready=nullptr,done=nullptr;
    std::size_t bytes=0;
    ~Impl() {
        if(compute) cudaStreamSynchronize(compute);
        if(copy) cudaStreamSynchronize(copy);
        for(auto& plan:plans) plan.reset();
        for(int i=0;i<2;++i) { if(loaded[i]) cudaEventDestroy(loaded[i]); if(used[i]) cudaEventDestroy(used[i]); if(chunks[i]) cudaFree(chunks[i]); }
        if(ready) cudaEventDestroy(ready);
        if(done) cudaEventDestroy(done);
        if(copy) cudaStreamDestroy(copy);
        if(compute) cudaStreamDestroy(compute);
        if(resident) cudaFree(resident);
        if(ids) cudaFree(ids);
        if(logits) cudaFree(logits);
        if(workspace) cudaFree(workspace);
        if(own_host) cudaFreeHost(const_cast<__nv_bfloat16*>(host));
    }
};
FullVocabularyReadout::FullVocabularyReadout() = default;
FullVocabularyReadout::~FullVocabularyReadout() = default;
host::Status FullVocabularyReadout::initialize(const MotorLexicon& lex,const __nv_bfloat16* source,abi::ResidencyPolicy policy,int max_m,bool pinned) {
    if(impl_ || !lex.ready() || !source || max_m<1 || max_m>16 || (policy!=abi::ResidencyPolicy::CompactOnly && policy!=abi::ResidencyPolicy::FullLmHeadResident)) return invalid("invalid full readout initialization");
    auto p=std::make_unique<Impl>(); p->policy=policy; p->max_m=max_m;
    int n=policy==abi::ResidencyPolicy::CompactOnly?chunk_rows:248320;
    TP_CUDA(cudaMalloc(&p->workspace,workspace_bytes)); TP_CUDA(cudaMalloc(&p->ids,512*4));
    TP_CUDA(cudaMemcpy(p->ids,lex.local_to_global.data(),512*4,cudaMemcpyHostToDevice));
    TP_CUDA(cudaMalloc(&p->logits,std::size_t(max_m)*n*4));
    p->bytes=workspace_bytes+512*4+std::size_t(max_m)*n*4;
    if(policy==abi::ResidencyPolicy::FullLmHeadResident) {
        TP_CUDA(cudaMalloc(&p->resident,weight_bytes)); TP_CUDA(cudaMemcpy(p->resident,source,weight_bytes,cudaMemcpyHostToDevice));
    } else {
        if(pinned) {
            cudaPointerAttributes a{}; TP_CUDA(cudaPointerGetAttributes(&a,source));
            if(a.type!=cudaMemoryTypeHost) return invalid("caller source is not host-pinned");
            p->host=source;
        } else {
            __nv_bfloat16* h=nullptr; TP_CUDA(cudaHostAlloc(&h,weight_bytes,cudaHostAllocDefault)); p->host=h; p->own_host=true;
            std::memcpy(h,source,weight_bytes);
        }
        TP_CUDA(cudaStreamCreateWithFlags(&p->copy,cudaStreamNonBlocking));
        TP_CUDA(cudaStreamCreateWithFlags(&p->compute,cudaStreamNonBlocking));
        TP_CUDA(cudaEventCreateWithFlags(&p->ready,cudaEventDisableTiming));
        TP_CUDA(cudaEventCreateWithFlags(&p->done,cudaEventDisableTiming));
        for(int i=0;i<2;++i) {
            TP_CUDA(cudaMalloc(&p->chunks[i],chunk_bytes));
            TP_CUDA(cudaEventCreateWithFlags(&p->loaded[i],cudaEventDisableTiming)); TP_CUDA(cudaEventCreateWithFlags(&p->used[i],cudaEventDisableTiming));
            TP_CUDA(cudaEventRecord(p->used[i],p->compute));
        }
        p->bytes+=2*chunk_bytes;
        TP_CUDA(cudaMemcpyAsync(p->chunks[0],p->host,chunk_bytes,cudaMemcpyHostToDevice,p->compute));
    }
    abi::DeviceSpec spec{}; int ordinal=0; TP_CUDA(cudaGetDevice(&ordinal)); auto status=host::probe_device(ordinal,spec); if(!status) return status;
    abi::TargetProfile profile{}; profile.workspace_bytes=workspace_bytes;
    struct Warm { __nv_bfloat16* x=nullptr; ~Warm() { if(x) cudaFree(x); } } warm;
    TP_CUDA(cudaMalloc(&warm.x,std::size_t(max_m)*4096*2)); TP_CUDA(cudaMemsetAsync(warm.x,0,std::size_t(max_m)*4096*2,p->compute));
    for(int m=1;m<=max_m;++m) {
        p->plans[m-1]=std::make_unique<ops::Bf16GemmPlan>();
        status=p->plans[m-1]->prepare(spec,profile,{m,n,4096,4096,4096,n,true},warm.x,p->resident?p->resident:p->chunks[0],p->logits,p->workspace,workspace_bytes,p->compute);
        if(!status) return status;
    }
    impl_=std::move(p); return {};
}
void FullVocabularyReadout::set_compact_restricted(bool enabled) { if(impl_) impl_->restricted=enabled; }
abi::ReadoutDescriptor FullVocabularyReadout::descriptor() const {
    auto d=desc(kind(),impl_?impl_->resident:nullptr,impl_ && impl_->restricted?impl_->ids:nullptr,248320);
    if(impl_) { d.auxiliary=reinterpret_cast<abi::DeviceAddr>(impl_->workspace); d.flags=static_cast<unsigned>(impl_->policy); }
    return d;
}
std::size_t FullVocabularyReadout::gpu_scratch_bytes() const { return impl_?impl_->bytes:0; }
host::Status FullVocabularyReadout::execute(const __nv_bfloat16* x,int m,const unsigned* mask,HeadResult* out,float* optional,cudaStream_t stream) {
    if(!impl_ || !x || !out || m<1 || m>impl_->max_m) return invalid("invalid full head execution");
    auto& p=*impl_; const unsigned* ids=p.restricted?p.ids:nullptr;
    if(mask && !p.restricted) return invalid("compact mask requires compact-restricted mode");
    if(p.resident) {
        auto status=full_lm_head(*p.plans[m-1],x,p.resident,p.logits,ids,512,mask,out,stream); if(!status) return status;
        if(optional) TP_CUDA(cudaMemcpyAsync(optional,p.logits,std::size_t(m)*248320*4,cudaMemcpyDeviceToDevice,stream));
        return {};
    }
    TP_CUDA(cudaEventRecord(p.ready,stream)); TP_CUDA(cudaStreamWaitEvent(p.compute,p.ready));
    init_results<<<1,32,0,p.compute>>>(out,m); TP_CUDA(cudaGetLastError());
    for(int i=0;i<64;++i) {
        int b=i%2;
        TP_CUDA(cudaStreamWaitEvent(p.copy,p.used[b]));
        TP_CUDA(cudaMemcpyAsync(p.chunks[b],p.host+std::size_t(i)*chunk_rows*4096,chunk_bytes,cudaMemcpyHostToDevice,p.copy));
        TP_CUDA(cudaEventRecord(p.loaded[b],p.copy)); TP_CUDA(cudaStreamWaitEvent(p.compute,p.loaded[b]));
        auto status=p.plans[m-1]->run(x,p.chunks[b],p.logits,p.compute); if(!status) return status;
        merge_chunk<<<m,128,0,p.compute>>>(p.logits,chunk_rows,unsigned(i*chunk_rows),ids,mask,out); TP_CUDA(cudaGetLastError());
        if(optional) TP_CUDA(cudaMemcpy2DAsync(optional+i*chunk_rows,248320*4,p.logits,chunk_rows*4,chunk_rows*4,m,cudaMemcpyDeviceToDevice,p.compute));
        TP_CUDA(cudaEventRecord(p.used[b],p.compute));
    }
    TP_CUDA(cudaEventRecord(p.done,p.compute)); TP_CUDA(cudaStreamWaitEvent(stream,p.done)); return {};
}
#undef TP_CUDA
}
