#include "retina/router/visual_router.hpp"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace tp::retina {
namespace {
using host::Status;
using host::StatusCode;
constexpr int N=880;
const std::array<const char*,35> names={{"surprise_scale","gate_alpha","global_queries",
 "vis_norm.weight","vis_norm.bias","goal_norm.weight","goal_norm.bias","act_norm.weight","act_norm.bias",
 "vis_proj.weight","goal_proj.weight","goal_proj.bias","act_proj.weight","routed_proj.weight",
 "gru.weight_ih","gru.weight_hh","gru.bias_ih","gru.bias_hh",
 "state_to_query.0.weight","state_to_query.0.bias","state_to_query.1.weight","state_to_query.1.bias",
 "salience_head.0.weight","salience_head.0.bias","salience_head.2.weight","salience_head.2.bias",
 "surprise_in.weight","surprise_mlp.0.weight","surprise_mlp.0.bias","surprise_mlp.2.weight","surprise_mlp.2.bias",
 "global_state_proj.weight","global_state_proj.bias","bg_down.weight","bg_up.weight"}};
const std::array<std::uint32_t,35> counts={{1,1,1024,4096,4096,4096,4096,4096,4096,
 256*4096,256*4096,256,256*4096,256*4096,768*512,768*256,768,768,
 256,256,256*256,256,128*256,128,128,1,64*256,64*192,64,64,1,1024*256,1024,128*4096,4096*128}};
__device__ float reduce(float v,float* scratch) {
    for(int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffffu,v,d);
    if(threadIdx.x%32==0) scratch[threadIdx.x/32]=v;
    __syncthreads();
    if(threadIdx.x==0) { float s=0; for(int i=0;i<8;++i) s+=scratch[i]; scratch[0]=s; }
    __syncthreads(); return scratch[0];
}
template<class T> __device__ float fp(T x) { return static_cast<float>(x); }
template<> __device__ float fp(__nv_bfloat16 x) { return __bfloat162float(x); }
template<class T>
__global__ void layernorm(const T* x,const float* w,const float* b,float* out,int dim) {
    __shared__ float scratch[8];
    int row=blockIdx.x; float sum=0;
    for(int i=threadIdx.x;i<dim;i+=256) sum+=fp(x[row*dim+i]);
    float mean=reduce(sum,scratch)/dim; __syncthreads(); sum=0;
    for(int i=threadIdx.x;i<dim;i+=256) { float v=fp(x[row*dim+i])-mean; sum+=v*v; }
    float inv=rsqrtf(reduce(sum,scratch)/dim+1e-5f); __syncthreads();
    for(int i=threadIdx.x;i<dim;i+=256) out[row*dim+i]=(fp(x[row*dim+i])-mean)*inv*w[i]+b[i];
}
__global__ void bias_activation(float* x,const float* bias,int dim,int count,bool activate) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<count) { float v=x[i]+(bias ? bias[i%dim]:0.f); x[i]=activate ? v/(1.f+expf(-v)):v; }
}
__global__ void context_query(float* query,const float* goal,const float* action,float* context,const float* alpha) {
    int i=threadIdx.x; context[i]=goal[i]+action[i]; query[i]+=context[i]/(1.f+expf(-*alpha));
}
__global__ void surprise_concat(const float* vp,const float* qp,const float* cp,float* triples) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<N*192) { int d=i%192; triples[i]=d<64 ? vp[(i/192)*64+d] : (d<128 ? qp[d-64]:cp[d-128]); }
}
__global__ void scores(const float* visual,const float* query,const float* base,const float* surprise,
    const float* scale,float* out) {
    __shared__ float scratch[8]; int row=blockIdx.x;
    float dot=reduce(visual[row*256+threadIdx.x]*query[threadIdx.x],scratch);
    if(!threadIdx.x) out[row]=base[row]+dot/16.f+log1pf(expf(*scale))*surprise[row];
}
__global__ void select(const float* score,int* indices,int k) {
    int i=blockIdx.x*256+threadIdx.x; if(i>=N) return;
    if(k==N) { indices[i]=i; return; }
    int rank=0;
    for(int j=0;j<N;++j) rank+=(score[j]>score[i] || (score[j]==score[i] && j<i));
    if(rank<k) indices[rank]=i;
}
__global__ void fovea(int* indices,int k,int x,int y) {
    int i=threadIdx.x; if(i<4) indices[k+i]=(y+i/2)*40+x+i%2;
}
__global__ void gather(const __nv_bfloat16* visual,const int* indices,__nv_bfloat16* out,
    int* t,int* h,int* w,int count,int time) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<count*4096) out[i]=visual[indices[i/4096]*4096+i%4096];
    if(i<count) { t[i]=time; h[i]=indices[i]/40; w[i]=indices[i]%40; }
}
__global__ void summary(const __nv_bfloat16* visual,const int* indices,int k,float* out) {
    int d=blockIdx.x*256+threadIdx.x; float sum=0;
    for(int i=0;i<k;++i) sum+=__bfloat162float(visual[indices[i]*4096+d]);
    out[d]=sum/k;
}
__global__ void position_plan(abi::PositionPlan* out,int* coords,int count) {
    *out={reinterpret_cast<abi::DeviceAddr>(coords),reinterpret_cast<abi::DeviceAddr>(coords+884),reinterpret_cast<abi::DeviceAddr>(coords+1768),static_cast<std::uint32_t>(count),0};
}
__global__ void gru(const float* gi,const float* gh,const float* bi,const float* bh,float* state) {
    int d=threadIdx.x;
    float r=1.f/(1.f+expf(-(gi[d]+bi[d]+gh[d]+bh[d])));
    float z=1.f/(1.f+expf(-(gi[256+d]+bi[256+d]+gh[256+d]+bh[256+d])));
    float n=tanhf(gi[512+d]+bi[512+d]+r*(gh[512+d]+bh[512+d]));
    state[d]=(1.f-z)*n+z*state[d];
}
}
struct HybridRetinaVisualRouter::Impl {
    std::array<float*,35> weights{};
    float* workspace{};
    __nv_bfloat16* output{};
    int *indices{},*coords{};
    abi::PositionPlan* position_dev{};
    abi::PositionPlan position{};
    cublasHandle_t blas{};
    void* blas_workspace{};
    float* score{};
    bool ready{};
    ~Impl() { for(auto p:weights) cudaFree(p); cudaFree(workspace); cudaFree(output); cudaFree(indices); cudaFree(coords); cudaFree(position_dev); if(blas) cublasDestroy(blas); cudaFree(blas_workspace); }
};
HybridRetinaVisualRouter::HybridRetinaVisualRouter():impl_(std::make_unique<Impl>()) {}
HybridRetinaVisualRouter::~HybridRetinaVisualRouter()=default;
std::size_t HybridRetinaVisualRouter::tensor_count() const { return impl_->ready ? 35:0; }
const float* HybridRetinaVisualRouter::salience_scores() const { return impl_->score; }
const int* HybridRetinaVisualRouter::selected_indices() const { return impl_->indices; }
abi::PositionPlan HybridRetinaVisualRouter::positions() const { return impl_->position; }
Status HybridRetinaVisualRouter::initialize(const std::string& path) {
    if(impl_->ready) return {StatusCode::kInvalidState,"router already initialized"};
    auto p=std::make_unique<Impl>();
    try {
        std::ifstream f(path,std::ios::binary);
        auto read=[&](void* d,std::size_t n) { if(!f.read(static_cast<char*>(d),n)) throw std::runtime_error("truncated router image"); };
        char magic[8]; read(magic,8);
        if(std::string(magic,8)!="TPM5RTR1") throw std::runtime_error("invalid router magic");
        std::uint32_t n; read(&n,4); if(n!=35) throw std::runtime_error("router tensor count");
        for(std::size_t i=0;i<names.size();++i) {
            std::uint32_t len,count; read(&len,4); if(len>128) throw std::runtime_error("router tensor name");
            std::string name(len,' '); read(name.data(),len); read(&count,4);
            if(name!=names[i] || count!=counts[i]) throw std::runtime_error("router tensor schema mismatch");
            std::vector<float> values(count); read(values.data(),count*4);
            for(float v:values) if(!std::isfinite(v)) throw std::runtime_error("nonfinite router weight");
            auto s=Status::cuda(cudaMalloc(&p->weights[i],count*4),"router weights"); if(!s) return s;
            s=Status::cuda(cudaMemcpy(p->weights[i],values.data(),count*4,cudaMemcpyHostToDevice),"router upload"); if(!s) return s;
        }
        if(f.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("router trailing data");
        auto s=Status::cuda(cudaMalloc(&p->workspace,5*1024*1024*sizeof(float)),"router workspace"); if(!s) return s;
        s=Status::cuda(cudaMalloc(&p->output,884*4096*sizeof(__nv_bfloat16)),"router output"); if(!s) return s;
        s=Status::cuda(cudaMalloc(&p->indices,884*sizeof(int)),"router indices"); if(!s) return s;
        s=Status::cuda(cudaMalloc(&p->coords,3*884*sizeof(int)),"router positions"); if(!s) return s;
        s=Status::cuda(cudaMalloc(&p->position_dev,sizeof(abi::PositionPlan)),"router position plan"); if(!s) return s;
        s=Status::cuda(cudaMalloc(&p->blas_workspace,4*1024*1024),"router BLAS workspace"); if(!s) return s;
        if(cublasCreate(&p->blas)!=CUBLAS_STATUS_SUCCESS || cublasSetMathMode(p->blas,CUBLAS_PEDANTIC_MATH)!=CUBLAS_STATUS_SUCCESS) return {StatusCode::kCudaError,"router cuBLAS initialization"};
        p->ready=true; impl_=std::move(p); return {};
    } catch(const std::exception& e) { return {StatusCode::kCorruptImage,e.what()}; }
}
Status HybridRetinaVisualRouter::route(const __nv_bfloat16* visual,const __nv_bfloat16* goal,
    const __nv_bfloat16* action,abi::FrontierView& frontier,int k,float cursor_x,float cursor_y,
    std::uint64_t frame,int time,abi::VisualTokenPlan& plan,cudaStream_t stream) {
    if(!impl_->ready || !visual || !goal || !action || !frontier.router_state ||
        (k!=64 && k!=200 && k!=880) || !std::isfinite(cursor_x) || !std::isfinite(cursor_y))
        return {StatusCode::kInvalidArgument,"invalid router input"};
    auto& p=*impl_; auto& w=p.weights;
    auto normv=p.workspace, vp=normv+N*4096, ng=vp+N*256, na=ng+4096;
    auto gp=na+4096, ap=gp+256, ns=ap+256, query=ns+256, context=query+256;
    auto sh=context+256, sb=sh+N*128, sv=sb+N, sq=sv+N*64, sc=sq+64;
    auto triples=sc+64, sm=triples+N*192, surprise=sm+N*64, score=surprise+N;
    auto avg=score+N, gi_input=avg+4096, gi=gi_input+512, gh=gi+768;
    auto state=reinterpret_cast<float*>(frontier.router_state); p.score=score;
    if(cublasSetStream(p.blas,stream)!=CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(p.blas,p.blas_workspace,4*1024*1024)!=CUBLAS_STATUS_SUCCESS) return {StatusCode::kCudaError,"router stream"};
    auto linear=[&](const float* x,int wi,float* y,int rows,int in,int out) {
        float alpha=1,beta=0;
        auto r=cublasSgemm(p.blas,CUBLAS_OP_T,CUBLAS_OP_N,out,rows,in,&alpha,w[wi],in,x,in,&beta,y,out);
        return r==CUBLAS_STATUS_SUCCESS ? Status{}:Status{StatusCode::kCudaError,"router linear"};
    };
    auto bias=[&](float* x,int wi,int dim,int count,bool activation=false) {
        bias_activation<<<(count+255)/256,256,0,stream>>>(x,wi<0 ? nullptr:w[wi],dim,count,activation);
    };
    layernorm<<<N,256,0,stream>>>(visual,w[3],w[4],normv,4096);
    layernorm<<<1,256,0,stream>>>(goal,w[5],w[6],ng,4096);
    layernorm<<<1,256,0,stream>>>(action,w[7],w[8],na,4096);
    auto s=linear(normv,9,vp,N,4096,256); if(!s) return s;
    s=linear(ng,10,gp,1,4096,256); if(!s) return s; bias(gp,11,256,256);
    s=linear(na,12,ap,1,4096,256); if(!s) return s;
    layernorm<<<1,256,0,stream>>>(state,w[18],w[19],ns,256);
    s=linear(ns,20,query,1,256,256); if(!s) return s; bias(query,21,256,256);
    context_query<<<1,256,0,stream>>>(query,gp,ap,context,w[1]);
    s=linear(vp,22,sh,N,256,128); if(!s) return s; bias(sh,23,128,N*128,true);
    s=linear(sh,24,sb,N,128,1); if(!s) return s; bias(sb,25,1,N);
    s=linear(vp,26,sv,N,256,64); if(!s) return s;
    s=linear(query,26,sq,1,256,64); if(!s) return s;
    s=linear(context,26,sc,1,256,64); if(!s) return s;
    surprise_concat<<<(N*192+255)/256,256,0,stream>>>(sv,sq,sc,triples);
    s=linear(triples,27,sm,N,192,64); if(!s) return s; bias(sm,28,64,N*64,true);
    s=linear(sm,29,surprise,N,64,1); if(!s) return s; bias(surprise,30,1,N);
    scores<<<N,256,0,stream>>>(vp,query,sb,surprise,w[0],score);
    select<<<4,256,0,stream>>>(score,p.indices,k);
    int cx=static_cast<int>(std::floor(std::clamp(cursor_x,0.f,38.f)));
    int cy=static_cast<int>(std::floor(std::clamp(cursor_y,0.f,20.f)));
    fovea<<<1,4,0,stream>>>(p.indices,k,cx,cy);
    gather<<<((k+4)*4096+255)/256,256,0,stream>>>(visual,p.indices,p.output,p.coords,p.coords+884,p.coords+1768,k+4,time);
    summary<<<16,256,0,stream>>>(visual,p.indices,k,avg);
    s=linear(avg,13,gi_input,1,4096,256); if(!s) return s;
    s=Status::cuda(cudaMemcpyAsync(gi_input+256,context,256*sizeof(float),cudaMemcpyDeviceToDevice,stream),"router context"); if(!s) return s;
    s=linear(gi_input,14,gi,1,512,768); if(!s) return s;
    s=linear(state,15,gh,1,256,768); if(!s) return s;
    gru<<<1,256,0,stream>>>(gi,gh,w[16],w[17],state);
    p.position={reinterpret_cast<abi::DeviceAddr>(p.coords),reinterpret_cast<abi::DeviceAddr>(p.coords+884),reinterpret_cast<abi::DeviceAddr>(p.coords+1768),static_cast<std::uint32_t>(k+4),0};
    position_plan<<<1,1,0,stream>>>(p.position_dev,p.coords,k+4);
    plan={reinterpret_cast<abi::DeviceAddr>(p.output),reinterpret_cast<abi::DeviceAddr>(p.position_dev),frame,
        static_cast<std::uint32_t>(k),4,static_cast<std::uint32_t>(k+4),4096,0,0};
    return Status::cuda(cudaGetLastError(),"router forward");
}
}
