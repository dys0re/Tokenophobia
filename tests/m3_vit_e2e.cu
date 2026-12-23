/* Standalone build (no PyTorch runtime dependency):
 nvcc -O3 -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I.
 tests/m3_vit_e2e.cu retina/vit/vit_loader.cpp retina/vit/vit_encoder.cu
 retina/merger/spatial_merger.cu cortex/ops/bf16/bf16_gemm.cu
 core/host/device_probe.cpp oracle/fixture/fixture_reader.cpp
 -lcublasLt -lcublas -lcudart -Xlinker=--wrap=cudaMalloc -Xlinker=--wrap=cudaFree
 Run both fixture generation and this executable under
 flock /tmp/tokenophobia-gpu.lock. Reference precision: FP32 tower, BF16 I/O.
*/
#include "retina/merger/spatial_merger.hpp"
#include "oracle/fixture/fixture_reader.hpp"
#include "tests/m1_test_utils.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
namespace {
bool allocation_guard=false;
std::uint64_t allocation_calls=0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if(allocation_guard) ++allocation_calls;
    return __real_cudaMalloc(p,n);
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if(allocation_guard) ++allocation_calls;
    return __real_cudaFree(p);
}
namespace {
using namespace tp::retina;
using m1::check; using m1::require;
template<class T> std::vector<T> tensor(const tp::oracle::FixtureReader& f,const std::string& n,
                                       int dtype,std::vector<std::uint64_t> shape) {
    const auto& r=f.tensor(n);
    require(r.dtype==dtype && r.rank==shape.size(),"fixture dtype/rank");
    for(std::size_t i=0;i<shape.size();++i) require(r.dims[i]==shape[i],"fixture shape");
    auto bytes=f.payload(n); require(bytes.size()%sizeof(T)==0,"fixture element size");
    std::vector<T> out(bytes.size()/sizeof(T)); std::memcpy(out.data(),bytes.data(),bytes.size()); return out;
}
bool compare(const std::vector<Bf16>& actual,const std::vector<Bf16>& ref,const std::string& label) {
    require(actual.size()==ref.size(),"comparison size");
    double ma=0,R=1,err=0,rr=0,aa=0,ar=0;
    for(std::size_t i=0;i<ref.size();++i) {
        double a=__bfloat162float(actual[i]),r=__bfloat162float(ref[i]);
        require(std::isfinite(a) && std::isfinite(r),"nonfinite output");
        ma=std::max(ma,std::abs(a-r)); R=std::max(R,std::abs(r));
        err+=(a-r)*(a-r); rr+=r*r; aa+=a*a; ar+=a*r;
    }
    double rel=rr ? std::sqrt(err/rr) : (err ? INFINITY : 0);
    double cos=aa && rr ? std::clamp(ar/std::sqrt(aa*rr),-1.0,1.0) : (aa==rr ? 1:0);
    bool pass=ma<=.04*R && rel<=.015 && cos>=.9998;
    std::cout<<label<<" max_abs="<<ma<<" R="<<R<<" max_abs/R="<<ma/R<<" rel_l2="<<rel<<" cos="<<cos<<" O2="<<(pass ? "PASS":"FAIL")<<'\n';
    return pass;
}
struct Events {
    cudaStream_t stream{}; cudaEvent_t begin{},end{};
    Events() { check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)); check(cudaEventCreate(&begin)); check(cudaEventCreate(&end)); }
    ~Events() { cudaEventDestroy(begin); cudaEventDestroy(end); cudaStreamDestroy(stream); }
};
}
int main(int argc,char** argv) {
    try {
        require(argc==3 || argc==4,"usage: m3_vit_e2e MODEL_DIRECTORY GOLDEN.tpfixture [benchmark_runs>=3]");
        int runs=argc==4 ? std::stoi(argv[3]):5; require(runs>=3,"benchmark requires >=3 runs");
        std::cout<<std::fixed<<std::setprecision(9);
        tp::oracle::FixtureReader fixture(argv[2]);
        VitLoader loader; loader.load(argv[1]);
        require(loader.tensors().size()==333,"visual tensor count");
        require(loader.weight_bytes()==912020960ull,"visual weight payload");
        for(const auto& [name,t]:loader.tensors()) {
            require(name.starts_with("model.visual."),"foreign resident weight");
            require(reinterpret_cast<std::uintptr_t>(t.data)%256==0,"weight alignment");
        }
        std::cout<<"weight_bytes="<<loader.weight_bytes()<<" weight_MiB="<<double(loader.weight_bytes())/(1<<20)<<'\n';
        VitEncoder encoder; SpatialMerger merger; encoder.initialize(loader.weights()); merger.initialize(loader.weights());
        std::cout<<"static_workspace_bytes="<<encoder.workspace_bytes()+merger.workspace_bytes()<<'\n';
        m1::Buffer<Bf16> input(3520ull*1536),hidden(3520ull*1152),output(880ull*4096);
        Events events; tp::abi::VisualTokenPlan visual{}; tp::abi::PositionPlan positions{};
        auto forward=[&] { check(encoder.forward(input.p,hidden.p,events.stream));
            check(merger.forward(hidden.p,output.p,visual,positions,123,0,events.stream)); };
        void* probe{}; allocation_calls=0; allocation_guard=true;
        auto a=cudaMalloc(&probe,256),b=cudaFree(probe); allocation_guard=false; check(a); check(b);
        require(allocation_calls==2,"allocation audit inactive (link with --wrap)");
        bool all=true;
        for(const auto& name:{"red","green","blue","horizontal_gradient","vertical_gradient","numbered_checkerboard"}) {
            std::string prefix=std::string(name)+'.';
            auto patches=tensor<Bf16>(fixture,prefix+"patches",0,{3520,1536}); input.upload(patches); check(cudaStreamSynchronize(nullptr));
            require(tensor<std::int32_t>(fixture,prefix+"grid_thw",5,{1,3})==std::vector<std::int32_t>{1,44,80},"dense grid");
            allocation_calls=0; allocation_guard=true; forward(); allocation_guard=false;
            check(cudaStreamSynchronize(events.stream));
            require(allocation_calls==0,"first forward allocation/free");
            std::size_t before{},total{},after{},total_after{}; check(cudaMemGetInfo(&before,&total));
            allocation_calls=0; allocation_guard=true; forward(); allocation_guard=false;
            check(cudaStreamSynchronize(events.stream)); check(cudaMemGetInfo(&after,&total_after));
            require(allocation_calls==0,"allocation/free during forward");
            require(before==after && total==total_after,"free memory changed during forward");
            all=compare(output.download(),tensor<Bf16>(fixture,prefix+"embeddings",0,{880,4096}),name) && all;
            require(positions.count==880 && positions.layout==0,"position plan header");
            require(visual.total_tokens==880 && visual.global_tokens==880 && visual.fovea_tokens==0 && visual.hidden_dim==4096 &&
                    visual.frame_id==123 && visual.embeddings==reinterpret_cast<std::uint64_t>(output.p),"visual token plan");
            tp::abi::PositionPlan device_plan{};
            check(cudaMemcpy(&device_plan,reinterpret_cast<void*>(visual.position_plan),sizeof(device_plan),cudaMemcpyDeviceToHost));
            require(std::memcmp(&positions,&device_plan,sizeof(positions))==0,"device PositionPlan");
            std::uint64_t addresses[]={positions.positions_t,positions.positions_h,positions.positions_w};
            for(int axis=0;axis<3;++axis) {
                std::vector<std::int32_t> actual(880);
                check(cudaMemcpy(actual.data(),reinterpret_cast<void*>(addresses[axis]),880*sizeof(std::int32_t),cudaMemcpyDeviceToHost));
                require(actual==tensor<std::int32_t>(fixture,prefix+"positions_"+"thw"[axis],5,{880}),"position coordinates differ");
            }
            std::cout<<name<<" positions=BIT_EXACT forward_allocations="<<allocation_calls<<" free_memory_delta="<<(before-after)<<'\n';
        }
        std::vector<float> times;
        for(int i=0;i<runs;++i) {
            check(cudaEventRecord(events.begin,events.stream)); forward(); check(cudaEventRecord(events.end,events.stream));
            check(cudaEventSynchronize(events.end)); float ms{}; check(cudaEventElapsedTime(&ms,events.begin,events.end)); times.push_back(ms);
        }
        std::sort(times.begin(),times.end());
        std::cout<<"frame_latency_ms average="<<std::accumulate(times.begin(),times.end(),0.0)/times.size()
                 <<" min="<<times.front()<<" p50="<<times[times.size()/2]<<" runs="<<runs<<'\n';
        require(all,"O2 failure");
        std::cout<<"PASS: 27-layer ViT + 2x2 merger; six diagnostic-image O2 cases; exact positions; zero forward allocations\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
