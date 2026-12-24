/* Standalone build:
 flock /tmp/tokenophobia-gpu.lock nvcc -O3 -std=c++20 -ccbin g++-15 -arch=native \
   -Xcompiler=-Wall,-Wextra -I. tests/m6_vision_bench.cu retina/vit/vit_loader.cpp \
   retina/vit/vit_encoder.cu retina/merger/spatial_merger.cu cortex/ops/bf16/bf16_gemm.cu \
   core/host/device_probe.cpp oracle/fixture/fixture_reader.cpp -lcublasLt -lcublas -lcudart \
   -Xlinker=--wrap=cudaMalloc -Xlinker=--wrap=cudaFree -o /tmp/m6_vision_bench

 Generate the seven-image fixture from the repo root using the same offline
 Transformers oracle and preprocessor as M3 (an environment with CUDA PyTorch
 and Transformers 5.x is required):

 PYTHONDONTWRITEBYTECODE=1 flock /tmp/tokenophobia-gpu.lock python - <<'PY'
 import sys
 import numpy as np
 from PIL import Image
 import tests.prepare_m3_vit as ref
 raw = np.fromfile('tests/data/m3_desktop.bgrx', dtype=np.uint8).reshape(720,1280,4)
 diagnostics, write = ref.images, ref.write_fixture
 ref.images = lambda: (*diagnostics(), Image.fromarray(raw[:, :, [2, 1, 0]]))
 ref.CASES += ('desktop',)
 def write_with_capture(path, tensors, *args, **kwargs):
     tensors['desktop.bgrx'] = raw
     return write(path, tensors, *args, **kwargs)
 ref.write_fixture = write_with_capture
 sys.argv = ['prepare_m3_vit.py', '--output', '/tmp/m6_vision_golden.tpfixture']
 ref.main()
 PY

 Run the binary under flock /tmp/tokenophobia-gpu.lock with its arguments below.
 The fixture supplies the exact BF16 processor outputs to isolate the ViT and
 merger from image resizing differences. The raw capture is checked against the
 fixture before use. Timings start at the BF16 patch boundary.
*/
#include "retina/merger/spatial_merger.hpp"
#include "oracle/fixture/fixture_reader.hpp"
#include "tests/m1_test_utils.hpp"

#include <array>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string_view>

namespace {
bool auditing=false;
std::uint64_t allocations=0,frees=0;
}

extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if(auditing) ++allocations;
    return __real_cudaMalloc(p,n);
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if(auditing) ++frees;
    return __real_cudaFree(p);
}

namespace {
using namespace tp::retina;
using m1::check; using m1::require;
using tp::oracle::FixtureReader;

template<class T> std::vector<T> tensor(const FixtureReader& f,const std::string& name,
                                       int dtype,std::initializer_list<std::uint64_t> shape) {
    const auto& r=f.tensor(name);
    require(r.dtype==dtype && r.rank==shape.size(),"fixture dtype/rank");
    require(std::equal(shape.begin(),shape.end(),r.dims.begin()),"fixture shape");
    auto bytes=f.payload(name);
    std::vector<T> out(bytes.size()/sizeof(T));
    require(out.size()*sizeof(T)==bytes.size(),"fixture element size");
    std::memcpy(out.data(),bytes.data(),bytes.size());
    return out;
}

bool compare(const std::vector<Bf16>& actual,const std::vector<Bf16>& ref,const char* label) {
    require(actual.size()==ref.size(),"comparison size");
    double max_abs=0,R=1,error=0,ref_sq=0,actual_sq=0,dot=0;
    for(std::size_t i=0;i<ref.size();++i) {
        double a=__bfloat162float(actual[i]),r=__bfloat162float(ref[i]);
        require(std::isfinite(a) && std::isfinite(r),"nonfinite embedding");
        max_abs=std::max(max_abs,std::abs(a-r)); R=std::max(R,std::abs(r));
        error+=(a-r)*(a-r); ref_sq+=r*r; actual_sq+=a*a; dot+=a*r;
    }
    double rel=ref_sq ? std::sqrt(error/ref_sq):(error ? INFINITY:0);
    double cos=actual_sq && ref_sq ? std::clamp(dot/std::sqrt(actual_sq*ref_sq),-1.0,1.0):(actual_sq==ref_sq ? 1:0);
    bool pass=max_abs<=.04*R && rel<=.015 && cos>=.9998;
    std::cout<<label<<" max_abs="<<max_abs<<" R="<<R<<" max_abs/R="<<max_abs/R
             <<" rel_l2="<<rel<<" cos="<<cos<<" O2="<<(pass ? "PASS":"FAIL")<<'\n';
    return pass;
}

struct Events {
    cudaStream_t stream{};
    cudaEvent_t begin{},end{};
    Events() {
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
    }
    ~Events() { cudaEventDestroy(begin); cudaEventDestroy(end); cudaStreamDestroy(stream); }
};

struct AllocationGuard {
    std::size_t free_before{},total_before{};
    AllocationGuard() {
        check(cudaMemGetInfo(&free_before,&total_before));
        allocations=frees=0;
        auditing=true;
    }
    ~AllocationGuard() { auditing=false; }
    void finish(cudaStream_t stream) {
        check(cudaStreamSynchronize(stream));
        auditing=false;
        std::size_t free_after{},total_after{};
        check(cudaMemGetInfo(&free_after,&total_after));
        require(allocations==0 && frees==0,"post-init cudaMalloc/cudaFree");
        require(free_before==free_after && total_before==total_after,"post-init free memory changed");
    }
};

void verify_positions(const FixtureReader& fixture,const std::string& prefix,const Bf16* output,
                      const tp::abi::VisualTokenPlan& visual,const tp::abi::PositionPlan& positions,
                      std::uint64_t frame_id,std::int32_t origin) {
    require(positions.count==880 && positions.layout==0,"position plan header");
    require(visual.total_tokens==880 && visual.global_tokens==880 && visual.fovea_tokens==0 &&
            visual.hidden_dim==4096 && visual.frame_id==frame_id &&
            visual.embeddings==reinterpret_cast<std::uint64_t>(output),"visual token plan");
    tp::abi::PositionPlan device_plan{};
    check(cudaMemcpy(&device_plan,reinterpret_cast<void*>(visual.position_plan),sizeof(device_plan),cudaMemcpyDeviceToHost));
    require(std::memcmp(&positions,&device_plan,sizeof(positions))==0,"device PositionPlan");
    std::uint64_t addresses[]={positions.positions_t,positions.positions_h,positions.positions_w};
    for(int axis=0;axis<3;++axis) {
        std::array<std::int32_t,880> actual{};
        check(cudaMemcpy(actual.data(),reinterpret_cast<void*>(addresses[axis]),sizeof(actual),cudaMemcpyDeviceToHost));
        auto expected=tensor<std::int32_t>(fixture,prefix+"positions_"+"thw"[axis],5,{880});
        for(auto& coordinate:expected) coordinate+=origin;
        require(std::equal(actual.begin(),actual.end(),expected.begin()),"position coordinates differ");
    }
}

VitPrecisionPolicy parse_policy(std::string_view name) {
    if(name=="default") return kDefaultVitPrecisionPolicy;
    if(name=="standard") return VitPrecisionPolicy::StandardBF16;
    if(name=="mixed") return VitPrecisionPolicy::MixedCompensated;
    if(name=="reference") return VitPrecisionPolicy::ReferenceCompensated;
    throw std::runtime_error("unknown precision policy");
}
}

int main(int argc,char** argv) {
    try {
        require(argc>=4 && argc<=6,"usage: m6_vision_bench MODEL GOLDEN.tpfixture DESKTOP.bgrx [default|standard|mixed|reference] [runs>=3]");
        auto policy=parse_policy(argc>=5 ? argv[4]:"default");
        int runs=argc==6 ? std::stoi(argv[5]):9;
        require(runs>=3,"benchmark requires >=3 runs");
        std::cout<<std::fixed<<std::setprecision(9);

        FixtureReader fixture(argv[2]);
        const auto capture=m1::read<unsigned char>(argv[3]);
        const auto golden_capture=fixture.payload("desktop.bgrx");
        require(capture.size()==1280*720*4 && golden_capture.size()==capture.size() &&
                std::memcmp(capture.data(),golden_capture.data(),capture.size())==0,"desktop capture differs from oracle input");

        VitLoader loader; loader.load(argv[1]);
        Events events;
        m1::Buffer<Bf16> input(3520ull*1536),hidden(3520ull*1152),output(880ull*4096);
        void* probe{};
        auditing=true;
        auto a=cudaMalloc(&probe,256),b=cudaFree(probe);
        auditing=false;
        check(a); check(b);
        require(allocations==1 && frees==1,"allocation audit inactive (link with --wrap)");

        VitEncoder encoder; SpatialMerger merger;
        encoder.initialize(loader.weights(),policy);
        merger.initialize(loader.weights());
        require(encoder.precision_policy()==policy,"encoder policy drift");
        constexpr std::array policy_names={"StandardBF16","MixedCompensated","ReferenceCompensated"};
        std::cout<<"precision_policy="<<policy_names.at(static_cast<std::size_t>(policy))
                 <<" static_workspace_bytes="<<encoder.workspace_bytes()+merger.workspace_bytes()<<'\n';

        tp::abi::VisualTokenPlan visual{}; tp::abi::PositionPlan positions{};
        std::uint64_t frame_id=0;
        constexpr std::int32_t origin=123;
        auto forward=[&] {
            check(encoder.forward(input.p,hidden.p,events.stream));
            check(merger.forward(hidden.p,output.p,visual,positions,++frame_id,origin,events.stream));
        };

        bool all=true;
        for(const auto* name:{"red","green","blue","horizontal_gradient","vertical_gradient","numbered_checkerboard","desktop"}) {
            std::string prefix=std::string(name)+'.';
            require(tensor<std::int32_t>(fixture,prefix+"grid_thw",5,{1,3})==std::vector<std::int32_t>{1,44,80},"dense grid");
            input.upload(tensor<Bf16>(fixture,prefix+"patches",0,{3520,1536}));
            check(cudaStreamSynchronize(nullptr));
            AllocationGuard guard;
            forward();
            guard.finish(events.stream);
            const char* label=std::string_view(name)=="desktop" ? "m3_desktop.bgrx":name;
            all=compare(output.download(),tensor<Bf16>(fixture,prefix+"embeddings",0,{880,4096}),label) && all;
            verify_positions(fixture,prefix,output.p,visual,positions,frame_id,origin);
            std::cout<<label<<" positions=BIT_EXACT allocations="<<allocations
                     <<" frees="<<frees<<" free_memory_delta=0\n";
        }

        // The desktop patches remain resident. Run each frame through all layers.
        auto benchmark=[&](int frames,float limit) {
            auto batch=[&] { for(int f=0;f<frames;++f) forward(); };
            for(int warmup=0;warmup<3;++warmup) batch();
            check(cudaStreamSynchronize(events.stream));
            std::vector<float> times(runs);
            AllocationGuard guard;
            for(auto& time:times) {
                check(cudaEventRecord(events.begin,events.stream));
                batch();
                check(cudaEventRecord(events.end,events.stream));
                check(cudaEventSynchronize(events.end));
                check(cudaEventElapsedTime(&time,events.begin,events.end));
            }
            guard.finish(events.stream);
            std::sort(times.begin(),times.end());
            double p50=(double(times[(runs-1)/2])+times[runs/2])/2;
            bool pass=p50<=limit;
            std::cout<<frames<<"_frame_latency_ms p50="<<p50
                     <<" mean="<<std::accumulate(times.begin(),times.end(),0.0)/runs
                     <<" min="<<times.front()<<" runs="<<runs<<" gate="<<(pass ? "PASS":"FAIL")
                     <<" allocations="<<allocations<<" frees="<<frees<<" free_memory_delta=0\n";
            return pass;
        };
        bool one=benchmark(1,180),five=benchmark(5,900);
        require(all && one && five,"vision O2 or latency gate failed");
        std::cout<<"PASS: seven O2 cases, bit-exact positions, zero post-init allocations and both latency gates\n";
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
