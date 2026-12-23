// Standalone build (from repository root):
// flock /tmp/tokenophobia-gpu.lock nvcc -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I.    tests/m2_modelcheck_e2e.cu cortex/trunk/*.cu cortex/trunk/*.cpp    cortex/attention/*.cu cortex/gdn/*.cu cortex/scan/*.cu    cortex/ops/{norm,nvfp4,bf16,rope}/*.cu cortex/ops/dispatch/*.cpp    cortex/ops/backends/generic/*.cpp oracle/fixture/fixture_reader.cpp    -lcublas -lcublasLt -Xlinker=--wrap=cudaMalloc -Xlinker=--wrap=cudaFree    -o /tmp/build_m2_modelcheck_e2e
// flock /tmp/tokenophobia-gpu.lock /tmp/build_m2_modelcheck_e2e MODEL FIXTURE
#include "cortex/trunk/cortex_trunk.hpp"
#include "cortex/trunk/embedding.hpp"
#include "oracle/fixture/fixture_reader.hpp"
#include "tests/m1_test_utils.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
bool allocation_guard=false;
std::uint64_t allocation_calls=0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if (allocation_guard) ++allocation_calls;
    return __real_cudaMalloc(p,n);
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if (allocation_guard) ++allocation_calls;
    return __real_cudaFree(p);
}
namespace {
using namespace tp::cortex::trunk;
using B=__nv_bfloat16;
using m1::check;
using m1::require;
std::size_t min_free=std::numeric_limits<std::size_t>::max(),total_memory=0;
void memory(const char* label) {
    std::size_t available{}; check(cudaMemGetInfo(&available,&total_memory));
    min_free=std::min(min_free,available);
    std::cout<<label<<" used_MiB="<<double(total_memory-available)/(1<<20)<<'\n';
}
template<class T> std::vector<T> tensor(const tp::oracle::FixtureReader& fixture,const std::string& name,
                                      std::uint16_t dtype,std::vector<std::uint64_t> shape) {
    const auto& r=fixture.tensor(name);
    require(r.dtype==dtype && r.rank==shape.size(),"fixture tensor type/rank");
    for (std::size_t i=0;i<shape.size();++i) require(r.dims[i]==shape[i],"fixture tensor shape");
    auto bytes=fixture.payload(name); require(bytes.size()%sizeof(T)==0,"fixture bytes");
    std::vector<T> out(bytes.size()/sizeof(T)); std::memcpy(out.data(),bytes.data(),bytes.size()); return out;
}
void compare(const std::vector<B>& actual,const std::vector<B>& reference,const std::string& label) {
    require(actual.size()>=reference.size(),"comparison size");
    double max_abs=0,R=1,err=0,rr=0,aa=0,ar=0;
    for (std::size_t i=0;i<reference.size();++i) {
        double a=__bfloat162float(actual[i]),r=__bfloat162float(reference[i]);
        require(std::isfinite(a) && std::isfinite(r),"nonfinite output");
        max_abs=std::max(max_abs,std::abs(a-r)); R=std::max(R,std::abs(r));
        err+=(a-r)*(a-r); rr+=r*r; aa+=a*a; ar+=a*r;
    }
    require(rr>0 && aa>0,"degenerate hidden states");
    auto rel=std::sqrt(err/rr),cos=ar/std::sqrt(aa*rr);
    std::cout<<label<<" max_abs="<<max_abs<<" R="<<R<<" max_abs/R="<<max_abs/R
             <<" rel_l2="<<rel<<" cos="<<cos<<'\n';
    require(max_abs<=.08*R && rel<=.03 && cos>=.999,"O4 tolerance failure");
}
struct Events {
    cudaEvent_t begin{},end{};
    cudaStream_t stream{};
    Events() {
        check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    }
    ~Events() { cudaEventDestroy(begin); cudaEventDestroy(end); cudaStreamDestroy(stream); }
};
}
int main(int argc,char** argv) {
    try {
        require(argc==3,"usage: m2_modelcheck_e2e MODEL_DIRECTORY GOLDEN.tpfixture");
        std::cout<<std::fixed<<std::setprecision(9);
        tp::oracle::FixtureReader fixture(argv[2]);
        auto tokens=fixture.tensor("input_ids").dims[0];
        require(tokens>=8 && tokens<=16,"real prompt fixture length");
        auto input=tensor<std::uint32_t>(fixture,"input_ids",9,{tokens});
        auto decode=tensor<std::uint32_t>(fixture,"decode_ids",9,{4});
        for (auto id:input) require(id<248320,"prompt token out of vocabulary");
        for (auto id:decode) require(id<248320,"decode token out of vocabulary");
        check(cudaFree(nullptr)); memory("context");
        CheckpointLoader checkpoint;
        checkpoint.load(argv[1],tp::abi::ResidencyPolicy::CompactOnly); memory("loaded");
        require(checkpoint.weight_bytes()==6612346528ull,"unexpected real checkpoint weight footprint");
        for (const auto& [name,t]:checkpoint.tensors()) {
            (void)t;
            require(name.starts_with("model.language_model."),"non-language tensor resident");
            require(name.find("lm_head")==std::string::npos,"lm_head resident");
        }
        std::cout<<"weight_payload_MiB="<<double(checkpoint.weight_bytes())/(1<<20)
                 <<" weight_allocation_MiB="<<double(checkpoint.allocation_bytes())/(1<<20)<<'\n';
        const auto cap=std::uint32_t(tokens+4);
        m1::Buffer<float> recurrent(24ull*32*128*128);
        m1::Buffer<B> tails(24ull*3*8192),last(4096),keys(8ull*cap*1024),values(8ull*cap*1024),output(tokens*4096);
        m1::Buffer<std::uint32_t> ids(tokens);
        m1::Buffer<std::int32_t> pt(cap),ph(cap),pw(cap);
        auto t=tensor<std::int32_t>(fixture,"positions_t",5,{cap});
        auto h=tensor<std::int32_t>(fixture,"positions_h",5,{cap});
        auto w=tensor<std::int32_t>(fixture,"positions_w",5,{cap});
        pt.upload(t); ph.upload(h); pw.upload(w);
        tp::abi::TapeView tape{};
        tape.keys=reinterpret_cast<std::uint64_t>(keys.p); tape.values=reinterpret_cast<std::uint64_t>(values.p);
        tape.capacity=cap; tape.layer_count=8; tape.kv_heads=4; tape.head_dim=256;
        tape.token_stride=2048; tape.layer_stride=cap*2048; tape.layout=kContiguousBf16Tape;
        tp::abi::FrontierView frontier{};
        frontier.recurrent=reinterpret_cast<std::uint64_t>(recurrent.p);
        frontier.convolution=reinterpret_cast<std::uint64_t>(tails.p);
        frontier.last_hidden=reinterpret_cast<std::uint64_t>(last.p);
        CortexTrunk trunk; trunk.initialize(checkpoint.weights(),int(tokens));
        std::cout<<"workspace_MiB="<<double(trunk.workspace_bytes())/(1<<20)<<'\n';
        Events events;
        // Check bounds-safe embedding behavior against both vocabulary edges.
        {
            m1::Buffer<std::uint32_t> edge_ids(3); m1::Buffer<B> gathered(3*4096);
            edge_ids.upload(std::vector<std::uint32_t>{0,248319,0xffffffffu});
            check(embedding_lookup_bf16(checkpoint.weights().embedding,edge_ids.p,gathered.p,3));
            auto edge=gathered.download(); std::vector<B> row(4096);
            check(cudaMemcpy(row.data(),checkpoint.weights().embedding,8192,cudaMemcpyDeviceToHost));
            require(std::memcmp(row.data(),edge.data(),8192)==0,"first embedding row");
            check(cudaMemcpy(row.data(),checkpoint.weights().embedding+248319ull*4096,8192,cudaMemcpyDeviceToHost));
            require(std::memcmp(row.data(),edge.data()+4096,8192)==0,"last embedding row");
            for (std::size_t i=8192;i<edge.size();++i) require(__bfloat162float(edge[i])==0,"invalid embedding ID");
        }
        memory("initialized");
        // Positive control ensures link-time allocation interception is active.
        void* probe{};
        allocation_calls=0; allocation_guard=true;
        auto alloc_status=cudaMalloc(&probe,256);
        auto free_status=cudaFree(probe);
        allocation_guard=false;
        check(alloc_status); check(free_status);
        require(allocation_calls==2,"forward allocation audit inactive");
        double prefill_ms=0,decode_ms=0;
        // Warm the real paths, then reset every state before the measured run.
        for (int pass=0;pass<2;++pass) {
            check(cudaMemset(recurrent.p,0,recurrent.count*sizeof(float)));
            check(cudaMemset(tails.p,0,tails.count*sizeof(B)));
            check(cudaMemset(keys.p,0,keys.count*sizeof(B))); check(cudaMemset(values.p,0,values.count*sizeof(B)));
            frontier.tape_pos=0;
            for (int step=-1;step<4;++step) {
                int count=step<0 ? int(tokens) : 1;
                if (step<0) ids.upload(input); else ids.upload(&decode[step],1);
                const auto past=frontier.tape_pos;
                tp::abi::PositionPlan positions{reinterpret_cast<std::uint64_t>(pt.p+past),
                    reinterpret_cast<std::uint64_t>(ph.p+past),reinterpret_cast<std::uint64_t>(pw.p+past),unsigned(count),0};
                check(cudaEventRecord(events.begin,events.stream));
                allocation_calls=0; allocation_guard=true;
                auto status=trunk.forward(ids.p,nullptr,count,positions,tape,frontier,output.p,events.stream);
                allocation_guard=false;
                check(status); require(allocation_calls==0,"allocation/free during forward");
                check(cudaEventRecord(events.end,events.stream)); check(cudaEventSynchronize(events.end));
                float ms{}; check(cudaEventElapsedTime(&ms,events.begin,events.end));
                memory(pass==0 ? "warmup" : "forward");
                if (pass==0) continue;
                auto label=step<0 ? std::string("prefill") : "decode_"+std::to_string(step);
                auto reference=tensor<B>(fixture,step<0 ? "prefill_hidden" : "decode_hidden_"+std::to_string(step),0,{unsigned(count),4096});
                auto actual=output.download(); compare(actual,reference,label);
                auto last_host=last.download();
                require(std::memcmp(last_host.data(),actual.data()+std::size_t(count-1)*4096,8192)==0,"last_hidden mismatch");
                require(frontier.tape_pos==past+unsigned(count),"cursor advance");
                if (step<0) prefill_ms=ms; else { decode_ms+=ms; std::cout<<label<<" latency_ms="<<ms<<" reference_token="<<decode[step]<<'\n'; }
            }
        }
        std::cout<<"peak_observed_VRAM_MiB="<<double(total_memory-min_free)/(1<<20)
                 <<" total_VRAM_MiB="<<double(total_memory)/(1<<20)<<'\n';
        require(total_memory-min_free < (16ull<<30),"VRAM exceeds 16 GiB");
        std::cout<<"prefill_ms="<<prefill_ms<<" eager_decode_ms_per_token="<<decode_ms/4<<'\n';
        std::cout<<"PASS: 32 layers; prefill + 4 decode O4; CompactOnly; zero forward allocation\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
