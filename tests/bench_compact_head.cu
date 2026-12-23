#include "tests/m1_test_utils.hpp"
#include "motor/readout/compact_head.hpp"
#include "core/host/device_probe.hpp"
#include <array>
#include <cstring>
#include <iomanip>
#include <iostream>

using namespace m1;
using tp::motor::HeadResult;
namespace {
struct Events {
    cudaEvent_t start{},stop{};
    Events() { check(cudaEventCreate(&start)); check(cudaEventCreate(&stop)); }
    ~Events() { cudaEventDestroy(start); cudaEventDestroy(stop); }
};
template<class F> double latency(F run,int iterations) {
    Events events;
    for (int i=0;i<10;++i) run(); sync();
    float ms{};
    { AllocationGuard guard;
        check(cudaEventRecord(events.start));
        for (int i=0;i<iterations;++i) run();
        check(cudaEventRecord(events.stop)); check(cudaEventSynchronize(events.stop));
        check(cudaEventElapsedTime(&ms,events.start,events.stop)); guard.finish();
    }
    return double(ms)*1000/iterations;
}
void compare(const std::vector<HeadResult>& compact,const std::vector<HeadResult>& full,int& matches,double& max_delta) {
    for (std::size_t i=0;i<compact.size();++i) {
        require(compact[i].best_compact_idx==full[i].best_compact_idx,"compact index Top-1 mismatch");
        require(compact[i].token_id==full[i].token_id,"real token ID Top-1 mismatch");
        double delta=0;
        if (std::isfinite(full[i].best_logit)) {
            delta=std::abs(double(compact[i].best_logit)-full[i].best_logit);
            require(delta<=3e-5*std::max(1.0f,std::abs(full[i].best_logit)),"FP32 logit agreement failed");
        } else require(compact[i].best_logit==full[i].best_logit,"empty-mask -inf mismatch");
        max_delta=std::max(max_delta,delta); ++matches;
    }
}
void edge_cases() {
    auto hx=std::vector<__nv_bfloat16>(2,__float2bfloat16_rn(1));
    auto hw=std::vector<__nv_bfloat16>(10,__float2bfloat16_rn(1));
    Buffer<__nv_bfloat16> x(2),w(10); x.upload(hx); w.upload(hw);
    Buffer<HeadResult> out(1); Buffer<std::uint8_t> scratch(tp::motor::compact_head_workspace_bytes(1,5));
    Buffer<std::uint32_t> mask(1); std::uint32_t bits=0x1f; mask.upload(&bits,1);
    tp::motor::CompactLexiconHead head{w.p,nullptr,5,2};
    check(tp::motor::compact_head(head,x.p,1,mask.p,out.p,scratch.p,scratch.count));
    auto got=out.download(); require(got[0].best_compact_idx==0 && got[0].token_id==0 && got[0].best_logit==2,"tie policy");
    bits=0x14; mask.upload(&bits,1);
    check(tp::motor::compact_head(head,x.p,1,mask.p,out.p,scratch.p,scratch.count));
    got=out.download(); require(got[0].best_compact_idx==2,"mask/tail policy");
    bits=0; mask.upload(&bits,1);
    check(tp::motor::compact_head(head,x.p,1,mask.p,out.p,scratch.p,scratch.count));
    got=out.download(); require(got[0].best_compact_idx==tp::abi::kInvalidToken && got[0].token_id==tp::abi::kInvalidToken && std::isinf(got[0].best_logit) && got[0].best_logit<0,"empty mask policy");
}
}
int main(int argc,char** argv) {
    try {
        require(argc==2,"usage: bench_compact_head /tmp/tp_m1a_artifacts");
        audit_self_test();
        std::filesystem::path dir=argv[1];
        constexpr int v=512,h=4096,full_v=248320;
        auto compact=read<__nv_bfloat16>(dir/"compact.bf16");
        auto ids=read<std::uint32_t>(dir/"token_ids.u32");
        require(compact.size()==std::size_t(v)*h && ids.size()==v,"compact artifacts dimensions");
        require(std::filesystem::file_size(dir/"lm_head.bf16")==std::size_t(full_v)*h*2,"full head dimensions");
        Buffer<__nv_bfloat16> cw(compact.size()),fw(std::size_t(full_v)*h);
        Buffer<std::uint32_t> dids(v),mask(v/32); cw.upload(compact); dids.upload(ids);
        // Stream source head without allocating a 1,940 MiB host vector.
        std::ifstream f(dir/"lm_head.bf16",std::ios::binary);
        std::vector<__nv_bfloat16> chunk(4u<<20);
        for (std::size_t offset=0;offset<fw.count;) {
            auto count=std::min(chunk.size(),fw.count-offset);
            require(bool(f.read(reinterpret_cast<char*>(chunk.data()),count*2)),"full head read");
            check(cudaMemcpy(fw.p+offset,chunk.data(),count*2,cudaMemcpyHostToDevice)); offset+=count;
        }
        // Independently read every selected full-head row back from GPU.
        std::vector<__nv_bfloat16> row(h);
        for (int i=0;i<v;++i) {
            require(ids[i]<full_v,"token ID bounds");
            check(cudaMemcpy(row.data(),fw.p+std::size_t(ids[i])*h,h*2,cudaMemcpyDeviceToHost));
            require(std::memcmp(row.data(),compact.data()+std::size_t(i)*h,h*2)==0,"real compact row mismatch");
        }
        edge_cases();
        tp::abi::DeviceSpec spec{}; check(tp::host::probe_device(0,spec));
        std::cout<<tp::host::format_device_spec(spec)<<'\n';
        tp::abi::TargetProfile profile{}; profile.workspace_bytes=32u<<20;
        Buffer<std::uint8_t> workspace(profile.workspace_bytes);
        tp::motor::CompactLexiconHead head{cw.p,dids.p,v,h};
        std::cout<<"Real checkpoint weights: compact=4194304 bytes (4 MiB); full=2034237440 bytes (1940 MiB)\n";
        std::cout<<"CUDA Event means: compact 200 iterations, full 30 iterations, 10 warmups each; effective weight bandwidth (warm compact may hit L2)\n";
        std::cout<<"M compact_us full_us speedup compact_GB/s full_GB/s legal_top1 max_logit_delta result\n";
        for (int m: {1,8,16}) {
            auto hx=activations(m,h); Buffer<__nv_bfloat16> x(hx.size()); x.upload(hx);
            Buffer<float> logits(std::size_t(m)*full_v),compact_logits(std::size_t(m)*v);
            Buffer<HeadResult> co(m),fo(m);
            Buffer<std::uint8_t> scratch(tp::motor::compact_head_workspace_bytes(m,v));
            tp::ops::Bf16GemmPlan plan;
            check(plan.prepare(spec,profile,{m,full_v,h,0,0,0,true},x.p,fw.p,logits.p,workspace.p,workspace.count));
            auto small=[&](cudaStream_t stream) { check(tp::motor::compact_head(head,x.p,m,nullptr,co.p,scratch.p,scratch.count,nullptr,stream)); };
            auto full=[&](cudaStream_t stream) { check(tp::motor::full_lm_head(plan,x.p,fw.p,logits.p,dids.p,v,nullptr,fo.p,stream)); };
            int matches=0; double max_delta=0;
            full(nullptr); small(nullptr); sync(); compare(co.download(),fo.download(),matches,max_delta);
            // Full optional logits agreement, unrestricted compact argmax, and DFA masks.
            auto hfull=logits.download();
            for (int mode=0;mode<3;++mode) {
                std::vector<std::uint32_t> bits(v/32,mode==0?0xffffffffu:(mode==1?0x92492492u:0)); mask.upload(bits);
                check(tp::motor::compact_head(head,x.p,m,mask.p,co.p,scratch.p,scratch.count,compact_logits.p));
                check(tp::motor::full_head_argmax(logits.p,m,full_v,dids.p,v,mask.p,fo.p)); sync();
                compare(co.download(),fo.download(),matches,max_delta);
                auto hc=compact_logits.download(); double max_abs=0,r=0;
                for (int a=0;a<m;++a) for (int b=0;b<v;++b) {
                    if (!((bits[b/32]>>(b%32))&1)) { require(std::isinf(hc[a*v+b]) && hc[a*v+b]<0,"masked optional logit"); continue; }
                    float ref=hfull[std::size_t(a)*full_v+ids[b]];
                    r=std::max(r,std::abs(double(ref))); max_abs=std::max(max_abs,std::abs(double(hc[a*v+b])-ref));
                }
                require(max_abs<=3e-5*std::max(r,1.0),"optional logits differ");
            }
            check(tp::motor::full_head_argmax(logits.p,m,full_v,nullptr,0,nullptr,fo.p)); auto unrestricted=fo.download();
            for (int a=0;a<m;++a) {
                auto start=hfull.begin()+std::size_t(a)*full_v;
                unsigned best=static_cast<unsigned>(std::max_element(start,start+full_v)-start);
                require(unrestricted[a].token_id==best && unrestricted[a].best_compact_idx==best,"unrestricted full argmax");
            }
            graph_check(small); auto captured=co.download(); small(nullptr); sync(); auto eager=co.download();
            require(std::memcmp(captured.data(),eager.data(),eager.size()*sizeof(HeadResult))==0,"compact graph/eager mismatch");
            graph_check(full); full(nullptr); small(nullptr); sync();
            // 100% match on the exact benchmark inputs (all 512 compact IDs legal).
            int bench_matches=0; double bench_delta=0; compare(co.download(),fo.download(),bench_matches,bench_delta);
            double us_small=latency([&]{small(nullptr);},200);
            double us_full=latency([&]{full(nullptr);},30);
            require(matches==m*4 && bench_matches==m,"legal Top-1 match count");
            std::cout<<m<<' '<<std::fixed<<std::setprecision(6)<<us_small<<' '<<us_full<<' '<<us_full/us_small<<' '
                     <<double(cw.count*2)/(us_small*1000)<<' '<<double(fw.count*2)/(us_full*1000)<<' '
                     <<bench_matches<<'/'<<m<<' '<<std::scientific<<std::setprecision(8)<<bench_delta<<" PASS\n";
        }
        std::cout<<"PASS: 100% legal-vocab compact index + token ID Top-1 and FP32 logit agreement; DFA masks, empty masks, ties, optional logits, unrestricted argmax, graph replay, zero observed post-warmup allocations\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
