/* Standalone build (from repository root):
// nvcc -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I. \
// tests/m5_island_bench.cu islands/gdn_island/gdn_state_island.cu \
// islands/motor_island/motor_verify_island.cu cortex/gdn/gdn_ops.cu \
// cortex/ops/norm/norm_ops.cu motor/readout/compact_head.cu \
// motor/readout/readout_head.cu motor/burst/suffix_burst.cu \
// cortex/ops/bf16/bf16_gemm.cu cortex/trunk/checkpoint_loader.cpp \
// motor/lexicon/lexicon.cpp motor/grammar/motor_grammar.cpp \
// core/host/device_probe.cpp -lcublasLt -lcublas -L/path/to/audit \
// -ltp_m1_allocation_audit -Xlinker -rpath -Xlinker /path/to/audit --cudart shared -o m5_island_bench
Prepare lexicon outside this tree: python -m forge pack-lexicon --model MODEL --output /tmp/m5.tplexicon
*/
#include "islands/gdn_island/gdn_state_island.hpp"
#include "islands/motor_island/motor_verify_island.hpp"
#include "cortex/ops/norm/norm_ops.hpp"
#include "cortex/trunk/checkpoint_loader.hpp"
#include "core/host/device_probe.hpp"
#include "motor/grammar/motor_grammar.hpp"
#include "tests/m1_test_utils.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>
#include <random>
#include <math_constants.h>

namespace {
using namespace tp;
using namespace tp::islands;
using m1::check;
using m1::require;
using B=__nv_bfloat16;
namespace gdn=tp::cortex::gdn;
std::mt19937 rng(20261224);
std::vector<float> randoms(std::size_t n,float scale=1) {
    std::normal_distribution<float> normal; std::vector<float> x(n);
    for(auto& v:x) v=normal(rng)*scale;
    return x;
}
void metric(const std::string& name,const std::vector<float>& x,const std::vector<float>& ref) {
    double ma=0,r=1,dd=0,rr=0;
    require(x.size()==ref.size(),"metric size");
    for(std::size_t i=0;i<x.size();++i) {
        require(std::isfinite(x[i]) && std::isfinite(ref[i]),"nonfinite GDN");
        double d=double(x[i])-ref[i]; ma=std::max(ma,std::abs(d)); r=std::max(r,std::abs(double(ref[i]))); dd+=d*d; rr+=double(ref[i])*ref[i];
    }
    double rel=rr?std::sqrt(dd/rr):(dd?INFINITY:0);
    std::cout<<name<<" max_abs="<<ma<<" R="<<r<<" rel_l2="<<rel<<'\n';
    require(ma<=5e-5*r && rel<=2e-5,"GDN numerical gate");
}
template<class F> float bench(F run) {
    for(int i=0;i<20;++i) run(nullptr);
    m1::sync();
    cudaEvent_t start{},stop{}; check(cudaEventCreate(&start)); check(cudaEventCreate(&stop));
    check(cudaEventRecord(start)); for(int i=0;i<200;++i) run(nullptr); check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop)); float ms{}; check(cudaEventElapsedTime(&ms,start,stop));
    check(cudaEventDestroy(start)); check(cudaEventDestroy(stop)); return ms*1000/200;
}
template<class T> void exact(const std::vector<T>& x,const std::vector<T>& y) {
    require(x.size()==y.size() && std::memcmp(x.data(),y.data(),x.size()*sizeof(T))==0,"graph replay is not bit exact");
}
void island_a(const abi::DeviceSpec& spec) {
    m1::Buffer<float> x(8192),tail(24576),state(524288),a(32),b(32),al(32),dt(32),z(4096),w(32768),nw(128);
    x.upload(randoms(x.count)); tail.upload(randoms(tail.count,.2f)); state.upload(randoms(state.count,.03f));
    a.upload(randoms(32)); b.upload(randoms(32)); al.upload(randoms(32,.2f)); dt.upload(randoms(32,.3f));
    z.upload(randoms(4096)); w.upload(randoms(w.count,.2f)); nw.upload(randoms(128));
    m1::Buffer<float> conv(8192),rt(24576),rs(524288),core(4096),ry(4096),ft(24576),fs(524288),fy(4096);
    gdn::Shape shape{1,16,32,128,128}; m1::Buffer<float> work(gdn::workspace_bytes(shape)/4);
    auto ref=[&](cudaStream_t s) {
        check(gdn::causal_conv1d(x.p,{w.p},tail.p,conv.p,rt.p,1,8192,true,s));
        gdn::Sequence seq{shape,conv.p,conv.p+2048,conv.p+4096,a.p,b.p,al.p,dt.p,state.p};
        // sequential itself launches normalize_qk + gates + state: five launches total.
        check(gdn::sequential(seq,core.p,rs.p,work.p,work.count*4,{},s));
        check(gdn::gated_rmsnorm(core.p,z.p,{nw.p},ry.p,32,128,1e-6f,s));
    };
    ref(nullptr); auto yref=ry.download(),sref=rs.download(),tref=rt.download();
    auto selected=select_gdn_island_tile(spec);
    float unfused=bench(ref);
    std::cout<<"A latency_us unfused="<<unfused<<'\n';
    GdnStateIsland args{x.p,tail.p,state.p,a.p,b.p,al.p,dt.p,z.p,{w.p},{nw.p},ft.p,fs.p,fy.p};
    for(int tile:{16,32,64,selected.tile_rows}) {
        auto fused=[&](cudaStream_t s){check(gdn_state_island(args,{tile},s));};
        fused(nullptr); metric("A/"+std::to_string(tile)+"/y",fy.download(),yref);
        metric("A/"+std::to_string(tile)+"/S",fs.download(),sref); metric("A/"+std::to_string(tile)+"/tail",ft.download(),tref);
        { m1::AllocationGuard guard; fused(nullptr); guard.finish(); }
        auto sy=fy.download(),ss=fs.download(),st=ft.download();
        m1::graph_check([&](cudaStream_t s){fused(s);}); exact(fy.download(),sy); exact(fs.download(),ss); exact(ft.download(),st);
        float latency=bench(fused); std::cout<<"A tile="<<tile<<" fused_us="<<latency<<" speedup="<<unfused/latency<<'\n';
        require(latency<unfused,"A has no net speedup");
    }
    // BF16 weights, null root/tail, extreme gates and in-place state update.
    m1::Buffer<B> bw(w.count),bn(128); std::vector<B> hw(w.count),hn(128);
    auto fw=w.download(),fn=nw.download();
    for(std::size_t i=0;i<hw.size();++i) hw[i]=__float2bfloat16(fw[i]);
    for(int i=0;i<128;++i) hn[i]=__float2bfloat16(fn[i]);
    bw.upload(hw); bn.upload(hn);
    args.conv_weight={bw.p,gdn::WeightType::BF16}; args.norm_weight={bn.p,gdn::WeightType::BF16};
    args.initial_state=nullptr; args.initial_tail=nullptr;
    std::vector<float> extreme(32); for(int h=0;h<32;++h) extreme[h]=h%2?20:-20; a.upload(extreme); b.upload(extreme);
    check(gdn::causal_conv1d(x.p,args.conv_weight,nullptr,conv.p,rt.p,1,8192));
    gdn::Sequence seq{shape,conv.p,conv.p+2048,conv.p+4096,a.p,b.p,al.p,dt.p,nullptr};
    check(gdn::sequential(seq,core.p,rs.p,work.p,work.count*4));
    check(gdn::gated_rmsnorm(core.p,z.p,args.norm_weight,ry.p,32));
    check(gdn_state_island(args,selected)); metric("A/BF16/null/y",fy.download(),ry.download()); metric("A/BF16/null/S",fs.download(),rs.download());
    metric("A/BF16/null/tail",ft.download(),rt.download());
    args.initial_state=fs.p; seq.initial_state=rs.p;
    check(gdn::sequential(seq,core.p,rs.p,work.p,work.count*4)); check(gdn_state_island(args,selected));
    metric("A/inplace/S",fs.download(),rs.download());
}
// Independent GPU-only prefix step of BurstVerifier, using unmasked logits.
// Host-return synchronization/copies in BurstVerifier::verify are deliberately
// excluded from CUDA-event comparison, as are its unnecessary staging copies.
__global__ void reference_prefix(const float* logits,const unsigned* ids,const unsigned* masks,
    const unsigned* candidates,unsigned length,unsigned bucket,motor::BurstVerifyResult* out,motor::HeadResult* heads,float* masked) {
    if(threadIdx.x || blockIdx.x) return;
    motor::BurstVerifyResult result{0,abi::kInvalidToken,-CUDART_INF_F,length,bucket}; bool accepting=true;
    for(unsigned i=0;i<length;++i) {
        motor::HeadResult best{abi::kInvalidToken,abi::kInvalidToken,-CUDART_INF_F};
        for(unsigned j=0;j<512;++j) {
            bool legal=(masks[i*16+j/32]>>(j%32))&1; float v=legal?logits[i*512+j]:-CUDART_INF_F;
            if(masked) masked[i*512+j]=v;
            if(legal && !isnan(v) && (v>best.best_logit || (v==best.best_logit && j<best.best_compact_idx))) best={j,ids[j],v};
        }
        if(heads) heads[i]=best;
        if(accepting) {
            if(best.best_compact_idx==abi::kInvalidToken || best.token_id!=candidates[i]) {
                result.next_token=best.token_id; result.next_logit=best.best_logit; accepting=false;
                if(!heads) break;
            } else ++result.accepted_len;
        }
    }
    *out=result;
}
// Kept instruction-for-instruction equivalent to suffix_burst.cu's private
// verify_prefix: benchmark the production prefix, without diagnostic work.
__global__ void production_prefix(const float* logits,const unsigned* ids,const unsigned* masks,
    const unsigned* candidates,unsigned length,unsigned bucket,motor::BurstVerifyResult* out) {
    if(threadIdx.x || blockIdx.x) return;
    motor::BurstVerifyResult r{0,abi::kInvalidToken,-CUDART_INF_F,length,bucket};
    for(unsigned i=0;i<length;++i) {
        unsigned best=abi::kInvalidToken; float score=-CUDART_INF_F;
        for(unsigned j=0;j<512;++j) {
            if(!((masks[i*16+j/32]>>(j%32))&1)) continue;
            const float v=logits[i*512+j];
            if(!isnan(v) && (v>score || (v==score && j<best))) { best=j; score=v; }
        }
        const unsigned pred=best==abi::kInvalidToken?abi::kInvalidToken:ids[best];
        if(best==abi::kInvalidToken || pred!=candidates[i]) {
            r.next_token=pred; r.next_logit=score; break;
        }
        ++r.accepted_len;
    }
    *out=r;
}
void same_result(const motor::BurstVerifyResult& x,const motor::BurstVerifyResult& y) {
    require(x.accepted_len==y.accepted_len && x.next_token==y.next_token && x.valid_len==y.valid_len &&
        x.bucket_capacity==y.bucket_capacity && x.next_logit==y.next_logit,"BurstVerifier mismatch");
}
void motor_tests(motor::MotorLexicon& lex,const B* norm,const abi::DeviceSpec& spec,bool synthetic) {
    motor::CompactLexiconReadout head; check(head.initialize(lex,8));
    motor::BurstVerifier verifier; check(verifier.initialize(lex,8)); auto desc=head.descriptor();
    motor::CompactLexiconHead compact{reinterpret_cast<const B*>(desc.weights),reinterpret_cast<const unsigned*>(desc.token_ids),512,4096};
    m1::Buffer<B> input(8*4096),normalized(8*4096); input.upload(m1::activations(8,4096));
    m1::Buffer<unsigned> masks(8*16),candidates(8);
    m1::Buffer<float> logits(8*512),masked(8*512),fused_logits(8*512);
    m1::Buffer<motor::HeadResult> rh(8),fh(8),unused(8);
    m1::Buffer<motor::BurstVerifyResult> rr(1),fr(1);
    m1::Buffer<unsigned> scratch((16+8*128*sizeof(motor::HeadResult))/4); check(cudaMemset(scratch.p,0,scratch.count*4));
    auto selected=select_motor_island_tile(spec);
    double max_logit_error=0; unsigned cases=0;
    for(unsigned m:{1u,2u,4u,8u}) {
        auto padded=m1::activations(8,4096);
        for(std::size_t i=m*4096;i<padded.size();++i) padded[i]=__float2bfloat16(NAN);
        input.upload(padded);
        std::vector<unsigned> hm(128,~0u),hc(8,abi::kInvalidToken);
        if(!synthetic) {
            // Real per-position DFA masks from distinct reachable states.
            motor::MotorGrammar grammar(lex);
            for(unsigned row=0;row<m;++row) {
                grammar.legal_mask(hm.data()+row*16);
                unsigned id=abi::kInvalidToken;
                for(unsigned j=0;j<512;++j) if((hm[row*16+j/32]>>(j%32))&1) { id=lex.local_to_global[j]; break; }
                if(id!=abi::kInvalidToken) check(grammar.advance(id)); else grammar.reset();
            }
        }
        masks.upload(hm); candidates.upload(hc);
        MotorVerifyIsland args{input.p,m>1?input.p+4096:nullptr,norm,compact,candidates.p,masks.p,m,m,fr.p,fh.p,fused_logits.p,scratch.p,scratch.count*4};
        auto ref=[&](cudaStream_t s) {
            check(cortex::norm::rmsnorm_bf16(input.p,norm,normalized.p,m,4096,1e-6f,cortex::norm::NormWeightMode::WeightOffsetPlusOne,s));
            check(head.execute(normalized.p,m,nullptr,unused.p,logits.p,s));
            reference_prefix<<<1,1,0,s>>>(logits.p,compact.token_ids,masks.p,candidates.p,m,m,rr.p,rh.p,masked.p);
            check(cudaGetLastError());
        };
        auto fused=[&](cudaStream_t s){check(motor_verify_island(args,selected,s));};
        ref(nullptr); auto predictions=rh.download();
        for(unsigned accept=0;accept<=m;++accept) {
            for(unsigned i=0;i<m;++i) hc[i]=i==accept?abi::kInvalidToken:predictions[i].token_id;
            candidates.upload(hc);
            // Test every tile configuration as well as the selected default.
            for(int v:{4,8}) for(int p:{1,2,4}) {
                ref(nullptr); check(motor_verify_island(args,{v,p}));
                auto fheads=fh.download(),rheads=rh.download();
                for(unsigned i=0;i<m;++i) require(std::memcmp(&fheads[i],&rheads[i],sizeof(motor::HeadResult))==0,"HeadResult not exact");
                auto fl=fused_logits.download(),rl=masked.download();
                for(unsigned i=0;i<m*512;++i) {
                    if(std::isinf(rl[i])) require(fl[i]==rl[i],"masked infinity mismatch");
                    else { require(std::isfinite(fl[i]),"nonfinite logit"); max_logit_error=std::max(max_logit_error,std::abs(double(fl[i])-rl[i])); }
                }
                same_result(fr.download()[0],rr.download()[0]);
                require(fr.download()[0].accepted_len==accept,"acceptance coverage");
                ++cases;
            }
            motor::BurstVerifyResult host{};
            check(verifier.verify(head,normalized.p,m>1?normalized.p+4096:nullptr,candidates.p,masks.p,m,m,host));
            same_result(fr.download()[0],host);
        }
        // Empty set cannot accept even the invalid sentinel candidate.
        auto saved=hm; std::fill(hm.begin(),hm.end(),0); masks.upload(hm); candidates.upload(std::vector<unsigned>(8,abi::kInvalidToken));
        ref(nullptr); fused(nullptr); same_result(fr.download()[0],rr.download()[0]); require(fr.download()[0].accepted_len==0,"empty accepts invalid");
        if(synthetic) {
            masks.upload(std::vector<unsigned>(128,~0u)); check(cudaMemset(input.p,0,input.count*2));
            ref(nullptr); fused(nullptr); auto tie=fh.download();
            for(unsigned i=0;i<m;++i) require(tie[i].best_compact_idx==0 && tie[i].best_logit==0,"tie-breaking");
            input.upload(m1::activations(8,4096));
        }
        masks.upload(saved); ref(nullptr); fused(nullptr);
        { m1::AllocationGuard guard; fused(nullptr); guard.finish(); }
        cudaStream_t stream{}; cudaGraph_t graph{}; cudaGraphExec_t exec{};
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)); fused(stream);
        check(cudaStreamEndCapture(stream,&graph)); check(cudaGraphInstantiate(&exec,graph,0));
        for(int update=0;update<3;++update) {
            auto h=m1::activations(8,4096); if(update) for(auto& value:h) value=__float2bfloat16(__bfloat162float(value)*(.5f*update)); input.upload(h);
            if(update==2) masks.upload(std::vector<unsigned>(128,0));
            if(update<2) {
                ref(nullptr); auto current=rh.download();
                for(unsigned i=0;i<m;++i) hc[i]=current[i].token_id;
                if(update==1) hc[m/2]=abi::kInvalidToken;
                candidates.upload(hc);
            }
            fused(nullptr); auto ey=fr.download(); auto eh=fh.download(); auto el=fused_logits.download();
            for(int replay=0;replay<5;++replay) {
                { m1::AllocationGuard guard; check(cudaGraphLaunch(exec,stream)); check(cudaStreamSynchronize(stream)); guard.finish(); }
                exact(fr.download(),ey); exact(fh.download(),eh); exact(fused_logits.download(),el);
                require(scratch.download()[0]==0,"completion counter not reset");
            }
        }
        check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph)); check(cudaStreamDestroy(stream));
        masks.upload(saved); input.upload(m1::activations(8,4096));
        // Performance uses dense masks: full identical work, no sparse-mask shortcut.
        masks.upload(std::vector<unsigned>(128,~0u));
        // Match production verify_prefix exactly for timing: no masked-logit
        // materialization, no extra head output, stop at the first rejection.
        auto gpu_chain=[&](cudaStream_t stream) {
            check(cortex::norm::rmsnorm_bf16(input.p,norm,normalized.p,m,4096,1e-6f,cortex::norm::NormWeightMode::WeightOffsetPlusOne,stream));
            check(head.execute(normalized.p,m,nullptr,unused.p,logits.p,stream));
            production_prefix<<<1,1,0,stream>>>(logits.p,compact.token_ids,masks.p,candidates.p,m,m,rr.p);
            check(cudaGetLastError());
        };
        ref(nullptr); fused(nullptr); auto dense_heads=rh.download();
        auto dense_actual=fused_logits.download(),dense_reference=masked.download();
        for(unsigned i=0;i<m*512;++i) {
            require(std::isfinite(dense_actual[i]) && std::isfinite(dense_reference[i]),"nonfinite dense logit");
            max_logit_error=std::max(max_logit_error,std::abs(double(dense_actual[i])-dense_reference[i]));
        }
        for(unsigned i=0;i<m;++i) hc[i]=dense_heads[i].token_id;
        candidates.upload(hc);
        if(!synthetic) for(int v:{4,8}) for(int p:{1,2,4}) {
            float us=bench([&](cudaStream_t stream){check(motor_verify_island(args,{v,p},stream));});
            std::cout<<"B/ablation M="<<m<<" vocab_rows="<<v<<" rows_per_pass="<<p<<" fused_us="<<us<<'\n';
        }
        for(bool reject:{false,true}) {
            if(reject) { hc[0]=abi::kInvalidToken; candidates.upload(hc); }
            gpu_chain(nullptr); fused(nullptr); same_result(fr.download()[0],rr.download()[0]);
            float unfused=bench(gpu_chain),latency=bench(fused);
            std::cout<<(synthetic?"B/synthetic":"B/real")<<" M="<<m<<" accept="<<(reject?0:m)<<" unfused_us="<<unfused<<" fused_us="<<latency<<" speedup="<<unfused/latency<<'\n';
            if(!synthetic) require(latency<unfused,"B has no net speedup");
        }
        // Optional outputs and padding: only valid_len rows must be read/written.
        args.heads_out=nullptr; args.logits_out=nullptr; args.bucket_capacity=8; fused(nullptr);
        require(fr.download()[0].bucket_capacity==8,"bucket metadata");
    }
    std::cout<<(synthetic?"B/synthetic":"B/real")<<" cases="<<cases<<" max_abs_logit="<<max_logit_error<<" exact heads/prefix PASS; graph replay bit-exact; allocations=0\n";
    require(max_logit_error<=1e-4,"B logit numerical gate");
}
}
int main(int argc,char** argv) {
    try {
        std::cout<<std::setprecision(12);
        m1::audit_self_test(); abi::DeviceSpec spec{}; check(host::probe_device(0,spec));
        std::cout<<host::format_device_spec(spec)<<'\n';
        auto at=select_gdn_island_tile(spec); auto bt=select_motor_island_tile(spec);
        std::cout<<"selected A="<<at.tile_rows<<" B vocab_rows="<<bt.vocab_rows<<" rows_per_pass="<<bt.rows_per_pass<<'\n';
        island_a(spec);
        const char* model=argc>2?argv[2]:"/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4";
        cortex::trunk::CheckpointLoader loader; loader.load(model);
        motor::MotorLexicon lex; check(lex.load(argc>1?argv[1]:"/tmp/m5.tplexicon"));
        check(lex.load_tokenizer(std::string(model)+"/tokenizer.json"));
        std::cout<<"Loaded real checkpoint final_norm and compact lexicon\n";
        motor_tests(lex,loader.weights().final_norm,spec,false);
        motor::MotorLexicon synthetic; synthetic.weights.resize(512ull*4096,0);
        for(unsigned i=0;i<512;++i) synthetic.local_to_global[i]=1000+i;
        motor_tests(synthetic,loader.weights().final_norm,spec,true);
        std::cout<<"100% PASS: M5 islands\n";
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
