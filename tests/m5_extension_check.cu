// Standalone build (root CMake and all Cortex/ABI contracts unchanged):
// nvcc -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I.
// tests/m5_extension_check.cu motor/decision/decision_probe.cu
// retina/router/visual_router.cu cortex/mtp/mtp_head.cu
// cortex/ops/norm/norm_ops.cu cortex/ops/rope/rope_ops.cu
// motor/readout/readout_head.cu motor/readout/compact_head.cu
// cortex/ops/bf16/bf16_gemm.cu core/host/device_probe.cpp
// motor/lexicon/lexicon.cpp motor/grammar/motor_grammar.cpp
// clock/transaction/shadow_tx.cu -lcublas -lcublasLt -o m5_extension_check
// Run: flock /tmp/tokenophobia-gpu.lock ./m5_extension_check
#include "motor/decision/decision_probe.hpp"
#include "retina/router/visual_router.hpp"
#include "cortex/mtp/mtp_head.hpp"
#include "motor/burst/proposal_source.hpp"
#include "clock/transaction/shadow_tx.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace {
using namespace tp;
std::string fixture_dir="tests/data";
std::string model="/home/dry/data/models/OpenSkydive-9B-preview";
void require(bool b,const std::string& m) { if(!b) throw std::runtime_error(m); }
void check(const host::Status& s) { require(s.ok(),s.message()); }
void cu(cudaError_t e) { check(host::Status::cuda(e,"M5 CUDA")); }
struct Stream {
    cudaStream_t value{};
    Stream() { cu(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
    operator cudaStream_t() const { return value; }
};
template<class T> struct Device {
    T* p{}; std::size_t n{};
    explicit Device(std::size_t count):n(count) { cu(cudaMalloc(&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    void upload(const T* source) { cu(cudaMemcpy(p,source,n*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> read() const { std::vector<T> out(n); cu(cudaMemcpy(out.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return out; }
};
struct Record {
    std::uint32_t dtype{};
    std::vector<std::uint32_t> shape;
    std::vector<unsigned char> bytes;
    template<class T> std::vector<T> as() const {
        require(bytes.size()%sizeof(T)==0,"fixture element size");
        std::vector<T> r(bytes.size()/sizeof(T)); std::memcpy(r.data(),bytes.data(),bytes.size()); return r;
    }
};
using Records=std::map<std::string,Record>;
Records fixture(const std::string& path) {
    std::ifstream f(path,std::ios::binary);
    auto read=[&](void* p,std::size_t n) { require(bool(f.read(static_cast<char*>(p),n)),"truncated fixture "+path); };
    char magic[8]; read(magic,8); require(std::string(magic,8)=="TPM5REF1","fixture magic");
    std::uint32_t count; read(&count,4); require(count<128,"fixture record count");
    Records records;
    for(unsigned i=0;i<count;++i) {
        std::uint32_t len,rank; read(&len,4); require(len<256,"fixture name");
        std::string name(len,' '); read(name.data(),len);
        Record r; read(&r.dtype,4); read(&rank,4); require(r.dtype<4 && rank<=4,"fixture dtype/rank");
        r.shape.resize(rank); read(r.shape.data(),rank*4);
        std::uint64_t n; read(&n,8); std::uint64_t elements=1;
        for(auto d:r.shape) { require(d>0 && d<=16384,"fixture shape"); elements*=d; }
        require(n==elements*(r.dtype==1 ? 2:4) && n<64*1024*1024,"fixture size");
        r.bytes.resize(n); read(r.bytes.data(),n); require(records.emplace(name,std::move(r)).second,"duplicate record");
    }
    require(f.peek()==std::char_traits<char>::eof(),"fixture trailing data"); return records;
}
struct Accuracy { double cosine{},rel_l2{},max_abs{}; };
Accuracy accuracy(const std::vector<float>& actual,const std::vector<float>& expected) {
    require(actual.size()==expected.size(),"comparison size");
    double dot=0,a2=0,b2=0,err=0,maxerr=0;
    for(std::size_t i=0;i<actual.size();++i) {
        require(std::isfinite(actual[i]) && std::isfinite(expected[i]),"nonfinite result");
        double a=actual[i],b=expected[i],d=a-b;
        dot+=a*b; a2+=a*a; b2+=b*b; err+=d*d; maxerr=std::max(maxerr,std::abs(d));
    }
    return {dot/std::sqrt(std::max(1e-300,a2*b2)),std::sqrt(err/std::max(1e-300,b2)),maxerr};
}
std::vector<float> floats(const std::vector<__nv_bfloat16>& x) {
    std::vector<float> r; r.reserve(x.size()); for(auto v:x) r.push_back(__bfloat162float(v)); return r;
}
// Successful capture also exercises the no-runtime-allocation contract. Report
// CUDA Event elapsed GPU time, averaged across replay (host submission excluded).
float latency(const std::function<void()>& fn,cudaStream_t stream,int count=100) {
    for(int i=0;i<3;++i) fn(); cu(cudaStreamSynchronize(stream));
    cudaGraph_t graph{}; cudaGraphExec_t executable{};
    cu(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)); fn();
    cu(cudaStreamEndCapture(stream,&graph)); cu(cudaGraphInstantiate(&executable,graph,0));
    std::size_t nodes_count=0; cu(cudaGraphGetNodes(graph,nullptr,&nodes_count));
    std::vector<cudaGraphNode_t> nodes(nodes_count); cu(cudaGraphGetNodes(graph,nodes.data(),&nodes_count));
    for(auto node:nodes) {
        cudaGraphNodeType type{}; cu(cudaGraphNodeGetType(node,&type));
        require(type!=cudaGraphNodeTypeMemAlloc && type!=cudaGraphNodeTypeMemFree,"runtime graph allocation/free node");
    }
    cudaEvent_t start{},end{}; cu(cudaEventCreate(&start)); cu(cudaEventCreate(&end));
    cu(cudaGraphLaunch(executable,stream)); cu(cudaStreamSynchronize(stream));
    cu(cudaEventRecord(start,stream));
    for(int i=0;i<count;++i) cu(cudaGraphLaunch(executable,stream));
    cu(cudaEventRecord(end,stream)); cu(cudaEventSynchronize(end));
    float ms{}; cu(cudaEventElapsedTime(&ms,start,end));
    cu(cudaEventDestroy(start)); cu(cudaEventDestroy(end));
    cu(cudaGraphExecDestroy(executable)); cu(cudaGraphDestroy(graph));
    return ms*1000/count;
}
void decision_test(cudaStream_t stream) {
    auto f=fixture(fixture_dir+"/m5_decision_ref.bin");
    auto w=f.at("weights").as<float>(),b=f.at("bias").as<float>();
    auto hidden=f.at("hidden").as<__nv_bfloat16>();
    auto thresholds=f.at("thresholds").as<float>();
    motor::DecisionProbeConfig c; c.dimension=12; c.max_m=4;
    c.temperature=f.at("temperature").as<float>()[0]; std::copy_n(thresholds.data(),3,c.thresholds);
    motor::DecisionProbeHead head,bad;
    auto invalid=c; invalid.temperature=0;
    require(!bad.initialize(w.data(),b.data(),invalid),"zero temperature accepted");
    invalid.temperature=NAN; require(!bad.initialize(w.data(),b.data(),invalid),"NaN temperature accepted");
    check(head.initialize(w.data(),b.data(),c));
    Device<__nv_bfloat16> x(hidden.size()); x.upload(hidden.data());
    Device<abi::DecisionResult> decisions(4); Device<motor::HeadResult> heads(4); Device<float> diagnostics(4*36);
    head.bind_decisions(decisions.p);
    motor::IReadoutHead* polymorphic=&head;
    auto desc=polymorphic->descriptor();
    require(polymorphic->kind()==abi::ReadoutKind::DecisionProbe && desc.kind==polymorphic->kind() &&
        desc.semantics==abi::ScoreSemantics::PairwiseLogOdds && desc.hidden_dim==4096 && desc.output_dim==12 &&
        desc.weights && desc.bias && desc.output==reinterpret_cast<abi::DeviceAddr>(decisions.p) &&
        desc.weight_dtype==abi::DType::FP32 && desc.output_dtype==abi::DType::FP32,"decision descriptor");
    require(polymorphic->gpu_scratch_bytes()==0,"unexpected decision workspace");
    check(polymorphic->execute(x.p,4,nullptr,heads.p,diagnostics.p,stream)); cu(cudaStreamSynchronize(stream));
    auto d=decisions.read(); auto h=heads.read();
    auto expected=f.at("results").as<float>(); auto flags=f.at("flags").as<int>(); auto classes=f.at("classes").as<int>();
    std::vector<float> actual;
    for(int i=0;i<4;++i) {
        require(d[i].flags==static_cast<unsigned>(flags[i]) && d[i].action_class==static_cast<unsigned>(classes[i]),"decision class/flags");
        require(h[i].token_id==d[i].action_class && h[i].best_logit==d[i].confidence,"polymorphic decision HeadResult");
        actual.insert(actual.end(),{d[i].confidence,d[i].margin,d[i].cursor_dx,d[i].cursor_dy,d[i].urgency,d[i].uncertainty});
    }
    auto a=accuracy(actual,expected),l=accuracy(diagnostics.read(),f.at("diagnostics").as<float>());
    require(a.max_abs<=1e-4 && l.max_abs<=1e-4,"decision numerical tolerance");
    check(head.execute_decision(x.p,4,decisions.p,nullptr,stream)); cu(cudaStreamSynchronize(stream));
    auto typed=decisions.read(); require(std::memcmp(typed.data(),d.data(),d.size()*sizeof(d[0]))==0,"typed vs polymorphic decision mismatch");
    require(x.read().size()==hidden.size(),"hidden size"); auto unchanged=x.read();
    require(std::memcmp(unchanged.data(),hidden.data(),hidden.size()*2)==0,"probe mutated hidden");
    unsigned mask=1; require(!polymorphic->execute(x.p,1,&mask,heads.p,nullptr,stream),"decision accepted token mask");
    require(!polymorphic->execute(x.p,5,nullptr,heads.p,nullptr,stream),"decision accepted oversized batch");
    float us=latency([&] { check(polymorphic->execute(x.p,1,nullptr,heads.p,diagnostics.p,stream)); },stream);
    require(us<50,"decision latency >= 50us");
    std::cout<<"PASS DecisionProbeHead: results_max_abs="<<a.max_abs<<" diagnostics_max_abs="<<l.max_abs
        <<" m1_us="<<us<<" decode_tokens=0 typed/polymorphic=bitwise_equal\n";
    motor::DecisionProbeHead regression; c.semantics=abi::ScoreSemantics::Regression;
    check(regression.initialize(w.data(),b.data(),c)); require(regression.descriptor().semantics==c.semantics,"regression descriptor");
}
void router_test(cudaStream_t stream) {
    auto f=fixture(fixture_dir+"/m5_router_ref.bin");
    auto visual=f.at("visual").as<__nv_bfloat16>(),goal=f.at("goal").as<__nv_bfloat16>(),action=f.at("action").as<__nv_bfloat16>();
    auto initial=f.at("state").as<float>(); auto cursor=f.at("cursor").as<float>();
    int time=f.at("time").as<int>()[0];
    Device<__nv_bfloat16> v(visual.size()),g(4096),a(4096);
    v.upload(visual.data()); g.upload(goal.data()); a.upload(action.data());
    Device<float> state(256),reset(256),shadow(256); reset.upload(initial.data());
    retina::HybridRetinaVisualRouter router; check(router.initialize(fixture_dir+"/m5_router_weights.bin"));
    require(router.tensor_count()==35,"router weight count");
    abi::FrontierView frontier{}; frontier.router_state=reinterpret_cast<abi::DeviceAddr>(state.p);
    abi::VisualTokenPlan plan{};
    for(int k:{880,200,64}) {
        state.upload(initial.data());
        check(router.route(v.p,g.p,a.p,frontier,k,cursor[0],cursor[1],912,time,plan,stream)); cu(cudaStreamSynchronize(stream));
        require(plan.global_tokens==static_cast<unsigned>(k) && plan.fovea_tokens==4 && plan.total_tokens==static_cast<unsigned>(k+4) &&
            plan.hidden_dim==4096 && plan.frame_id==912 && plan.embeddings && plan.position_plan,"visual ABI plan");
        std::vector<float> scores(880); cu(cudaMemcpy(scores.data(),router.salience_scores(),880*4,cudaMemcpyDeviceToHost));
        auto sc=accuracy(scores,f.at("scores").as<float>()),st=accuracy(state.read(),f.at("state"+std::to_string(k)).as<float>());
        require(sc.cosine>=.9999 && st.cosine>=.9999,"router score/state accuracy");
        std::vector<int> indices(k+4); cu(cudaMemcpy(indices.data(),router.selected_indices(),(k+4)*4,cudaMemcpyDeviceToHost));
        require(indices==f.at("indices"+std::to_string(k)).as<int>(),"router exact topK/fovea indices");
        abi::PositionPlan pp{}; cu(cudaMemcpy(&pp,reinterpret_cast<void*>(plan.position_plan),sizeof(pp),cudaMemcpyDeviceToHost));
        auto hostpp=router.positions(); require(std::memcmp(&pp,&hostpp,sizeof(pp))==0 && pp.count==plan.total_tokens,"position plan ABI");
        std::vector<int> t(k+4),h(k+4),w(k+4);
        cu(cudaMemcpy(t.data(),reinterpret_cast<void*>(pp.positions_t),(k+4)*4,cudaMemcpyDeviceToHost));
        cu(cudaMemcpy(h.data(),reinterpret_cast<void*>(pp.positions_h),(k+4)*4,cudaMemcpyDeviceToHost));
        cu(cudaMemcpy(w.data(),reinterpret_cast<void*>(pp.positions_w),(k+4)*4,cudaMemcpyDeviceToHost));
        std::vector<__nv_bfloat16> gathered((k+4)*4096);
        cu(cudaMemcpy(gathered.data(),reinterpret_cast<void*>(plan.embeddings),gathered.size()*2,cudaMemcpyDeviceToHost));
        for(int i=0;i<k+4;++i) {
            require(t[i]==time && h[i]==indices[i]/40 && w[i]==indices[i]%40,"original spatial coordinate lost");
            require(std::memcmp(gathered.data()+i*4096,visual.data()+indices[i]*4096,8192)==0,"router embedding gather");
        }
        float us=latency([&] {
            cu(cudaMemcpyAsync(state.p,reset.p,1024,cudaMemcpyDeviceToDevice,stream));
            check(router.route(v.p,g.p,a.p,frontier,k,cursor[0],cursor[1],912,time,plan,stream));
        },stream);
        std::cout<<"PASS HybridRetinaVisualRouter CONTRACT K="<<k<<" score_cos="<<sc.cosine<<" score_max_abs="<<sc.max_abs
            <<" state_cos="<<st.cosine<<" state_max_abs="<<st.max_abs<<" us_with_state_reset="<<us<<" exact_indices/coordinates/embeddings=yes\n";
    }
    // Corner clipping still yields four distinct cursor-anchor patches.
    state.upload(initial.data()); check(router.route(v.p,g.p,a.p,frontier,64,1000,-10,913,time,plan,stream)); cu(cudaStreamSynchronize(stream));
    int edge[4]; cu(cudaMemcpy(edge,router.selected_indices()+64,16,cudaMemcpyDeviceToHost));
    require(std::vector<int>(edge,edge+4)==std::vector<int>({38,39,78,79}),"edge cursor fovea");
    state.upload(initial.data());
    clock::ShadowTransactionManager tx; clock::FrontierBankGeometry geometry{0,0,0,256*sizeof(float)};
    check(tx.initialize(geometry,{0,0,0,reinterpret_cast<abi::DeviceAddr>(state.p)},
        {0,0,0,reinterpret_cast<abi::DeviceAddr>(shadow.p)},frontier));
    check(tx.begin_transaction(stream));
    check(router.route(v.p,g.p,a.p,tx.shadow_frontier(),64,cursor[0],cursor[1],914,time,plan,stream)); cu(cudaStreamSynchronize(stream));
    auto mutated=shadow.read(); require(std::memcmp(mutated.data(),initial.data(),1024)!=0,"shadow did not mutate");
    check(tx.abort_transaction()); auto canonical=state.read();
    require(tx.canonical_frontier().router_state==frontier.router_state && std::memcmp(canonical.data(),initial.data(),1024)==0,"abort contaminated canonical router state");
    check(tx.begin_transaction(stream));
    check(router.route(v.p,g.p,a.p,tx.shadow_frontier(),64,cursor[0],cursor[1],915,time,plan,stream));
    check(tx.propose(1)); check(tx.verify(1)); check(tx.commit_transaction(1,{},stream)); cu(cudaStreamSynchronize(stream));
    require(tx.canonical_frontier().router_state==reinterpret_cast<abi::DeviceAddr>(shadow.p) && tx.stats().fast_publishes==1,"router fast publish");
    require(shadow.read()==mutated,"fast publish changed routed state");
    canonical=state.read(); require(std::memcmp(canonical.data(),initial.data(),1024)==0,"commit modified old canonical bank");
    std::cout<<"PASS router transactions: abort bitwise canonical rollback; commit fast-publish\n";
}
// Composition-only adapter. Cortex MTP knows neither motor nor grammar. The
// grammar is copied and advanced locally; proposals never commit model state.
class MtpProposalSource final : public motor::IProposalSource {
    cortex::MtpHead& mtp_;
    motor::IReadoutHead& readout_;
    const motor::MotorLexicon& lex_;
    const __nv_bfloat16* embeddings_;
    const __nv_bfloat16* initial_;
    cudaStream_t stream_;
    mutable Device<__nv_bfloat16> hidden_{4096},next_{4096},keys_{8*1024},values_{8*1024};
    mutable Device<unsigned> mask_{16};
    mutable Device<motor::HeadResult> result_{1};
public:
    MtpProposalSource(cortex::MtpHead& mtp,motor::IReadoutHead& head,const motor::MotorLexicon& lex,
        const __nv_bfloat16* embeddings,const __nv_bfloat16* initial,cudaStream_t stream):
        mtp_(mtp),readout_(head),lex_(lex),embeddings_(embeddings),initial_(initial),stream_(stream) {}
    std::uint32_t propose(std::span<const abi::TokenId> committed,const motor::MotorGrammar& grammar,
        std::uint32_t max_len,abi::TokenId* candidates) const override {
        if(!max_len || !candidates || committed.empty()) return 0;
        auto local=lex_.local_id(committed.back()); if(local<0) return 0;
        auto state=grammar;
        cu(cudaMemcpyAsync(hidden_.p,initial_,8192,cudaMemcpyDeviceToDevice,stream_));
        unsigned count=0;
        while(count<std::min(max_len,8u) && !state.is_complete() && !state.is_thought_escape() && !state.is_error()) {
            check(mtp_.predict_next_hidden(hidden_.p,embeddings_+local*4096,static_cast<int>(committed.size()+count),
                {keys_.p,values_.p,8,static_cast<int>(count)},next_.p,stream_));
            std::array<unsigned,16> mask{}; state.legal_mask(mask.data());
            cu(cudaMemcpyAsync(mask_.p,mask.data(),sizeof(mask),cudaMemcpyHostToDevice,stream_));
            check(readout_.execute(next_.p,1,mask_.p,result_.p,nullptr,stream_));
            motor::HeadResult result{};
            cu(cudaMemcpyAsync(&result,result_.p,sizeof(result),cudaMemcpyDeviceToHost,stream_)); cu(cudaStreamSynchronize(stream_));
            if(result.token_id==abi::kInvalidToken) break;
            require(state.is_legal(result.token_id),"MTP adapter emitted illegal candidate");
            check(state.advance(result.token_id)); candidates[count++]=result.token_id;
            local=lex_.local_id(result.token_id);
            cu(cudaMemcpyAsync(hidden_.p,next_.p,8192,cudaMemcpyDeviceToDevice,stream_));
        }
        cu(cudaStreamSynchronize(stream_)); return count;
    }
};
void mtp_test(cudaStream_t stream) {
    auto f=fixture(fixture_dir+"/m5_mtp_ref.bin");
    cortex::MtpHead corrupt; require(!corrupt.initialize(model+"/config.json") && corrupt.tensor_count()==0,"MTP accepted invalid image");
    cortex::MtpHead mtp; check(mtp.initialize(model+"/model-mtp-preserved.safetensors"));
    require(mtp.tensor_count()==15,"MTP tensor count");
    auto initial=f.at("hidden").as<__nv_bfloat16>(),embeds=f.at("embeddings").as<__nv_bfloat16>();
    auto positions=f.at("positions").as<int>();
    Device<__nv_bfloat16> h(4096),e(8192),out(4096),keys(2*1024),values(2*1024);
    h.upload(initial.data()); e.upload(embeds.data());
    for(int step=0;step<2;++step) {
        check(mtp.predict_next_hidden(h.p,e.p+step*4096,positions[step],{keys.p,values.p,2,step},out.p,stream)); cu(cudaStreamSynchronize(stream));
        auto actual=out.read(); auto expected=f.at("output"+std::to_string(step)).as<__nv_bfloat16>();
        auto a=accuracy(floats(actual),floats(expected));
        require(a.cosine>=.9998 && a.rel_l2<=.015,"MTP hidden tolerance");
        std::cout<<"PASS MtpHead step="<<step<<" cos="<<a.cosine<<" rel_l2="<<a.rel_l2<<" max_abs="<<a.max_abs<<" position="<<positions[step]<<"\n";
        cu(cudaMemcpyAsync(h.p,out.p,8192,cudaMemcpyDeviceToDevice,stream));
    }
    // Null cache implements true single-step attention at a nonzero position.
    h.upload(initial.data());
    check(mtp.predict_next_hidden(h.p,e.p,positions[0],{},out.p,stream)); cu(cudaStreamSynchronize(stream));
    auto single=accuracy(floats(out.read()),floats(f.at("output0").as<__nv_bfloat16>()));
    require(single.cosine>=.9998 && single.rel_l2<=.015,"MTP single-step cache semantics");
    require(!mtp.predict_next_hidden(h.p,e.p,0,{keys.p,values.p,2,2},out.p,stream),"MTP cache overflow accepted");
    float us=latency([&] { check(mtp.predict_next_hidden(h.p,e.p,positions[0],{},out.p,stream)); },stream,30);
    std::cout<<"PASS MtpHead single_step_us="<<us<<" (CUDA Graph replay, CUDA Events)\n";
    motor::MotorLexicon lex; auto ids=f.at("compact_ids").as<int>(); auto weights=f.at("compact_weights").as<std::uint16_t>();
    require(ids.size()==512 && weights.size()==512*4096,"compact fixture dimensions");
    lex.weights=weights; lex.global_to_local.assign(248320,-1);
    for(int i=0;i<512;++i) { lex.local_to_global[i]=ids[i]; lex.global_to_local[ids[i]]=i; }
    check(lex.load_tokenizer(model+"/tokenizer.json"));
    motor::CompactLexiconReadout compact; check(compact.initialize(lex,1));
    motor::IReadoutHead* readout=&compact;
    auto embedding_rows=f.at("compact_embeddings").as<__nv_bfloat16>();
    Device<__nv_bfloat16> table(embedding_rows.size()); table.upload(embedding_rows.data());
    MtpProposalSource adapter(mtp,*readout,lex,table.p,h.p,stream);
    motor::IProposalSource* source=&adapter;
    motor::MotorGrammar grammar(lex); check(grammar.advance(248077));
    const std::array<abi::TokenId,1> history={248077}; std::array<abi::TokenId,8> candidates{};
    cudaEvent_t start{},end{}; cu(cudaEventCreate(&start)); cu(cudaEventCreate(&end));
    cu(cudaEventRecord(start,stream)); auto n=source->propose(history,grammar,3,candidates.data());
    cu(cudaEventRecord(end,stream)); cu(cudaEventSynchronize(end)); float ms=0; cu(cudaEventElapsedTime(&ms,start,end));
    cu(cudaEventDestroy(start)); cu(cudaEventDestroy(end));
    require(n>0 && n<=3,"MTP adapter did not propose");
    auto validation=grammar;
    for(unsigned i=0;i<n;++i) { require(validation.is_legal(candidates[i]),"adapter illegal token"); check(validation.advance(candidates[i])); }
    require(grammar.is_legal(candidates[0]),"adapter mutated caller grammar");
    std::cout<<"PASS MtpProposalSource + IReadoutHead + MotorGrammar: proposals="<<n<<" sequence_us_including_host_sync="<<ms*1000<<" tokens=";
    for(unsigned i=0;i<n;++i) std::cout<<candidates[i]<<",";
    std::cout<<"\n";
}
}
int main(int argc, char** argv) {
    if(argc>1) model=argv[1];
    if(argc>2) fixture_dir=argv[2];
    try {
        std::cout<<std::setprecision(12);
        Stream stream;
        decision_test(stream); router_test(stream); mtp_test(stream);
        cu(cudaStreamSynchronize(stream));
        std::cout<<"ALL IMPLEMENTED CONTRACT CHECKS PASS. Router original-v62 equivalence remains UNVERIFIED: forward source unavailable.\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<"\n"; return 1; }
}
