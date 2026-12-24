// Standalone build (root CMake and all Cortex/ABI contracts unchanged):
// nvcc -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I.
// tests/m5_extension_check.cu motor/decision/decision_probe.cu
// cortex/mtp/mtp_head.cu
// cortex/ops/norm/norm_ops.cu cortex/ops/rope/rope_ops.cu
// motor/readout/readout_head.cu motor/readout/compact_head.cu
// cortex/ops/bf16/bf16_gemm.cu core/host/device_probe.cpp
// motor/lexicon/lexicon.cpp motor/grammar/motor_grammar.cpp
// -lcublas -lcublasLt -o m5_extension_check
// Run: flock /tmp/tokenophobia-gpu.lock ./m5_extension_check
#include "motor/decision/decision_probe.hpp"
#include "cortex/mtp/mtp_head.hpp"
#include "motor/burst/proposal_source.hpp"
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
        decision_test(stream); mtp_test(stream);
        cu(cudaStreamSynchronize(stream));
        std::cout<<"ALL M5 EXTENSION CHECKS PASS.\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<"\n"; return 1; }
}
