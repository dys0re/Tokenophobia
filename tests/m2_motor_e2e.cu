#include "motor/codec/action_codec.hpp"
#include "motor/readout/readout_head.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>

namespace {
using namespace tp;
using namespace tp::motor;
const char* model="/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4";
constexpr std::size_t full_bytes=std::size_t(248320)*4096*2;
void require(bool v,const std::string& msg) { if(!v) throw std::runtime_error(msg); }
void check(host::Status s) { require(s.ok(),s.message()); }
void cuda_check(cudaError_t e) { check(host::Status::cuda(e,"E2E CUDA")); }
std::string read(const std::string& path) {
    std::ifstream f(path,std::ios::binary); require(bool(f),"cannot open "+path);
    return {std::istreambuf_iterator<char>(f),{}};
}
struct FileCleanup {
    std::string path;
    ~FileCleanup() { if(!path.empty()) std::remove(path.c_str()); }
};
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(std::size_t count) { cuda_check(cudaMalloc(&p,count*sizeof(T))); }
    ~Device() { if(p) cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Pinned {
    __nv_bfloat16* p=nullptr;
    Pinned() { cuda_check(cudaHostAlloc(&p,full_bytes,cudaHostAllocDefault)); }
    ~Pinned() { if(p) cudaFreeHost(p); }
};
void load_head(Pinned& weights) {
    const std::string dir=model;
    auto index=detail::Json::parse(read(dir+"/model.safetensors.index.json"));
    auto shard=index.at("weight_map").at("lm_head.weight").scalar;
    std::ifstream f(dir+"/"+shard,std::ios::binary); require(bool(f),"missing head shard");
    unsigned char raw[8]{}; f.read(reinterpret_cast<char*>(raw),8); std::uint64_t size=0;
    for(unsigned i=0;i<8;++i) size|=std::uint64_t(raw[i])<<(8*i);
    require(size>0 && size<128*1024*1024,"invalid safetensors header size");
    std::string header(size,'\0'); f.read(header.data(),static_cast<std::streamsize>(size)); require(bool(f),"truncated safetensors header");
    auto json=detail::Json::parse(header); const auto& record=json.at("lm_head.weight");
    require(record.at("dtype").scalar=="BF16","head must be BF16"); const auto& shape=record.at("shape").array;
    require(shape.size()==2 && shape[0].integer()==248320 && shape[1].integer()==4096,"head shape mismatch");
    const auto& offsets=record.at("data_offsets").array;
    require(offsets.size()==2 && offsets[1].integer()-offsets[0].integer()==full_bytes,"head length mismatch");
    f.seekg(static_cast<std::streamoff>(8+size+offsets[0].integer()));
    f.read(reinterpret_cast<char*>(weights.p),static_cast<std::streamsize>(full_bytes)); require(bool(f),"truncated lm_head");
    std::cout<<"Loaded real lm_head.weight: "<<shard<<", "<<full_bytes<<" BF16 bytes\n";
}
std::vector<abi::TokenId> wire_tokens(const std::string& wire,const MotorLexicon& lex) {
    std::vector<abi::TokenId> result; std::size_t p=0;
    const std::pair<const char*,unsigned> specials[]={{"<|action_start|>",248077},{"<|action_end|>",248078},{"<|action_sep|>",248079},{"<|thought_start|>",248080},{"<|thought_end|>",248081}};
    while(p<wire.size()) {
        bool found=false;
        for(auto [s,id]:specials) { std::string_view token(s); if(wire.compare(p,token.size(),token)==0) { result.push_back(id); p+=token.size(); found=true; break; } }
        if(found) continue;
        auto end=wire.find("<|",p); if(end==std::string::npos) end=wire.size(); require(end>p,"unknown wire special token");
        check(tokenize_motor_text(std::string_view(wire).substr(p,end-p),lex,result)); p=end;
    }
    return result;
}
std::array<unsigned,16> mask_of(const MotorGrammar& grammar) { std::array<unsigned,16> mask{}; grammar.legal_mask(mask.data()); return mask; }
void verify_mask(const MotorGrammar& grammar,const MotorLexicon& lex) {
    auto mask=mask_of(grammar);
    for(unsigned i=0;i<512;++i) require(bool((mask[i/32]>>(i%32))&1)==grammar.is_legal(lex.local_to_global[i]),"mask/is_legal mismatch");
}
void accept(const std::vector<abi::TokenId>& tokens,const MotorLexicon& lex) {
    MotorGrammar grammar(lex);
    for(auto t:tokens) {
        verify_mask(grammar,lex); auto mask=mask_of(grammar); int i=lex.local_id(t);
        require(i>=0 && ((mask[unsigned(i)/32]>>(unsigned(i)%32))&1),"valid token missing from mask"); check(grammar.advance(t));
    }
    require(grammar.is_complete() || grammar.is_thought_escape(),"packet did not terminate"); verify_mask(grammar,lex);
    auto mask=mask_of(grammar); require(std::all_of(mask.begin(),mask.end(),[](auto v){return v==0;}),"terminal mask nonempty");
}
std::vector<std::array<unsigned,16>> host_tests(const MotorLexicon& lex,const Pinned& weights,const std::string& path) {
    for(unsigned i=0;i<512;++i) require(std::memcmp(lex.weights.data()+std::size_t(i)*4096,weights.p+std::size_t(lex.local_to_global[i])*4096,8192)==0,"lexicon row bit mismatch");
    auto image=read(path); image.back()^=1; FileCleanup corrupt{"/tmp/m2_motor_corrupt_"+std::to_string(static_cast<unsigned long long>(std::random_device{}()))+".tplexicon"};
    { std::ofstream f(corrupt.path,std::ios::binary); f.write(image.data(),static_cast<std::streamsize>(image.size())); }
    MotorLexicon bad; require(!bad.load(corrupt.path),"corrupt CRC accepted");
    // Re-sign malformed metadata so these checks exercise structural validation,
    // rather than succeeding merely because the CRC changed.
    const auto original=read(path);
    for(std::size_t offset:{std::size_t(8),std::size_t(16),std::size_t(40),std::size_t(64),std::size_t(80),std::size_t(112),std::size_t(128),std::size_t(2304)}) {
        image=original; image[offset]^=1;
        std::uint32_t crc=0xffffffffu;
        for(std::size_t i=0;i<image.size();++i) {
            crc^=(i>=20 && i<24)?0:static_cast<unsigned char>(image[i]);
            for(int bit=0;bit<8;++bit) crc=(crc>>1)^(0xedb88320u & (0u-(crc&1)));
        }
        crc^=0xffffffffu;
        for(unsigned i=0;i<4;++i) image[20+i]=char((crc>>(8*i))&255);
        { std::ofstream f(corrupt.path,std::ios::binary); f.write(image.data(),static_cast<std::streamsize>(image.size())); }
        require(!bad.load(corrupt.path),"CRC-valid malformed lexicon accepted");
    }
    require(lex.text(248077)=="<|action_start|>","added token decoded incorrectly");
    bool space=false,newline=false;
    for(const auto& s:lex.token_strings) { space|=s==" "; newline|=s=="\n"; }
    require(space && newline,"byte-level space/newline decoding failed");
    std::cout<<"PASS Test 1: real lexicon CRC32, corruption rejection, 512/512 BF16 rows, byte-level tokenizer\n";
    const std::string start="<|action_start|>", sep="<|action_sep|>", end="<|action_end|>";
    std::vector<std::string> packets={start+"-120 45 -3"+sep+"LB"+sep+"LB"+sep+sep+"Ctrl A"+sep+"Enter"+sep+end,
        start+"0 0 0"+sep+" LB"+sep+" Ctrl A"+sep+sep+" Enter"+sep+sep+" RB"+end,
        start+"0 0 0"+sep+sep+sep+sep+sep+sep+end,
        start+"+10000 -10000 +120"+sep+"RB MB"+sep+"F1 F12"+sep+"RAlt RCtrl RShift"+sep+"Zero Nine"+sep+"; = , - . / ` [ \\ ] '"+sep+"Caps Escape Space"+end};
    std::string all;
    for(const auto& [key,canon]:motor_key_lookup()) { (void)canon; if(!all.empty()) all+=' '; all+=key; }
    packets.push_back(start+"0 0 -120"+sep+all+sep+sep+sep+sep+sep+end);
    for(const auto& wire:packets) accept(wire_tokens(wire,lex),lex);
    accept({248080},lex);
    MotorGrammar initial(lex); auto first=mask_of(initial); unsigned bits=0; for(auto v:first) bits+=std::popcount(v); require(bits==2,"start mask is not dual-mode");
    std::vector<std::string> invalid={start+"10001 0 0"+sep+sep+sep+sep+sep+sep+end,
        start+"0 -10001 0"+sep+sep+sep+sep+sep+sep+end,
        start+"0 0 121"+sep+sep+sep+sep+sep+sep+end,
        start+"0 0 -121"+sep+sep+sep+sep+sep+sep+end,
        start+"0  0 0"+sep+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+sep+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+"NotAKey"+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+"Ctrl "+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+" "+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+"  LB"+sep+sep+sep+sep+sep+end,
        start+"0 0 0"+sep+"F13"+sep+sep+sep+sep+sep+end,
        end,"0",start+"+"+sep, start+"0 0 0"+sep+"C"+sep};
    for(const auto& wire:invalid) {
        auto tokens=wire_tokens(wire,lex); MotorGrammar grammar(lex); bool rejected=false;
        for(auto t:tokens) if(!grammar.advance(t)) { rejected=true; require(grammar.is_error(),"grammar failed without error state"); break; }
        require(rejected || !grammar.is_complete(),"invalid grammar accepted"); DecodedAction decoded; require(!decode(tokens,lex,decoded),"invalid decode accepted");
    }
    require(!initial.advance(248078) && initial.is_error(),"illegal start did not poison grammar"); initial.reset(); require(!initial.is_error(),"reset failed");
    std::cout<<"PASS Test 2: DFA masks, signed bounds, six slices, every protocol key/alias, thought escape, invalid packets\n";
    for(const auto& wire:packets) {
        auto tokens=wire_tokens(wire,lex); DecodedAction a,b;
        check(decode(tokens,lex,a,17,29,31)); require(a.packet.transaction_id==17 && a.packet.receipt_id==29 && a.packet.token_begin==31 && a.packet.token_count==tokens.size(),"packet provenance mismatch");
        std::vector<abi::TokenId> encoded; check(encode(a,lex,encoded)); accept(encoded,lex);
        check(decode(encoded,lex,b,17,29,31)); require(a.packet.dx==b.packet.dx && a.packet.dy==b.packet.dy && a.packet.wheel==b.packet.wheel && a.slices==b.slices && a.is_thought_escape==b.is_thought_escape && a.packet.motor_class==b.packet.motor_class && a.packet.flags==b.packet.flags,"codec semantic roundtrip failed");
        std::vector<abi::TokenId> again; check(encode(b,lex,again)); require(encoded==again,"canonical encoding not stable");
    }
    DecodedAction thought; check(decode(std::array<abi::TokenId,1>{248080},lex,thought)); require(thought.is_thought_escape,"thought codec");
    std::vector<abi::TokenId> thought_tokens; check(encode(thought,lex,thought_tokens)); require(thought_tokens==std::vector<abi::TokenId>{248080},"thought roundtrip");
    std::cout<<"PASS Test 3: ActionPacket provenance, canonical key sets, codec roundtrips and DFA acceptance\n";
    std::vector<std::array<unsigned,16>> masks;
    for(const auto& prefix:std::vector<std::string>{"",start,start+"-120 ",start+"-120 45 -3"+sep,start+"0 0 0"+sep+"C",start+"0 0 0"+sep+"Ctrl ",start+"0 0 0"+sep+sep+sep+sep+sep+sep}) {
        MotorGrammar grammar(lex); for(auto t:wire_tokens(prefix,lex)) check(grammar.advance(t)); masks.push_back(mask_of(grammar));
    }
    masks.push_back({}); // no legal tokens: exact invalid sentinel in all heads
    return masks;
}
struct Snapshot { int m; int mask; std::vector<HeadResult> results; std::vector<float> logits; };
std::vector<HeadResult> results(Device<HeadResult>& out,int m,cudaStream_t stream) {
    std::vector<HeadResult> r(m); cuda_check(cudaMemcpyAsync(r.data(),out.p,std::size_t(m)*sizeof(HeadResult),cudaMemcpyDeviceToHost,stream)); cuda_check(cudaStreamSynchronize(stream)); return r;
}
void compare_results(const std::vector<HeadResult>& a,const std::vector<HeadResult>& b,bool exact) {
    require(a.size()==b.size(),"result size mismatch");
    for(std::size_t i=0;i<a.size();++i) {
        require(a[i].token_id==b[i].token_id && a[i].best_compact_idx==b[i].best_compact_idx,"Top-1/index mismatch");
        if(exact) require(std::bit_cast<unsigned>(a[i].best_logit)==std::bit_cast<unsigned>(b[i].best_logit),"argmax logit not bit-exact");
        else require(a[i].best_logit==b[i].best_logit || std::abs(a[i].best_logit-b[i].best_logit)<=0.002f*(1+std::abs(a[i].best_logit)),"compact/full logit numerical mismatch");
    }
}
void gpu_tests(const MotorLexicon& lex,const Pinned& weights,const std::vector<std::array<unsigned,16>>& masks) {
    Device<__nv_bfloat16> x(4*4096); Device<unsigned> mask(16); Device<HeadResult> out(4), compact_out(4);
    Device<float> logits(4*248320), compact_logits(4*512);
    std::vector<__nv_bfloat16> hidden(4*4096); std::mt19937 rng(20261224); std::normal_distribution<float> normal;
    for(auto& h:hidden) h=__float2bfloat16(normal(rng));
    cuda_check(cudaMemcpy(x.p,hidden.data(),hidden.size()*2,cudaMemcpyHostToDevice));
    struct Stream { cudaStream_t s=nullptr; Stream(){cuda_check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));} ~Stream(){if(s) cudaStreamDestroy(s);} } stream;
    CompactLexiconReadout compact; check(compact.initialize(lex,4));
    require(compact.descriptor().kind==abi::ReadoutKind::CompactLexicon && compact.descriptor().output_dim==512,"compact descriptor");
    std::vector<Snapshot> snapshots;
    {
        FullVocabularyReadout resident; check(resident.initialize(lex,weights.p,abi::ResidencyPolicy::FullLmHeadResident,4,true));
        require(resident.descriptor().weights && resident.descriptor().output_dim==248320,"resident descriptor");
        IReadoutHead& head=resident;
        for(int m:{1,4}) for(int state=-1;state<int(masks.size());++state) {
            resident.set_compact_restricted(state>=0);
            if(state>=0) cuda_check(cudaMemcpyAsync(mask.p,masks[state].data(),64,cudaMemcpyHostToDevice,stream.s));
            check(head.execute(x.p,m,state>=0?mask.p:nullptr,out.p,logits.p,stream.s));
            Snapshot snapshot{m,state,results(out,m,stream.s),std::vector<float>(std::size_t(m)*248320)};
            cuda_check(cudaMemcpy(snapshot.logits.data(),logits.p,snapshot.logits.size()*4,cudaMemcpyDeviceToHost));
            // Independent FP64 reference at sampled real rows, not another head.
            if(state<0) for(int row=0;row<m;++row) for(unsigned token:{0u,19u,248077u,248319u}) {
                double sum=0; for(unsigned k=0;k<4096;++k) sum+=double(__bfloat162float(hidden[std::size_t(row)*4096+k]))*__bfloat162float(weights.p[std::size_t(token)*4096+k]);
                require(std::abs(snapshot.logits[std::size_t(row)*248320+token]-sum)<0.002*(1+std::abs(sum)),"GEMM/CPU reference mismatch");
            }
            if(state>=0) {
                check(compact.execute(x.p,m,mask.p,compact_out.p,compact_logits.p,stream.s)); compare_results(snapshot.results,results(compact_out,m,stream.s),false);
                std::vector<float> cl(std::size_t(m)*512); cuda_check(cudaMemcpy(cl.data(),compact_logits.p,cl.size()*4,cudaMemcpyDeviceToHost));
                for(int row=0;row<m;++row) for(unsigned i=0;i<512;++i) {
                    float a=cl[std::size_t(row)*512+i];
                    bool legal=(masks[state][i/32]>>(i%32))&1;
                    if(!legal) require(a==-INFINITY,"masked compact logit not -inf");
                    else { float b=snapshot.logits[std::size_t(row)*248320+lex.local_to_global[i]]; require(std::abs(a-b)<=0.002f*(1+std::abs(b)),"legal compact logit mismatch"); }
                }
            }
            snapshots.push_back(std::move(snapshot));
        }
        cuda_check(cudaStreamSynchronize(stream.s));
    } // Resident weights freed before measuring fallback delta.
    cuda_check(cudaDeviceSynchronize()); std::size_t before=0,total=0; cuda_check(cudaMemGetInfo(&before,&total));
    std::size_t reported=0,peak_delta=0;
    {
        FullVocabularyReadout fallback; check(fallback.initialize(lex,weights.p,abi::ResidencyPolicy::CompactOnly,4,true));
        reported=fallback.gpu_scratch_bytes(); require(reported<128*1024*1024,"fallback reports excessive scratch");
        std::size_t after_init=0; cuda_check(cudaMemGetInfo(&after_init,&total));
        peak_delta=before>after_init?before-after_init:0;
        require(peak_delta<128*1024*1024,"fallback initialization GPU allocation >=128 MiB");
        require(!fallback.descriptor().weights,"fallback incorrectly advertises GPU-resident full weights");
        for(const auto& snapshot:snapshots) {
            fallback.set_compact_restricted(snapshot.mask>=0);
            if(snapshot.mask>=0) cuda_check(cudaMemcpyAsync(mask.p,masks[snapshot.mask].data(),64,cudaMemcpyHostToDevice,stream.s));
            check(fallback.execute(x.p,snapshot.m,snapshot.mask>=0?mask.p:nullptr,out.p,logits.p,stream.s));
            auto actual=results(out,snapshot.m,stream.s); compare_results(snapshot.results,actual,true);
            std::vector<float> actual_logits(snapshot.logits.size()); cuda_check(cudaMemcpy(actual_logits.data(),logits.p,actual_logits.size()*4,cudaMemcpyDeviceToHost));
            if(std::memcmp(actual_logits.data(),snapshot.logits.data(),actual_logits.size()*4)!=0) {
                std::size_t differences=0; float max_diff=0;
                for(std::size_t i=0;i<actual_logits.size();++i) if(std::bit_cast<unsigned>(actual_logits[i])!=std::bit_cast<unsigned>(snapshot.logits[i])) { ++differences; max_diff=std::max(max_diff,std::abs(actual_logits[i]-snapshot.logits[i])); }
                throw std::runtime_error("resident/fallback logits not bit-exact: "+std::to_string(differences)+" differences; max="+std::to_string(max_diff));
            }
            if(snapshot.mask>=0) {
                check(compact.execute(x.p,snapshot.m,mask.p,compact_out.p,nullptr,stream.s)); compare_results(actual,results(compact_out,snapshot.m,stream.s),false);
            }
            std::size_t free=0; cuda_check(cudaMemGetInfo(&free,&total)); peak_delta=std::max(peak_delta,before>free?before-free:0); require(peak_delta<128*1024*1024,"fallback measured GPU allocation >=128 MiB");
        }
        // Repeated submissions use a non-default caller stream; zero hidden
        // produces ties everywhere and must prefer the lowest selected index.
        cuda_check(cudaMemsetAsync(x.p,0,4*4096*2,stream.s)); fallback.set_compact_restricted(false);
        check(fallback.execute(x.p,4,nullptr,out.p,nullptr,stream.s));
        auto tied=results(out,4,stream.s); for(const auto& r:tied) require(r.token_id==0 && r.best_compact_idx==0 && r.best_logit==0,"global tie-breaking failed");
        fallback.set_compact_restricted(true); cuda_check(cudaMemcpyAsync(mask.p,masks.front().data(),64,cudaMemcpyHostToDevice,stream.s));
        check(fallback.execute(x.p,4,mask.p,out.p,nullptr,stream.s)); auto restricted=results(out,4,stream.s);
        check(compact.execute(x.p,4,mask.p,compact_out.p,nullptr,stream.s)); compare_results(restricted,results(compact_out,4,stream.s),true);
    }
    std::cout<<"PASS Test 4: M=1,4; resident/fallback unrestricted + "<<masks.size()<<" DFA masks; 100% bit-exact full logits and Top-1\n";
    std::cout<<"PASS Test 4: compact/resident/fallback 100% legal-vocab Top-1; all legal compact logits within FP32 reduction tolerance\n";
    std::cout<<"PASS Test 4: fallback scratch="<<reported<<" bytes; measured peak VRAM delta="<<peak_delta<<" bytes (<134217728); zero/tie and empty-mask cases\n";
}
}
int main(int argc,char** argv) {
    try {
        require(argc<=3,"usage: m2_motor_e2e [existing.tplexicon [MODEL_DIRECTORY]]");
        if(argc==3) model=argv[2];
        FileCleanup generated; std::string path;
        if(argc>=2) path=argv[1];
        else {
            path="/tmp/m2_motor_test.tplexicon"; require(!std::filesystem::exists(path),"temporary lexicon already exists; pass it explicitly or remove it"); generated.path=path;
            std::string command=std::string("python3 -m forge pack-lexicon --model ")+model+" --output "+path;
            require(std::system(command.c_str())==0,"forge pack-lexicon failed");
        }
        MotorLexicon lex; check(lex.load(path)); check(lex.load_tokenizer(std::string(model)+"/tokenizer.json"));
        Pinned weights; load_head(weights);
        auto masks=host_tests(lex,weights,path); gpu_tests(lex,weights,masks);
        std::cout<<"M2-B E2E: 100% PASS\n"; return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
