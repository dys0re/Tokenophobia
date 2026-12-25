// Standalone composition test: link runtime libraries plus --wrap=cudaMalloc/free.
#include "motor/burst/suffix_burst.hpp"
#include "motor/codec/action_codec.hpp"
#include "cortex/trunk/cortex_trunk.hpp"
#include "clock/transaction/shadow_tx.hpp"
#include "tests/m1_test_utils.hpp"
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <dlfcn.h>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {
using AuditBegin = void (*)();
using AuditEnd = std::uint64_t (*)();
AuditBegin tp_m1_audit_begin=nullptr;
AuditEnd tp_m1_audit_end=nullptr;
bool guarded=false;
std::uint64_t allocations=0;
using namespace tp;
using B=__nv_bfloat16;
using m1::check;
using m1::require;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if(guarded) ++allocations;
    return __real_cudaMalloc(p,n);
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if(guarded) ++allocations;
    return __real_cudaFree(p);
}
namespace {
void synthetic() {
    motor::MotorLexicon lex;
    lex.weights.resize(512ull*4096,0);
    for(unsigned j=0;j<512;++j) {
        lex.local_to_global[j]=1000+j;
        // Identical pairs make lowest-compact-index tie breaking observable.
        lex.weights[j*4096+j/2]=__bfloat16_as_ushort(__float2bfloat16(1));
    }
    motor::CompactLexiconReadout head; check(head.initialize(lex,8));
    motor::BurstVerifier verifier; check(verifier.initialize(lex));
    m1::Buffer<B> h0(4096),draft(8*4096);
    m1::Buffer<unsigned> candidate_dev(8),mask_dev(8*16);
    cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    unsigned cases=0, calls=0;
    for(unsigned bucket:{2u,4u,8u}) for(unsigned length=1;length<=bucket;++length)
    for(unsigned accepted=0;accepted<=length;++accepted) {
        std::vector<B> first(4096,__float2bfloat16(0)); first[0]=__float2bfloat16(1);
        std::vector<B> hidden(8*4096,__float2bfloat16(0));
        for(unsigned i=0;i<length;++i) hidden[i*4096+i+1]=__float2bfloat16(1);
        std::vector<unsigned> candidates(8,1000), masks(8*16,~0u);
        // Position i predicts 1000+2*i; at the first rejection use the tied
        // higher compact index. Subsequent matches must not extend the prefix.
        for(unsigned i=0;i<length;++i) candidates[i]=1000+2*i+(i==accepted?1:0);
        // Different masks at every row: exclude both winners in alternate rows.
        for(unsigned i=1;i<length;i+=2) {
            masks[i*16+(2*i)/32]&=~(3u<<((2*i)%32));
            candidates[i]=1000+(i==accepted?3:0);
        }
        const unsigned expected=accepted==length?abi::kInvalidToken:
            (accepted%2?1000:1000+2*accepted);
        for(unsigned poison=0;poison<2;++poison) {
            if(poison) {
                // h_L and all later rows are outside the verifier's input span.
                for(unsigned i=length-1;i<8;++i)
                    std::fill(hidden.begin()+i*4096,hidden.begin()+(i+1)*4096,
                              __float2bfloat16(std::numeric_limits<float>::quiet_NaN()));
                for(unsigned i=length;i<8;++i) {
                    candidates[i]=abi::kInvalidToken;
                    for(unsigned j=0;j<16;++j) masks[i*16+j]=(j&1)?0:0xdeadbeefu;
                }
            }
            h0.upload(first); draft.upload(hidden); candidate_dev.upload(candidates); mask_dev.upload(masks);
            // Establish upload completion before using the nonblocking stream.
            check(cudaStreamSynchronize(nullptr));
            for(unsigned device=0;device<2;++device) {
                motor::BurstVerifyResult r{};
                allocations=0; guarded=true;
                auto status=verifier.verify(head,h0.p,length==1?nullptr:draft.p,
                    device?candidate_dev.p:candidates.data(),device?mask_dev.p:masks.data(),length,bucket,r,
                    device?stream:nullptr);
                guarded=false; check(status);
                require(allocations==0,"verify allocated/freed GPU memory");
                require(r.accepted_len==accepted && r.next_token==expected &&
                    r.valid_len==length && r.bucket_capacity==bucket,"O5 prefix/padding/h0 alignment failure");
                require(accepted==length?std::isinf(r.next_logit):r.next_logit==(accepted%2?0.0f:1.0f),
                        "O5 correction logit failure");
                if (length>=2 && accepted>=1) {
                    motor::BurstVerifyResult known{};
                    allocations=0; guarded=true;
                    status=verifier.verify_known_first(head,draft.p,device?candidate_dev.p:candidates.data(),
                        device?mask_dev.p:masks.data(),length,known,device?stream:nullptr);
                    guarded=false; check(status);
                    const auto tail=length-1;
                    const auto tail_bucket=tail<=1?1u:tail<=2?2u:tail<=4?4u:8u;
                    require(!allocations && known.accepted_len==r.accepted_len && known.next_token==r.next_token &&
                        !std::memcmp(&known.next_logit,&r.next_logit,sizeof(float)) &&
                        known.valid_len==length && known.bucket_capacity==tail_bucket,"known-first equivalence failure");
                }
                ++calls;
            }
        }
        ++cases;
    }
    require(cases==63 && calls==252,"incomplete O5 coverage");
    motor::BurstVerifyResult r{};
    unsigned candidate=1000, mask[16]{}; mask[0]=1;
    check(verifier.verify(head,h0.p,nullptr,&candidate,mask,1,1,r));
    require(r.accepted_len==1 && r.next_token==abi::kInvalidToken,"bucket one failure");
    std::fill(mask,mask+16,0u);
    check(verifier.verify(head,h0.p,nullptr,&candidate,mask,1,1,r));
    require(r.accepted_len==0 && r.next_token==abi::kInvalidToken && r.next_logit<0 &&
            std::isinf(r.next_logit),"empty legal set failure");
    require(!verifier.verify(head,h0.p,nullptr,&candidate,mask,0,2,r),"zero length accepted");
    require(!verifier.verify(head,h0.p,nullptr,&candidate,mask,1,3,r),"invalid bucket accepted");
    for (bool nan_row:{false,true}) {
        std::vector<B> first(4096,__float2bfloat16(0));
        std::vector<B> hidden(8*4096,__float2bfloat16(nan_row?std::numeric_limits<float>::quiet_NaN():0.0f));
        h0.upload(first); draft.upload(hidden);
        const unsigned candidates[]={1000,abi::kInvalidToken};
        unsigned masks[2*16]{};
        masks[0]=1;
        if (nan_row) masks[16]=1;
        motor::BurstVerifyResult known{};
        check(verifier.verify(head,h0.p,draft.p,candidates,masks,2,2,r));
        check(verifier.verify_known_first(head,draft.p,candidates,masks,2,known));
        require(r.accepted_len==1 && known.accepted_len==r.accepted_len && r.next_token==abi::kInvalidToken &&
            known.next_token==r.next_token && r.next_logit==-std::numeric_limits<float>::infinity() &&
            known.next_logit==r.next_logit,"known-first empty-mask or NaN row handling");
    }
    check(cudaStreamDestroy(stream));
    std::cout<<"O5 PASS: 44 unique (L,a); "<<cases<<" bucket cases; "<<calls
             <<" host/device clean/poison checks; Trap#9, per-position masks, ties; verify allocations=0\n";
}
void proposals(const motor::MotorLexicon& lex) {
    for(bool held:{false,true}) {
        motor::SuffixProposalSource::SliceTemplate slices;
        if(held) for(auto& slice:slices) check(motor::tokenize_motor_text("w",lex,slice));
        motor::SuffixProposalSource source(lex,slices);
        for(const char* numeric:{"10 0","10 0 ","10 0 0"}) {
            motor::MotorGrammar grammar(lex);
            std::vector<unsigned> committed{248077};
            check(motor::tokenize_motor_text(numeric,lex,committed));
            for(auto token:committed) check(grammar.advance(token));
            unsigned out[9]; std::fill(out,out+9,abi::kInvalidToken);
            require(source.propose(committed,grammar,0,out)==0 &&
                    source.propose(committed,grammar,8,nullptr)==0,"proposal bounds failure");
            unsigned rounds=0;
            while(!grammar.is_complete()) {
                const auto n=source.propose(committed,grammar,rounds%2?1:100,out);
                require(n>0 && n<=8 && out[8]==abi::kInvalidToken,"proposal cap/progress failure");
                for(unsigned i=0;i<n;++i) { require(grammar.is_legal(out[i]),"illegal suffix candidate"); check(grammar.advance(out[i])); committed.push_back(out[i]); }
                require(++rounds<=32,"suffix failed to terminate");
            }
            require(source.propose(committed,grammar,8,out)==0,"proposal after completion");
            motor::DecodedAction action; check(motor::decode(committed,lex,action));
            require(action.packet.dx==10 && action.packet.dy==0 && action.packet.wheel==0,"suffix changed numbers");
            for(const auto& slice:action.slices) require(held?slice==std::vector<std::string>{"w"}:slice.empty(),"held slice mismatch");
        }
    }
    motor::SuffixProposalSource source(lex);
    for(const char* incomplete:{"10","10 ","10 -"}) {
        motor::MotorGrammar grammar(lex); std::vector<unsigned> tokens{248077};
        check(motor::tokenize_motor_text(incomplete,lex,tokens));
        for(auto token:tokens) check(grammar.advance(token));
        unsigned out[8]; require(source.propose(tokens,grammar,8,out)==0,"proposal before dy complete");
    }
    std::cout<<"PASS: suffix DFA legality, wheel present/absent, S0..S5 held/empty, cap and completion\n";
}
void action_proposals(const motor::MotorLexicon& lex) {
    using motor::DraftFamily;
    constexpr unsigned start=248077, end=248078, sep=248079, zero=15, space=220;
    unsigned candidates[8]{};
    auto propose=[&](std::span<const unsigned> committed,unsigned known,std::span<const unsigned> previous={},
                     unsigned cap=8) {
        motor::MotorGrammar grammar(lex);
        for (auto token:committed) check(grammar.advance(token));
        check(grammar.advance(known));
        const auto draft=motor::propose_after_known_first(lex,committed,previous,known,grammar,cap,candidates);
        if (draft.length) {
            require(candidates[0]==known && draft.length<=cap && draft.length<=8,"invalid action draft bounds");
            for (unsigned i=1;i<draft.length;++i) check(grammar.advance(candidates[i]));
        }
        return draft;
    };
    const unsigned zero_prefix[]={zero,space,zero,space,zero,sep};
    auto draft=propose(std::span(&start,1),zero);
    require(draft.family==DraftFamily::ZeroPrefix && draft.length==6 &&
        std::equal(std::begin(zero_prefix),std::end(zero_prefix),candidates),"six-token zero prefix");
    const unsigned previous[]={start,zero,space,zero,space,zero,sep,sep,sep,sep,sep,sep,end};
    draft=propose(std::span(&start,1),zero,previous);
    require(draft.family==DraftFamily::PreviousAction && draft.length==8 &&
        std::equal(previous+1,previous+9,candidates),"matching previous zero action");
    draft=propose(std::span(&start,1),zero,std::span(previous).first(7));
    require(draft.family==DraftFamily::ZeroPrefix && draft.length==6,"previous action without a continuation");
    draft=propose(std::span(&start,1),zero,{},2);
    require(draft.length==2 && !motor::is_burst_profitable(draft.family,draft.length,false,false),
        "two-token draft should skip the speculative sweep");
    require(!motor::is_burst_profitable(DraftFamily::ClickTail,3,true,true) &&
        motor::is_burst_profitable(DraftFamily::ClickTail,3,true,false),"async final-token cost");
    draft=propose(std::span(previous).first(9),sep);
    require(draft.family==DraftFamily::EmptyTail && draft.length==4 && candidates[3]==end &&
        !motor::is_burst_profitable(draft.family,draft.length,true,false),"four-token empty-tail replay cost");
    draft=propose(std::span(previous).first(9),sep,previous);
    require(draft.family==DraftFamily::PreviousAction && draft.length==4 &&
        motor::is_burst_profitable(draft.family,draft.length,true,true),"history-backed short tail");
    require(!motor::is_burst_profitable(DraftFamily::EmptyTail,3,true,false) &&
        motor::is_burst_profitable(DraftFamily::EmptyTail,5,true,true) &&
        motor::is_burst_profitable(DraftFamily::ClickTail,4,true,true),"family-specific tail costs");
    const unsigned before_dy[]={start,16,zero,space};
    require(propose(before_dy,16).length==0 && propose(before_dy,zero).length==0,
        "numeric draft inside dy");
    const unsigned after_dy[]={start,16,zero,space,16};
    draft=propose(after_dy,space);
    require(draft.family==DraftFamily::NumericTail && candidates[1]==zero && candidates[2]==sep,
        "numeric draft after dy");
    std::vector<unsigned> repeat(previous,previous+8);
    std::vector<unsigned> keys;
    check(motor::tokenize_motor_text(" Ctrl Home",lex,keys));
    repeat.insert(repeat.end(),keys.begin(),keys.end());
    draft=propose(repeat,sep);
    require(draft.family==DraftFamily::RepeatSlice && draft.length>keys.size() &&
        std::equal(keys.begin(),keys.end(),candidates+1),"symmetric keyup at slice boundary");
    repeat.push_back(sep);
    draft=propose(repeat,keys.front());
    require(draft.family==DraftFamily::RepeatSlice && draft.length>=keys.size() &&
        std::equal(keys.begin(),keys.end(),candidates),"symmetric keyup from matching slice prefix");
    std::vector<unsigned> click(previous,previous+12);
    check(motor::tokenize_motor_text(" LB",lex,click));
    click.push_back(end);
    draft=propose(std::span(click).first(9),click[9],click);
    require(draft.family==DraftFamily::ClickTail && candidates[draft.length-1]==end,"matching prior click tail");
    std::cout<<"M14 action drafting families and profitability PASS\n";
}
struct Snapshot {
    std::vector<float> recurrent;
    std::vector<B> conv,last;
    unsigned tape_pos{};
};
Snapshot snapshot(const abi::FrontierView& f) {
    Snapshot s;
    s.recurrent.resize(24ull*32*128*128); s.conv.resize(24ull*3*8192); s.last.resize(4096);
    check(cudaMemcpy(s.recurrent.data(),reinterpret_cast<void*>(f.recurrent),s.recurrent.size()*4,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(s.conv.data(),reinterpret_cast<void*>(f.convolution),s.conv.size()*2,cudaMemcpyDeviceToHost));
    check(cudaMemcpy(s.last.data(),reinterpret_cast<void*>(f.last_hidden),s.last.size()*2,cudaMemcpyDeviceToHost));
    s.tape_pos=f.tape_pos; return s;
}
template<class T> void compare(const char* name,const std::vector<T>& a,const std::vector<T>& b) {
    require(a.size()==b.size(),"frontier size mismatch");
    double max_abs=0,scale=0; std::size_t different=0;
    for(std::size_t i=0;i<a.size();++i) {
        const float x=float(a[i]),y=float(b[i]);
        require(std::isfinite(x) && std::isfinite(y),"nonfinite frontier");
        max_abs=std::max(max_abs,double(std::abs(x-y))); scale=std::max(scale,double(std::abs(x)));
        if(std::memcmp(&a[i],&b[i],sizeof(T))) ++different;
    }
    std::cout<<"frontier "<<name<<" bit_exact="<<(different==0)<<" differing="<<different
             <<" max_abs="<<max_abs<<" reference_max_abs="<<scale<<'\n';
    // M>1 uses chunkwise GDN and different GEMMs. Exactness is measured rather
    // than assumed; require bounded numerical agreement as well as exact tokens.
    require(max_abs<=0.05*std::max(1.0,scale),"frontier numerical discrepancy exceeds 5% of reference max");
}
void real(const std::filesystem::path& model,const std::filesystem::path& fixture) {
    auto prompt=m1::read<unsigned>(fixture/"action_prompt.u32");
    require(!prompt.empty() && prompt.size()<=256,"invalid prompt");
    cortex::trunk::CheckpointLoader checkpoint; checkpoint.load(model,abi::ResidencyPolicy::CompactOnly);
    motor::MotorLexicon lex; check(lex.load((fixture/"motor.tplexicon").string()));
    check(lex.load_tokenizer((model/"tokenizer.json").string()));
    proposals(lex); action_proposals(lex);
    motor::CompactLexiconReadout head; check(head.initialize(lex,8));
    motor::BurstVerifier verifier; check(verifier.initialize(lex));
    motor::SuffixProposalSource proposer(lex);
    constexpr unsigned cap=262144;
    m1::Buffer<unsigned char> keys(8ull*4*cap*256),values(keys.count);
    m1::Buffer<__half> ks(8ull*4*cap),vs(ks.count);
    auto tape=cortex::tape::make_tape_view(keys.p,values.p,ks.p,vs.p,cap);
    check(cortex::tape::validate_tape_view(tape));
    const auto max_m=std::max<std::size_t>(8,prompt.size());
    m1::Buffer<float> s0(24ull*32*128*128),s1(s0.count);
    m1::Buffer<B> c0(24ull*3*8192),c1(c0.count),h0(4096),h1(4096),output(max_m*4096);
    m1::Buffer<unsigned> ids(max_m),mask_dev(16);
    m1::Buffer<std::int32_t> positions(max_m);
    m1::Buffer<motor::HeadResult> result(1);
    auto addr=[](auto* p) { return reinterpret_cast<abi::DeviceAddr>(p); };
    clock::FrontierBankStorage bank0{addr(s0.p),addr(c0.p),addr(h0.p),0};
    clock::FrontierBankStorage bank1{addr(s1.p),addr(c1.p),addr(h1.p),0};
    clock::ShadowTransactionManager tx;
    cortex::trunk::CortexTrunk trunk;
    trunk.initialize(checkpoint.weights(),int(max_m),cortex::trunk::fp8_tape_attention);
    std::uint64_t sweeps=0;
    auto forward=[&](std::span<const unsigned> tokens,abi::FrontierView& f,cudaStream_t stream=nullptr) {
        check(cudaMemcpyAsync(ids.p,tokens.data(),tokens.size()*4,cudaMemcpyHostToDevice,stream));
        std::vector<std::int32_t> pos(tokens.size());
        for(unsigned i=0;i<tokens.size();++i) pos[i]=int(f.tape_pos+i);
        check(cudaMemcpyAsync(positions.p,pos.data(),pos.size()*4,cudaMemcpyHostToDevice,stream));
        const auto a=addr(positions.p); abi::PositionPlan p{a,a,a,unsigned(tokens.size()),0};
        auto status=trunk.forward(ids.p,nullptr,int(tokens.size()),p,tape,f,output.p,stream);
        ++sweeps;
        // Host staging vectors may die only after their copies have completed.
        check(cudaStreamSynchronize(stream)); return status;
    };
    auto reset=[&] {
        check(cudaMemset(s0.p,0,s0.count*4)); check(cudaMemset(c0.p,0,c0.count*2));
        check(cudaMemset(h0.p,0,8192));
        check(tx.initialize({},bank0,bank1,{}));
    };
    auto consume=[&](std::span<const unsigned> tokens) {
        check(tx.begin_transaction(nullptr)); check(tx.propose(unsigned(tokens.size())));
        check(forward(tokens,tx.shadow_frontier())); check(tx.verify(unsigned(tokens.size())));
        check(tx.commit_transaction(unsigned(tokens.size()),{},nullptr));
    };
    // Warm every shape before the allocation audit, including the real prefill.
    reset(); consume(prompt);
    for(unsigned n=1;n<=8;++n) { std::vector<unsigned> warm(n,248079); consume(warm); }
    check(head.execute(reinterpret_cast<const B*>(tx.canonical_frontier().last_hidden),1,nullptr,result.p,nullptr,nullptr));
    m1::sync();
    std::vector<unsigned> sequence[4]; motor::DecodedAction actions[4]; Snapshot final[4];
    std::uint64_t weight_sweeps[4]{}; double seconds[4]{};
    for(unsigned mode=0;mode<4;++mode) {
        std::size_t free_before{},free_after{},total{};
        check(cudaMemGetInfo(&free_before,&total));
        allocations=0; guarded=true;
        if(tp_m1_audit_begin) tp_m1_audit_begin();
        reset(); consume(prompt); sweeps=0;
        motor::MotorGrammar grammar(lex);
        bool injected=false;
        unsigned candidates[8]{},masks[8*16]{};
        auto begin=std::chrono::steady_clock::now();
        auto append=[&](unsigned token) { check(grammar.advance(token)); sequence[mode].push_back(token); };
        auto readout=[&](const unsigned* legal) {
            check(cudaMemcpy(mask_dev.p,legal,16*sizeof(*legal),cudaMemcpyHostToDevice));
            check(head.execute(reinterpret_cast<const B*>(tx.canonical_frontier().last_hidden),
                1,mask_dev.p,result.p,nullptr,nullptr));
            const auto prediction=result.download()[0];
            require(std::isfinite(prediction.best_logit),"invalid readout");
            return prediction.token_id;
        };
        for(unsigned step=0;step<128 && !grammar.is_complete();++step) {
            unsigned length=mode?proposer.propose(sequence[mode],grammar,8,candidates):0;
            if(length>=2) {
                // Additional real-trunk runs deliberately reject at positions
                // zero/one. They exercise rollback/replay without relying on
                // the model naturally disagreeing with the empty-slice suffix.
                const bool inject=mode>=2 && !injected;
                if(inject) length=2;
                auto copy=grammar;
                for(unsigned i=0;i<length;++i) {
                    copy.legal_mask(masks+i*16);
                    if(inject) {
                        const unsigned reject=mode-2;
                        if(i<reject) candidates[i]=sequence[0].at(sequence[mode].size()+i);
                        else {
                            candidates[i]=abi::kInvalidToken;
                            for(unsigned j=0;j<512;++j) {
                                const auto token=lex.local_to_global[j];
                                if(((masks[i*16+j/32]>>(j%32))&1) &&
                                   (i!=reject || token!=sequence[0].at(sequence[mode].size()+i))) {
                                    candidates[i]=token; break;
                                }
                            }
                            require(candidates[i]!=abi::kInvalidToken,"no legal rejection control");
                        }
                    }
                    check(copy.advance(candidates[i]));
                }
                unsigned bucket=length<=2?2:length<=4?4:8;
                check(tx.begin_transaction(nullptr)); check(tx.propose(length));
                check(forward(std::span(candidates,length),tx.shadow_frontier()));
                motor::BurstVerifyResult r{};
                check(verifier.verify(head,reinterpret_cast<const B*>(tx.canonical_frontier().last_hidden),
                    output.p,candidates,masks,length,bucket,r));
                if(inject) { require(r.accepted_len==mode-2,"real rejection control failed"); injected=true; }
                check(tx.verify(r.accepted_len));
                if(r.accepted_len) {
                    check(tx.commit_transaction(r.accepted_len,[&](unsigned n,abi::FrontierView& f,cudaStream_t stream) {
                        // Prefix replay uses M=1 so only accepted tokens are materialized.
                        for(unsigned i=0;i<n;++i) { auto s=forward(std::span(candidates+i,1),f,stream); if(!s) return s; }
                        return host::Status{};
                    },nullptr));
                    for(unsigned i=0;i<r.accepted_len;++i) append(candidates[i]);
                } else check(tx.abort_transaction());
                if(r.accepted_len<length) {
                    auto correction=r.next_token;
                    if(r.accepted_len) {
                        unsigned legal[16]{};
                        grammar.legal_mask(legal);
                        correction=readout(legal);
                    } else require(std::isfinite(r.next_logit),"invalid burst correction");
                    std::cout<<"burst L="<<length<<" accepted="<<r.accepted_len<<" correction="<<correction
                             <<" speculative_correction="<<r.next_token<<'\n';
                    require(grammar.is_legal(correction),"illegal correction");
                    append(correction); consume(std::span(&correction,1));
                } else std::cout<<"burst L="<<length<<" accepted="<<r.accepted_len<<'\n';
                continue;
            }
            unsigned legal[16]; grammar.legal_mask(legal);
            if(sequence[mode].empty()) { const auto thought=unsigned(lex.local_id(248080)); legal[thought/32]&=~(1u<<(thought%32)); }
            const auto token=readout(legal);
            append(token); consume(std::span(&token,1));
        }
        m1::sync(); seconds[mode]=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        const auto dynamic_allocations=tp_m1_audit_end?tp_m1_audit_end():0;
        guarded=false; require(allocations==0 && dynamic_allocations==0,"post-warmup GPU allocations");
        check(cudaMemGetInfo(&free_after,&total));
        require(free_before==free_after,"post-warmup VRAM drift");
        require(grammar.is_complete(),"incomplete action");
        check(motor::decode(sequence[mode],lex,actions[mode],1,1,unsigned(prompt.size())));
        std::cout<<"mode="<<mode<<" sequence=";
        for(auto token:sequence[mode]) std::cout<<token<<' ';
        const auto& packet=actions[mode].packet;
        std::cout<<" ActionPacket dx="<<packet.dx<<" dy="<<packet.dy<<" wheel="<<packet.wheel
                 <<" token_count="<<packet.token_count<<'\n';
        final[mode]=snapshot(tx.canonical_frontier()); weight_sweeps[mode]=sweeps;
        const auto& stats=tx.stats();
        if(mode>=2) require(injected && (mode==2?stats.aborts>0:stats.partial_replays>0),"missing real transaction branch");
        std::cout<<"mode="<<mode<<" tokens="<<sequence[mode].size()<<" weight_sweeps="<<sweeps
                 <<" fast="<<stats.fast_publishes<<" partial="<<stats.partial_replays<<" abort="<<stats.aborts
                 <<" allocations=0 VRAM_delta_bytes=0 dynamic_audit="<<(tp_m1_audit_begin?"active":"absent")<<" seconds="<<seconds[mode]<<'\n';
    }
    // Start inside the action so each prefix has a legal alternative at k.
    const auto& reference=sequence[0];
    require(reference.size()>=14,"action too short for partial replay fixture");
    constexpr unsigned offset=6;
    auto relative_l2=[](const auto& a,const auto& b) {
        double error=0, norm=0;
        for(std::size_t i=0;i<a.size();++i) {
            const double x=float(a[i]), d=x-float(b[i]);
            error+=d*d;
            norm+=x*x;
        }
        return std::sqrt(error/norm);
    };
    std::size_t free_before{},free_after{},total{};
    check(cudaMemGetInfo(&free_before,&total));
    allocations=0; guarded=true;
    if(tp_m1_audit_begin) tp_m1_audit_begin();
    for(unsigned k=2;k<=7;++k) {
        Snapshot sequential;
        for(bool batched:{false,true}) {
            reset(); consume(prompt);
            motor::MotorGrammar grammar(lex);
            std::vector<unsigned> tokens;
            auto append=[&](unsigned token) { check(grammar.advance(token)); tokens.push_back(token); };
            for(unsigned i=0;i<offset;++i) {
                append(reference[i]);
                consume(std::span(&reference[i],1));
            }
            unsigned candidates[8]{}, masks[8*16]{};
            auto draft_grammar=grammar;
            for(unsigned i=0;i<=k;++i) {
                auto* legal=masks+i*16;
                draft_grammar.legal_mask(legal);
                candidates[i]=reference[offset+i];
                if(i==k) {
                    candidates[i]=abi::kInvalidToken;
                    for(unsigned j=0;j<512;++j) {
                        const auto token=lex.local_to_global[j];
                        if((legal[j/32] & (1u<<(j%32))) && token!=reference[offset+k]) {
                            candidates[i]=token;
                            break;
                        }
                    }
                    require(candidates[i]!=abi::kInvalidToken,"missing legal rejection token");
                }
                check(draft_grammar.advance(candidates[i]));
            }
            const auto draft=std::span(candidates,k+1);
            check(tx.begin_transaction(nullptr)); check(tx.propose(k+1));
            check(forward(draft,tx.shadow_frontier()));
            motor::BurstVerifyResult verified{};
            check(verifier.verify(head,reinterpret_cast<const B*>(tx.canonical_frontier().last_hidden),
                output.p,candidates,masks,k+1,k<4?4:8,verified));
            require(verified.accepted_len==k,"unexpected verified prefix length");
            check(tx.verify(verified.accepted_len));
            check(tx.commit_transaction(verified.accepted_len,[&](unsigned n,abi::FrontierView& f,cudaStream_t stream) {
                if(batched) return forward(draft.first(n),f,stream);
                for(unsigned i=0;i<n;++i) {
                    auto status=forward(draft.subspan(i,1),f,stream);
                    if(!status) return status;
                }
                return host::Status{};
            },nullptr));
            for(auto token:draft.first(k)) append(token);
            const auto& frontier=tx.canonical_frontier();
            require(frontier.tape_pos==prompt.size()+tokens.size(),"partial replay tape_pos mismatch");
            auto state=snapshot(frontier);
            if(!batched) sequential=std::move(state);
            else {
                const double hidden=relative_l2(sequential.last,state.last);
                const double gdn=relative_l2(sequential.recurrent,state.recurrent);
                std::cout<<"partial k="<<k<<" hidden_rel_l2="<<hidden<<" gdn_rel_l2="<<gdn<<'\n';
                require(hidden<0.03 && gdn<0.004,"partial replay relative L2 exceeds tolerance");
            }
            while(!grammar.is_complete() && tokens.size()<128) {
                unsigned legal[16]{};
                grammar.legal_mask(legal);
                check(cudaMemcpy(mask_dev.p,legal,sizeof(legal),cudaMemcpyHostToDevice));
                check(head.execute(reinterpret_cast<const B*>(tx.canonical_frontier().last_hidden),
                    1,mask_dev.p,result.p,nullptr,nullptr));
                const auto token=result.download()[0].token_id;
                if(tokens.size()==offset+k) {
                    require(token==reference[offset+k],"partial replay correction mismatch");
                }
                append(token); consume(std::span(&token,1));
            }
            require(tokens==reference && tx.canonical_frontier().tape_pos==final[0].tape_pos,
                    "partial replay action or final tape_pos mismatch");
            motor::DecodedAction action{};
            check(motor::decode(tokens,lex,action,1,1,unsigned(prompt.size())));
            require(!std::memcmp(&actions[0].packet,&action.packet,sizeof(abi::ActionPacket)) &&
                actions[0].slices==action.slices && actions[0].is_thought_escape==action.is_thought_escape,
                "partial replay payload mismatch");
        }
    }
    m1::sync();
    const auto dynamic_allocations=tp_m1_audit_end?tp_m1_audit_end():0;
    guarded=false;
    check(cudaMemGetInfo(&free_after,&total));
    require(!allocations && !dynamic_allocations && free_before==free_after,"partial replay allocation or VRAM drift");
    for(unsigned mode=1;mode<4;++mode) {
        require(sequence[0]==sequence[mode],"sequential/burst token sequence mismatch");
        require(!std::memcmp(&actions[0].packet,&actions[mode].packet,sizeof(abi::ActionPacket)) &&
            actions[0].slices==actions[mode].slices && actions[0].is_thought_escape==actions[mode].is_thought_escape,
            "decoded ActionPacket mismatch");
        require(final[0].tape_pos==final[mode].tape_pos,"replay/abort tape_pos mismatch");
    }
    require(final[0].tape_pos==final[1].tape_pos && final[0].tape_pos==prompt.size()+sequence[0].size(),"tape_pos mismatch");
    compare("S",final[0].recurrent,final[1].recurrent);
    compare("conv",final[0].conv,final[1].conv); compare("last_hidden",final[0].last,final[1].last);
    compare("abort-control S",final[0].recurrent,final[2].recurrent);
    compare("abort-control conv",final[0].conv,final[2].conv);
    compare("abort-control last_hidden",final[0].last,final[2].last);
    compare("partial-control S",final[0].recurrent,final[3].recurrent);
    compare("partial-control conv",final[0].conv,final[3].conv);
    compare("partial-control last_hidden",final[0].last,final[3].last);
    std::cout<<"tape_pos bit_exact=1 value="<<final[0].tape_pos<<'\n';
    std::cout<<"Frontier bit equality is measured above; M=1 sequential GDN versus M>1 chunkwise GDN and GEMM rounding. "
               "Numerical assertion: max_abs <= 0.05 * max(1, reference_max_abs); exact token/packet assertions are separate.\n";
    const double a=double(sequence[0].size())/weight_sweeps[0],b=double(sequence[1].size())/weight_sweeps[1];
    std::cout<<"CommittedTokensPerWeightSweep A="<<sequence[0].size()<<'/'<<weight_sweeps[0]<<'='<<a
             <<" B="<<sequence[1].size()<<'/'<<weight_sweeps[1]<<'='<<b
             <<" sweep_speedup="<<b/a<<" wall_speedup="<<seconds[0]/seconds[1]<<'\n';
    std::cout<<"PASS: real 32L suffix burst; identical tokens/ActionPacket; frontier measured; zero post-warmup allocations\n";
}
}
int main(int argc,char** argv) {
    try {
        require(argc==3 || argc==4,"usage: m4_burst_e2e MODEL FIXTURE or --policy-only FIXTURE TOKENIZER");
        if (argc==4 && std::string_view(argv[1])=="--policy-only") {
            motor::MotorLexicon lex;
            check(lex.load((std::filesystem::path(argv[2])/"motor.tplexicon").string()));
            check(lex.load_tokenizer(argv[3]));
            action_proposals(lex);
            return 0;
        }
        require(argc==3,"unexpected burst test arguments");
        std::cout<<std::setprecision(10);
        // Resolve optional preload hooks dynamically; undefined weak symbols may be
        // resolved to zero by non-PIE links before the dynamic loader sees them.
        tp_m1_audit_begin=reinterpret_cast<AuditBegin>(dlsym(RTLD_DEFAULT,"tp_m1_audit_begin"));
        tp_m1_audit_end=reinterpret_cast<AuditEnd>(dlsym(RTLD_DEFAULT,"tp_m1_audit_end"));
        // Positive control ensures both direct and optional runtime/driver audits intercept calls.
        require(bool(tp_m1_audit_begin)==bool(tp_m1_audit_end),"allocation audit symbols unpaired");
        if(std::getenv("TP_REQUIRE_M1_AUDIT")) require(tp_m1_audit_begin,"dynamic allocation audit required");
        if(tp_m1_audit_begin) tp_m1_audit_begin();
        guarded=true; void* p{}; check(cudaMalloc(&p,16)); check(cudaFree(p)); guarded=false;
        require(allocations==2,"allocation audit inactive");
        if(tp_m1_audit_end) require(tp_m1_audit_end()>=2,"dynamic allocation audit inactive");
        synthetic(); real(argv[1],argv[2]); return 0;
    } catch(const std::exception& e) { if(tp_m1_audit_end) (void)tp_m1_audit_end(); guarded=false; std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
