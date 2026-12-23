// Composition root for Gate 2. No Python/framework runtime, no full output head.
#include "cortex/trunk/cortex_trunk.hpp"
#include "motor/readout/readout_head.hpp"
#include "motor/codec/action_codec.hpp"
#include "arena/layout/memory_plan.hpp"
#include "arena/residency/solver.hpp"
#include "core/host/device_probe.hpp"
#include "tests/m1_test_utils.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>

namespace {
std::map<void*,std::size_t> live;
std::size_t live_bytes=0, peak_bytes=0;
bool guarded=false;
std::uint64_t guarded_calls=0;
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if(guarded) ++guarded_calls;
    auto e=__real_cudaMalloc(p,n);
    if(e==cudaSuccess) { live[*p]=n; live_bytes+=n; peak_bytes=std::max(peak_bytes,live_bytes); }
    return e;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if(guarded) ++guarded_calls;
    auto e=__real_cudaFree(p);
    if(e==cudaSuccess) { auto i=live.find(p); if(i!=live.end()) { live_bytes-=i->second; live.erase(i); } }
    return e;
}
int main(int argc,char** argv) {
    try {
        using namespace tp;
        using B=__nv_bfloat16;
        using m1::check; using m1::require;
        require(argc==3,"usage: tp_m2_action_e2e MODEL_DIRECTORY FIXTURE_DIRECTORY");
        std::cout<<std::fixed<<std::setprecision(6);
        const std::filesystem::path model=argv[1], fixture=argv[2];
        auto prompt=m1::read<std::uint32_t>(fixture/"action_prompt.u32");
        require(!prompt.empty() && prompt.size()<=256,"invalid action prompt length");
        for(auto id:prompt) require(id<248320,"invalid prompt token");
        // Positive control for byte accounting and post-initialization allocation audit.
        void* probe{}; guarded_calls=0; guarded=true;
        check(cudaMalloc(&probe,256)); check(cudaFree(probe)); guarded=false;
        require(guarded_calls==2 && live_bytes==0 && peak_bytes==256,"inactive allocation audit");
        peak_bytes=0;
        abi::DeviceSpec spec{}; check(host::probe_device(0,spec));
        // Validate the real 16 GiB budget plan, including reserved later-phase regions.
        auto budget_spec=spec;
        budget_spec.usable_vram_bytes=std::min<std::uint64_t>(spec.usable_vram_bytes,16*arena::kGiB);
        // cuBLAS/module residency reduces free VRAM relative to the probe-only M0
        // process. Keep an explicit 1 GiB unused margin plus the 512 MiB external
        // reserve; the default 9% margin would select tiered embeddings here.
        arena::SolverOptions options; options.headroom_bytes=arena::kGiB;
        abi::TargetProfile profile{}; check(arena::solve_target_profile(budget_spec,options,profile));
        require(profile.residency==abi::ResidencyPolicy::CompactOnly && profile.max_tape_len==262144,
                "16 GiB plan must retain CompactOnly + 256K tape");
        arena::MemoryPlan plan; check(arena::build_memory_plan(profile,plan));
        check(arena::validate_memory_plan(plan));
        cortex::trunk::CheckpointLoader checkpoint; checkpoint.load(model,abi::ResidencyPolicy::CompactOnly);
        for(const auto& [name,t]:checkpoint.tensors()) {
            (void)t; require(name.find("lm_head")==std::string::npos,"full lm_head on GPU");
        }
        motor::MotorLexicon lex; check(lex.load((fixture/"motor.tplexicon").string()));
        check(lex.load_tokenizer((model/"tokenizer.json").string()));
        motor::CompactLexiconReadout head; check(head.initialize(lex,1));
        constexpr unsigned cap=262144;
        m1::Buffer<unsigned char> keys(8ull*4*cap*256),values(keys.count);
        m1::Buffer<__half> ks(8ull*4*cap),vs(ks.count);
        auto tape=cortex::tape::make_tape_view(keys.p,values.p,ks.p,vs.p,cap);
        check(cortex::tape::validate_tape_view(tape));
        m1::Buffer<float> recurrent(24ull*32*128*128);
        m1::Buffer<B> tails(24ull*3*8192),last(4096),output(prompt.size()*4096);
        m1::Buffer<std::uint32_t> ids(prompt.size()),mask(16);
        m1::Buffer<std::int32_t> positions(prompt.size());
        m1::Buffer<motor::HeadResult> result(1);
        abi::FrontierView frontier{};
        frontier.recurrent=reinterpret_cast<std::uint64_t>(recurrent.p);
        frontier.convolution=reinterpret_cast<std::uint64_t>(tails.p);
        frontier.last_hidden=reinterpret_cast<std::uint64_t>(last.p);
        cortex::trunk::CortexTrunk trunk;
        trunk.initialize(checkpoint.weights(),int(prompt.size()),cortex::trunk::fp8_tape_attention);
        auto partition=[&](abi::PartitionId id) -> std::uint64_t {
            for(const auto& r:plan.allocations) if(r.partition==id) return r.bytes;
            throw std::runtime_error("missing MemoryPlan partition");
        };
        require(checkpoint.allocation_bytes()<=partition(abi::PartitionId::Weights),"weight partition exceeded");
        require(keys.count+values.count==partition(abi::PartitionId::KvData),"tape data partition mismatch");
        require((ks.count+vs.count)*sizeof(__half)==partition(abi::PartitionId::KvScale),"tape scale partition mismatch");
        require(lex.weights.size()*2<=partition(abi::PartitionId::Lexicon),"compact head partition exceeded");
        require(recurrent.count*4+tails.count*2+last.count*2<=partition(abi::PartitionId::FrontierBanks),
                "frontier partition exceeded");
        const auto scratch=trunk.workspace_bytes()+head.gpu_scratch_bytes()+512*4+output.count*2+
                           ids.count*4+positions.count*4+mask.count*4+sizeof(motor::HeadResult);
        require(scratch<=partition(abi::PartitionId::Workspace),"workspace partition exceeded");
        std::size_t peak_observed=0;
        auto memory=[&] {
            std::size_t free{},total{}; check(cudaMemGetInfo(&free,&total));
            peak_observed=std::max(peak_observed,total-free);
        };
        memory();
        auto forward=[&](const std::vector<std::uint32_t>& tokens) {
            ids.upload(tokens);
            std::vector<std::int32_t> pos(tokens.size());
            for(std::size_t i=0;i<pos.size();++i) pos[i]=std::int32_t(frontier.tape_pos+i);
            positions.upload(pos);
            const auto address=reinterpret_cast<std::uint64_t>(positions.p);
            abi::PositionPlan p{address,address,address,unsigned(tokens.size()),0};
            check(trunk.forward(ids.p,nullptr,int(tokens.size()),p,tape,frontier,output.p));
        };
        auto reset=[&] {
            check(cudaMemset(recurrent.p,0,recurrent.count*sizeof(float)));
            check(cudaMemset(tails.p,0,tails.count*sizeof(B)));
            frontier.tape_pos=0;
        };
        // Warm both shapes and readout before auditing the real prompt/decode.
        reset(); forward(prompt); forward({248077});
        check(head.execute(last.p,1,nullptr,result.p,nullptr,nullptr)); m1::sync(); reset();
        guarded_calls=0; guarded=true;
        const auto begin=std::chrono::steady_clock::now();
        forward(prompt); m1::sync();
        const double prefill_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        motor::MotorGrammar grammar(lex);
        std::vector<abi::TokenId> generated;
        std::string wire;
        double total_ms=0;
        for(unsigned step=0;step<128 && !grammar.is_complete();++step) {
            const auto start=std::chrono::steady_clock::now();
            std::vector<std::uint32_t> legal(16); grammar.legal_mask(legal.data());
            // Explicit action-only request: disable thought arbitration at Start.
            // All subsequent token choices are greedy logits over the full DFA mask.
            if(step==0) {
                const int thought=lex.local_id(248080); require(thought>=0,"missing thought token");
                legal[unsigned(thought)/32]&=~(1u<<(unsigned(thought)%32));
            }
            mask.upload(legal); check(head.execute(last.p,1,mask.p,result.p,nullptr,nullptr));
            const auto r=result.download()[0];
            require(std::isfinite(r.best_logit) && grammar.is_legal(r.token_id),"invalid model readout");
            check(grammar.advance(r.token_id)); generated.push_back(r.token_id); wire+=lex.text(r.token_id);
            // Consume even action_end so the frontier contains the complete packet.
            forward({r.token_id}); m1::sync();
            const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
            total_ms+=ms; memory();
            std::cout<<"decode_step="<<step<<" token="<<r.token_id<<" logit="<<r.best_logit<<" eager_wall_ms="<<ms<<'\n';
        }
        guarded=false;
        require(guarded_calls==0,"allocation/free during action forward/readout");
        require(grammar.is_complete(),"model did not complete an action within 128 tokens");
        motor::DecodedAction action;
        check(motor::decode(generated,lex,action,1,1,unsigned(prompt.size())));
        require(!action.is_thought_escape && action.packet.token_count==generated.size(),"invalid ActionPacket");
        require(frontier.tape_pos==prompt.size()+generated.size(),"frontier not advanced exactly once");
        require(peak_bytes<=plan.arena_bytes && peak_observed<profile.vram_budget_bytes-profile.external_reserve,
                "action runtime exceeds MemoryPlan/budget");
        std::cout<<"wire="<<wire<<'\n'<<"ActionPacket dx="<<action.packet.dx<<" dy="<<action.packet.dy
                 <<" wheel="<<action.packet.wheel<<" token_count="<<action.packet.token_count<<'\n';
        for(unsigned i=0;i<6;++i) { std::cout<<"S"<<i<<"=["; for(const auto& key:action.slices[i]) std::cout<<key<<' '; std::cout<<"]\n"; }
        std::cout<<"exact_project_cudaMalloc_peak_bytes="<<peak_bytes
                 <<" observed_device_peak_bytes="<<peak_observed<<" MemoryPlan_arena_bytes="<<plan.arena_bytes
                 <<" budget_bytes="<<profile.vram_budget_bytes<<'\n'
                 <<"tape_payload_bytes="<<keys.count+values.count<<" tape_scale_bytes="<<(ks.count+vs.count)*2
                 <<" prefill_tokens="<<prompt.size()<<" prefill_wall_ms="<<prefill_ms
                 <<" eager_decode_wall_ms_per_token="<<total_ms/generated.size()<<'\n'
                 <<"PASS: real 32L FP8 256K-capacity tape + CompactOnly + DFA + ActionPacket; zero forward allocations\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
