#include "engine/session/report.hpp"
#include <iostream>
#include <map>
#include <cstring>

namespace {
bool sealed_interval=false;
std::uint64_t project_calls=0;
std::size_t live_bytes=0,peak_bytes=0;
std::map<void*,std::size_t> live_allocations;
// Fails after capture/FrameReady and transaction begin, before any dispatch.
class ThrowingObservation final : public tp::clock::IActuator {
public:
    tp::clock::DispatchAck dispatch(const tp::abi::ExecutionReceipt&,const tp::abi::ActionPacket&,
        std::uint32_t) override { throw std::runtime_error("unexpected dispatch"); }
    tp::abi::MotorState query_observed_state() const override { throw std::runtime_error("observation unavailable"); }
};
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if(sealed_interval) ++project_calls;
    const auto error=__real_cudaMalloc(p,n);
    if(error==cudaSuccess) { live_allocations[*p]=n; live_bytes+=n; peak_bytes=std::max(peak_bytes,live_bytes); }
    return error;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if(sealed_interval) ++project_calls;
    const auto error=__real_cudaFree(p);
    if(error==cudaSuccess) { const auto it=live_allocations.find(p);
        if(it!=live_allocations.end()) { live_bytes-=it->second; live_allocations.erase(it); } }
    return error;
}
int main(int argc,char** argv) {
    try {
        using namespace tp; using namespace engine; using detail::check; using detail::require;
        const std::filesystem::path model=argc>1?argv[1]:"/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4";
        const std::filesystem::path fixtures=argc>2?argv[2]:"engine/fixtures";
        const std::filesystem::path frame=argc>3?argv[3]:"tests/data/m3_desktop.bgrx";
        auto prompt=read_binary<abi::TokenId>(fixtures/"multimodal_prompt.u32"); auto raw=read_binary<unsigned char>(frame);
        auto first=std::find(prompt.begin(),prompt.end(),248056u); require(first!=prompt.end(),"image placeholders missing");
        audit_positive_control();
        EngineConfig config; config.model_dir=model; config.lexicon_path=fixtures/"motor.tplexicon";
        config.burst_policy=BurstPolicy::LegacySuffix;
        StepTelemetry legacy_serving;
        const FrameBytes input(raw);
        const auto begin=unsigned(first-prompt.begin());
        {
        EngineRuntime runtime(config); print_runtime(runtime.telemetry()); require(runtime.telemetry().sealed,"runtime not sealed");
        require(live_bytes==runtime.telemetry().allocated_bytes,"runtime allocation telemetry mismatch");
        sealed_interval=true;
        std::vector<abi::TokenId> recorded;
        StepTelemetry baseline;
        {
            Session session(runtime,SessionMode::StatelessWindow,false); clock::MockActuator actuator;
            std::size_t before{},after{},total{}; check(cudaMemGetInfo(&before,&total)); tp_m1_audit_begin();
            const auto status=session.step_multimodal(raw,prompt,unsigned(first-prompt.begin()),actuator,baseline);
            const auto calls=tp_m1_audit_end(); check(status); check(cudaMemGetInfo(&after,&total));
            std::cout<<"multimodal_mode=sequential "; print_step(baseline);
            require(calls==0 && before==after,"sequential multimodal post-SEAL allocations or VRAM drift");
            require(baseline.decode_weight_sweeps==baseline.action_tokens.size() && !baseline.burst_proposals,"baseline did not use sequential decode");
        }
        {
            Session session(runtime,SessionMode::StatelessWindow); clock::MockActuator actuator; StepTelemetry out;
            std::size_t before{},after{},total{}; check(cudaMemGetInfo(&before,&total)); tp_m1_audit_begin();
            const auto status=session.step_multimodal(raw,prompt,unsigned(first-prompt.begin()),actuator,out);
            const auto calls=tp_m1_audit_end(); check(status); check(cudaMemGetInfo(&after,&total));
            std::cout<<"multimodal_mode=suffix_burst "; print_step(out);
            auto sequential_packet=baseline.action,burst_packet=out.action;
            // Transaction/receipt identities intentionally differ between steps.
            sequential_packet.transaction_id=burst_packet.transaction_id=0;
            sequential_packet.receipt_id=burst_packet.receipt_id=0;
            require(baseline.action_tokens==out.action_tokens && baseline.action_wire==out.action_wire &&
                !std::memcmp(&sequential_packet,&burst_packet,sizeof(sequential_packet)),"multimodal sequential/burst ActionPacket mismatch");
            require(baseline.tape_pos==out.tape_pos,"multimodal sequential/burst tape position mismatch");
            require(out.burst_proposals && out.burst_accepted_tokens &&
                out.committed_tokens_per_weight_sweep>1,"multimodal suffix burst did not reduce weight sweeps");
            std::cout<<"multimodal_action_packet_payload_bit_exact=1 multimodal_decode_speedup="<<baseline.decode_ms/out.decode_ms
                <<" sequential_decode_ms="<<baseline.decode_ms<<" burst_decode_ms="<<out.decode_ms
                <<" sequential_total_ms="<<baseline.total_step_ms<<" burst_total_ms="<<out.total_step_ms<<'\n';
            require(calls==0 && before==after,"multimodal post-SEAL allocations or VRAM drift");
            require(out.action.transaction_id && out.action.receipt_id && out.transaction_phase==abi::TransactionPhase::Committed &&
                out.receipt_phase==abi::ReceiptPhase::Reconciled && out.reconciled_match && out.frame_evidence_fresh,"multimodal transaction/receipt");
            require(actuator.total_dispatch_calls()==1 && actuator.duplicate_dispatch_calls()==0,"multimodal dispatch count");
            recorded=out.action_tokens;
            std::cout<<"multimodal_post_seal_allocs="<<calls<<" multimodal_vram_delta_bytes="<<std::int64_t(before)-std::int64_t(after)<<'\n';
            // Invalid input must fail without consuming a slot or dispatching.
            StepTelemetry invalid; require(!session.step_multimodal({},prompt,unsigned(first-prompt.begin()),actuator,invalid),"short frame accepted");
            require(actuator.total_dispatch_calls()==1,"invalid input side effect");
        }
        // Both modes above warm the exact product input. Alternate modes to
        // sample the same thermal window; report independent medians per field.
        require(prompt.size()==923 && baseline.action_tokens.size()==14,"Product-923 fixture changed");
        std::vector<StepTelemetry> samples[2];
        std::size_t free_before{},free_after{},total{};
        check(cudaMemGetInfo(&free_before,&total));
        tp_m1_audit_begin();
        for (unsigned run=0;run<9;++run) for (unsigned burst=0;burst<2;++burst) {
            Session session(runtime,SessionMode::StatelessWindow,burst!=0);
            clock::MockActuator actuator;
            auto& step=samples[burst].emplace_back();
            check(session.step_multimodal(raw,prompt,unsigned(first-prompt.begin()),actuator,step));
            auto packet=step.action;
            packet.transaction_id=baseline.action.transaction_id;
            packet.receipt_id=baseline.action.receipt_id;
            require(step.action_tokens==baseline.action_tokens && step.action_wire==baseline.action_wire &&
                !std::memcmp(&packet,&baseline.action,sizeof(packet)) && step.tape_pos==937 &&
                step.decode_weight_sweeps==(burst?7u:14u) && step.reconciled_match &&
                actuator.total_dispatch_calls()==1,"warmed Product-923 parity");
        }
        const auto allocations=tp_m1_audit_end();
        check(cudaMemGetInfo(&free_after,&total));
        require(!allocations && free_before==free_after,"Product-923 allocation or VRAM drift");
        for (unsigned burst=0;burst<2;++burst) {
            auto median=[&](double StepTelemetry::*field) {
                std::vector<double> values;
                for (const auto& step:samples[burst]) values.push_back(step.*field);
                std::sort(values.begin(),values.end());
                return values[values.size()/2];
            };
            std::cout<<"Product-923 burst="<<burst<<" n="<<samples[burst].size()
                <<" capture_p50="<<median(&StepTelemetry::capture_preprocess_ms)
                <<" vision_p50="<<median(&StepTelemetry::vision_ms)
                <<" prefill_p50="<<median(&StepTelemetry::prefill_ms)
                <<" decode_p50="<<median(&StepTelemetry::decode_ms)
                <<" gpu_p50="<<median(&StepTelemetry::gpu_step_ms)
                <<" wall_p50="<<median(&StepTelemetry::total_step_ms)
                <<" post_seal_allocs="<<allocations<<" vram_delta_bytes="<<free_before-free_after<<'\n';
        }
        {
            Session session(runtime);
            check(session.reset());
            std::size_t before{},after{},total{};
            check(cudaMemGetInfo(&before,&total));
            tp_m1_audit_begin();
            check(session.step_serve(SessionMode::PersistentTape,std::span(&input,1),prompt,
                std::span(&begin,1),false,true,32,legacy_serving));
            check(session.drain_async_tail());
            const auto calls=tp_m1_audit_end();
            check(cudaMemGetInfo(&after,&total));
            require(!calls && before==after,"legacy serving post-SEAL allocation or VRAM drift");
        }
        {
            Session session(runtime,SessionMode::StatelessWindow); ThrowingObservation unavailable;
            clock::MockActuator actuator; StepTelemetry out;
            const auto epoch=session.epoch(); tp_m1_audit_begin();
            const auto failed=session.step_recorded_replay(recorded,unavailable,out);
            require(!failed && session.epoch()==epoch,"failed observation published transaction state");
            check(session.step_recorded_replay(recorded,actuator,out));
            const auto calls=tp_m1_audit_end();
            require(calls==0 && actuator.total_dispatch_calls()==1 && session.epoch()==epoch+1 &&
                out.receipt_phase==abi::ReceiptPhase::Reconciled,"pipeline did not recover after observation failure");
            std::cout<<"pipeline_failure_recovery=PASS post_seal_allocs="<<calls<<'\n';
        }
        // Preserve the canonical epoch while starting a fresh independent window.
        // Stateless reset runs once, then the persistent session keeps its tape.
        { Session reset(runtime,SessionMode::StatelessWindow); clock::MockActuator actuator; StepTelemetry out;
          check(reset.step_recorded_replay(recorded,actuator,out)); }
        { Session session(runtime,SessionMode::PersistentTape); clock::MockActuator actuator;
          replay_10k(session,recorded,actuator); }
        sealed_interval=false;
        require(project_calls==0,"post-SEAL project CUDA allocation/free");
        }
        require(live_allocations.empty() && live_bytes==0,"GPU owners leaked allocations during teardown");
        std::cout<<"project_post_seal_allocs="<<project_calls<<" project_peak_bytes="<<peak_bytes<<" project_live_bytes_after_teardown="<<live_bytes<<'\n';
        {
            config.burst_policy=BurstPolicy::ActionAware;
            EngineRuntime runtime(config);
            require(runtime.telemetry().sealed && live_bytes==runtime.telemetry().allocated_bytes,
                "action-aware runtime SEAL or allocation telemetry mismatch");
            const auto project_calls_before=project_calls;
            const auto user_turn=std::find(prompt.begin()+1,prompt.end(),248045u);
            require(user_turn<first,"missing user turn in Product-923 fixture");
            std::vector<abi::TokenId> repeat_prompt{248046,198}; // Close the previous assistant turn.
            repeat_prompt.insert(repeat_prompt.end(),user_turn,prompt.end());
            const auto repeat_begin=2u+unsigned(first-user_turn);
            sealed_interval=true;
            {
                Session session(runtime);
                std::array<StepTelemetry,2> steps;
                std::size_t before{},after{},total{};
                check(cudaMemGetInfo(&before,&total));
                tp_m1_audit_begin();
                for (bool burst:{false,true}) {
                    check(session.reset());
                    check(session.step_serve(SessionMode::PersistentTape,std::span(&input,1),prompt,
                        std::span(&begin,1),false,burst,32,steps[burst]));
                    check(session.drain_async_tail());
                }
                StepTelemetry repeated;
                check(session.step_serve(SessionMode::PersistentTape,std::span(&input,1),repeat_prompt,
                    std::span(&repeat_begin,1),false,true,32,repeated));
                check(session.drain_async_tail());
                const auto allocations=tp_m1_audit_end();
                check(cudaMemGetInfo(&after,&total));
                const auto& sequential=steps[0];
                const auto& optimized=steps[1];
                auto packet=optimized.action;
                packet.transaction_id=sequential.action.transaction_id;
                require(sequential.action_tokens.size()==14 && optimized.action_tokens==sequential.action_tokens &&
                    optimized.action_wire==sequential.action_wire && optimized.tape_pos==sequential.tape_pos &&
                    optimized.action_tokens==legacy_serving.action_tokens &&
                    !std::memcmp(&packet,&sequential.action,sizeof(packet)),"action-aware serving packet/token parity");
                const auto foreground=[](const StepTelemetry& step) {
                    return step.decode_weight_sweeps-unsigned(step.async_tail);
                };
                require(optimized.burst_full_accepts>0 && optimized.burst_prechecks>=optimized.burst_proposals &&
                    optimized.burst_proposals==optimized.burst_full_accepts+optimized.burst_partial_accepts &&
                    optimized.burst_partial_accepts==optimized.burst_replay_sweeps &&
                    foreground(optimized)<foreground(sequential),"action-aware serving failed to reduce foreground sweeps");
                require(optimized.burst_previous_action_proposals==0 && repeated.burst_previous_action_proposals>0 &&
                    repeated.action.token_count==repeated.action_tokens.size() && !repeated.action_tokens.empty() &&
                    repeated.epoch==optimized.epoch+1 && repeated.tape_pos==optimized.tape_pos+
                        repeat_prompt.size()+repeated.token_ids.size(),"persistent repeat did not use PreviousAction");
                require(!allocations && before==after,"action-aware post-SEAL allocation or VRAM drift");
                std::cout<<"M14 serving sequential_foreground_sweeps="<<foreground(sequential)
                    <<" legacy_foreground_sweeps="<<foreground(legacy_serving)
                    <<" action_aware_foreground_sweeps="<<foreground(optimized)
                    <<" sequential_decode_ms="<<sequential.decode_ms<<" legacy_decode_ms="<<legacy_serving.decode_ms
                    <<" action_aware_decode_ms="<<optimized.decode_ms
                    <<" repeat_previous_action_proposals="<<repeated.burst_previous_action_proposals
                    <<" post_seal_allocations="<<allocations<<" vram_delta_bytes="<<std::int64_t(before)-std::int64_t(after)<<'\n';
            }
            sealed_interval=false;
            require(project_calls==project_calls_before,"action-aware post-SEAL project CUDA allocation/free");
        }
        require(live_allocations.empty() && live_bytes==0,"action-aware GPU owners leaked allocations during teardown");
        std::cout<<"PASS: real multimodal Session and 10000-step O7 recorded replay\n"; return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
