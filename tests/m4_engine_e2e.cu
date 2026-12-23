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
        std::cout<<"PASS: real multimodal Session and 10000-step O7 recorded replay\n"; return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
