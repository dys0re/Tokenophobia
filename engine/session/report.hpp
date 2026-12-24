#pragma once
#include "engine/session/session.hpp"
#include "engine/bootstrap/runtime_internal.hpp"
#include <fstream>
#include <iostream>
#include <iomanip>
#include <dlfcn.h>
#include <cstdlib>
// Optional external runtime/driver allocation interposer. Absence is reported,
// never silently interpreted as evidence of zero allocations.
inline const auto tp_m1_audit_begin = reinterpret_cast<void(*)()>(dlsym(RTLD_DEFAULT,"tp_m1_audit_begin"));
inline const auto tp_m1_audit_end = reinterpret_cast<std::uint64_t(*)()>(dlsym(RTLD_DEFAULT,"tp_m1_audit_end"));
namespace tp::engine {
template<class T> std::vector<T> read_binary(const std::filesystem::path& path) {
    const auto bytes=std::filesystem::file_size(path);
    detail::require(bytes%sizeof(T)==0,"binary element size"); std::vector<T> v(bytes/sizeof(T));
    std::ifstream f(path,std::ios::binary); detail::require(bool(f.read(reinterpret_cast<char*>(v.data()),bytes)),"binary read failed"); return v;
}
inline void print_runtime(const RuntimeTelemetry& t) {
    std::cout<<"{\"sm_arch\":"<<t.device.sm_arch<<",\"sm_count\":"<<t.device.sm_count
      <<",\"vram_bytes\":"<<t.device.vram_bytes<<",\"usable_vram_bytes\":"<<t.device.usable_vram_bytes
      <<",\"workspace_bytes\":"<<t.profile.workspace_bytes<<",\"tape_capacity\":"<<t.profile.max_tape_len
      <<",\"residency\":\"CompactOnly\",\"memory_plan_bytes\":"<<t.memory_plan_bytes
      <<",\"allocated_bytes\":"<<t.allocated_bytes<<",\"sealed\":"<<(t.sealed?"true":"false")<<"}\n";
}
inline void print_step(const StepTelemetry& t) {
    std::cout<<std::fixed<<std::setprecision(3)<<"{\"step_id\":"<<t.step_id<<",\"epoch\":"<<t.epoch
      <<",\"tape_pos\":"<<t.tape_pos<<",\"frame_id\":"<<t.frame_id
      <<",\"capture_preprocess_ms\":"<<t.capture_preprocess_ms<<",\"vision_ms\":"<<t.vision_ms
      <<",\"prefill_ms\":"<<t.prefill_ms<<",\"decode_ms\":"<<t.decode_ms<<",\"exec_ms\":"<<t.exec_ms
      <<",\"decode_weight_sweeps\":"<<t.decode_weight_sweeps<<",\"CommittedTokensPerWeightSweep\":"<<t.committed_tokens_per_weight_sweep
      <<",\"burst_proposals\":"<<t.burst_proposals<<",\"burst_accepted_tokens\":"<<t.burst_accepted_tokens
      <<",\"gpu_step_ms\":"<<t.gpu_step_ms<<",\"total_step_ms\":"<<t.total_step_ms<<",\"action_tokens\":[";
    for (std::size_t i=0;i<t.action_tokens.size();++i) { if(i) std::cout<<','; std::cout<<t.action_tokens[i]; }
    std::cout<<"],\"action_wire\":\"";
    for (unsigned char c:t.action_wire) {
        if(c=='"' || c=='\\') std::cout<<'\\'<<char(c);
        else if(c<32) std::cout<<"\\u00"<<std::hex<<std::setw(2)<<std::setfill('0')<<unsigned(c)<<std::dec<<std::setfill(' ');
        else std::cout<<char(c);
    }
    std::cout<<"\",\"action\":{\"transaction_id\":"<<t.action.transaction_id<<",\"receipt_id\":"<<t.action.receipt_id
      <<",\"dx\":"<<t.action.dx<<",\"dy\":"<<t.action.dy<<",\"wheel\":"<<t.action.wheel
      <<",\"motor_class\":"<<t.action.motor_class<<",\"flags\":"<<t.action.flags<<",\"reserved\":"<<t.action.reserved
      <<",\"token_begin\":"<<t.action.token_begin<<",\"token_count\":"<<t.action.token_count
      <<"},\"transaction_phase\":"<<unsigned(t.transaction_phase)<<",\"receipt_phase\":"<<unsigned(t.receipt_phase)
      <<",\"reconciled_match\":"<<(t.reconciled_match?"true":"false")<<",\"frame_evidence_fresh\":"<<(t.frame_evidence_fresh?"true":"false")<<"}\n";
}
inline void audit_positive_control() {
    detail::require(tp_m1_audit_begin && tp_m1_audit_end,"allocation interposer required for audited replay");
    tp_m1_audit_begin(); void* p{}; detail::check(cudaMalloc(&p,256)); detail::check(cudaFree(p));
    detail::require(tp_m1_audit_end()>=2,"allocation interposer inactive");
}
inline void replay_10k(Session& session,std::span<const abi::TokenId> tokens,clock::MockActuator& actuator) {
    using namespace detail;
    check(cudaDeviceSynchronize()); std::size_t before{},total{}; check(cudaMemGetInfo(&before,&total));
    const auto calls_before=actuator.total_dispatch_calls(),duplicates_before=actuator.duplicate_dispatch_calls();
    StepTelemetry out; std::uint64_t epoch=session.epoch(),aborts=0,commits=0,aborted_effects=0,timeout_cases=0,partial_ack_cases=0,full_accepts=0,partial_accepts=0; std::size_t max_receipts=0;
    const bool audited=tp_m1_audit_begin && tp_m1_audit_end;
    if (std::getenv("TP_REQUIRE_M1_AUDIT")) require(audited,"allocation interposer required for audited replay");
    if (audited) tp_m1_audit_begin();
    const auto start=Time::now();
    try {
        for (unsigned i=0;i<10000;++i) {
            const auto calls=actuator.total_dispatch_calls();
            const bool timeout=(i%97==0),partial_ack=(i%97==1);
            actuator.set_fault_mode(timeout?clock::MockActuator::FaultMode::kTimeout:
                partial_ack?clock::MockActuator::FaultMode::kPartialAck:clock::MockActuator::FaultMode::kNormal,1);
            check(session.step_recorded_replay(tokens,actuator,out));
            require(out.epoch>=epoch,"epoch regressed");
            if (out.transaction_phase==abi::TransactionPhase::Aborted) {
                ++aborts; aborted_effects+=actuator.total_dispatch_calls()-calls;
                require(out.epoch==epoch && out.receipt_phase==abi::ReceiptPhase::Rejected,"abort published state");
            } else {
                ++commits;
                if (out.transaction.accepted_len<out.transaction.proposed_len) ++partial_accepts; else ++full_accepts;
                timeout_cases+=timeout; partial_ack_cases+=partial_ack;
                require(out.epoch==epoch+1 && (timeout || out.reconciled_match) && out.frame_evidence_fresh &&
                    out.receipt_phase==abi::ReceiptPhase::Reconciled,"committed replay did not reconcile");
            }
            epoch=out.epoch; max_receipts=std::max(max_receipts,session.receipt_count());
            require(max_receipts<=32,"receipt map unbounded");
        }
    } catch (...) { if(audited) (void)tp_m1_audit_end(); throw; }
    check(cudaDeviceSynchronize()); const auto allocs=audited?tp_m1_audit_end():0;
    std::size_t after{}; check(cudaMemGetInfo(&after,&total));
    const auto dispatches=actuator.total_dispatch_calls()-calls_before;
    const auto duplicates=actuator.duplicate_dispatch_calls()-duplicates_before;
    require(before==after && (!audited || allocs==0),"replay GPU allocation or VRAM drift");
    require(dispatches==commits && duplicates==0 && aborted_effects==0,"replay side effects");
    std::cout<<"{\"steps\":10000,\"vram_delta_bytes\":"<<std::int64_t(before)-std::int64_t(after)
      <<",\"post_seal_allocs\":"; if(audited) std::cout<<allocs; else std::cout<<"null";
    std::cout<<",\"dispatches\":"<<dispatches<<",\"duplicates\":"<<duplicates<<",\"aborts\":"<<aborts
      <<",\"full_accepts\":"<<full_accepts<<",\"partial_accepts\":"<<partial_accepts
      <<",\"timeout_cases\":"<<timeout_cases<<",\"partial_ack_cases\":"<<partial_ack_cases
      <<",\"aborted_side_effects\":"<<aborted_effects<<",\"receipt_map_size\":"<<session.receipt_count()
      <<",\"max_receipt_map_size\":"<<max_receipts<<",\"epoch_monotonic\":true,\"epoch\":"<<epoch
      <<",\"elapsed_ms\":"<<elapsed(start)<<"}\n";
}
}
