#include "engine/session/session.hpp"
#include "engine/bootstrap/runtime_internal.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace tp::engine {
using namespace detail;
namespace {
abi::MotorState predict(clock::IActuator& actuator,const abi::ActionPacket& packet) {
    auto state=actuator.query_observed_state();
    auto add=[](std::int32_t a,std::int32_t b) { return std::int32_t(std::clamp<std::int64_t>(std::int64_t(a)+b,
        std::numeric_limits<std::int32_t>::min(),std::numeric_limits<std::int32_t>::max())); };
    state.cursor_x=add(state.cursor_x,packet.dx); state.cursor_y=add(state.cursor_y,packet.dy); ++state.last_event_seq;
    return state;
}
}
Session::Session(EngineRuntime& runtime,SessionMode mode):runtime_(runtime),mode_(mode) {
    auto& r=*runtime_.impl_; require(r.telemetry.sealed && !r.session_active,"runtime requires one exclusive Session"); r.session_active=true;
}
Session::~Session() { recover(); runtime_.impl_->session_active=false; }
abi::Epoch Session::epoch() const { return runtime_.impl_->tx.canonical_frontier().epoch; }
std::size_t Session::receipt_count() const { return runtime_.impl_->receipts.retained_count(); }
void Session::recover() noexcept {
    auto& tx=runtime_.impl_->tx; auto p=tx.current_transaction().phase;
    if (p==abi::TransactionPhase::Open || p==abi::TransactionPhase::Proposed || p==abi::TransactionPhase::Verified || p==abi::TransactionPhase::Committing)
        (void)tx.abort_transaction();
    (void)cudaDeviceSynchronize();
}
std::uint64_t Session::capture(std::span<const unsigned char> raw,bool preprocess) {
    auto& r=*runtime_.impl_; retina::FrameLease lease;
    require(raw.size()==1280*720*4,"expected 1280x720 BGRX frame");
    check(r.ring.poll_retirements()); require(r.ring.begin_produce(lease),"FrameRing backpressure");
    std::memcpy(r.shm.slot_ptr(lease.slot_idx),raw.data(),raw.size());
    check(r.ring.publish(lease,1280,720,5120,abi::FrameFormat::BGRX8888,step_id_));
    require(r.ring.acquire_latest(lease),"FrameRing acquire failed");
    try {
        if (preprocess) {
            check(cudaMemcpyAsync(r.pixels.p,r.shm.slot_ptr(lease.slot_idx),raw.size(),cudaMemcpyHostToDevice));
            check(retina::preprocess_bf16({r.pixels.p,1280,720,5120,abi::FrameFormat::BGRX8888,{}},r.grid,r.patches.p,r.grid.elements(),nullptr));
        }
        check(r.ring.mark_gpu_in_flight(lease.slot_idx,nullptr));
        check(cudaDeviceSynchronize()); check(r.ring.poll_retirements());
    } catch (...) { (void)cudaDeviceSynchronize(); (void)r.ring.retire_slot(lease.slot_idx); throw; }
    return lease.frame.frame_id;
}
void Session::complete(StepTelemetry& out,clock::IActuator& actuator,const abi::MotorState& expected,bool aborted) {
    auto& r=*runtime_.impl_; auto start=Time::now();
    r.receipts.prune_reconciled(31);
    abi::ExecutionReceipt receipt{};
    check(r.receipts.propose_receipt(r.tx.current_transaction(),out.frame_id,0,1,expected,step_id_*4,receipt));
    out.action.receipt_id=receipt.receipt_id;
    if (aborted) {
        // Negative control: the real dispatch gate must reject this transaction.
        require(!r.receipts.dispatch_command(receipt.receipt_id,0,r.tx.current_transaction(),out.action,actuator,step_id_*4+1),"aborted dispatch accepted");
    } else {
        const auto dispatched=r.receipts.dispatch_command(receipt.receipt_id,0,r.tx.current_transaction(),out.action,actuator,step_id_*4+1);
        if (!dispatched) require(r.receipts.find(receipt.receipt_id)->phase==abi::ReceiptPhase::Unknown,"dispatch failed without uncertain outcome");
        // A duplicate request must never reach the actuator, even after ACK.
        const auto deduplicated_before=r.receipts.deduplicated_count();
        const auto duplicate=r.receipts.dispatch_command(receipt.receipt_id,0,r.tx.current_transaction(),out.action,actuator,step_id_*4+1);
        if (dispatched) {
            check(duplicate); require(r.receipts.deduplicated_count()==deduplicated_before+1,"ACK duplicate was not deduplicated");
        } else require(!duplicate,"Unknown receipt allowed resend");
        const auto observed_frame=capture(r.recorded_frame,false);
        clock::ReconcileResult reconciled;
        check(r.receipts.reconcile_receipt(receipt.receipt_id,actuator.query_observed_state(),observed_frame,step_id_*4+2,reconciled));
        require(!r.receipts.dispatch_command(receipt.receipt_id,0,r.tx.current_transaction(),out.action,actuator,step_id_*4+3),"reconciled receipt allowed resend");
        out.reconciled_match=reconciled.matched; out.frame_evidence_fresh=reconciled.frame_evidence_fresh;
    }
    out.receipt_phase=r.receipts.find(receipt.receipt_id)->phase;
    out.transaction=r.tx.current_transaction();
    out.transaction_phase=out.transaction.phase;
    out.epoch=r.tx.canonical_frontier().epoch; out.tape_pos=r.tx.canonical_frontier().tape_pos;
    out.exec_ms=elapsed(start);
}
host::Status Session::step_multimodal(std::span<const unsigned char> raw,std::span<const abi::TokenId> prompt,
    std::uint32_t begin,clock::IActuator& actuator,StepTelemetry& out) {
    try {
        auto& r=*runtime_.impl_; const auto start=Time::now();
        require(!r.config.recorded_replay_only && r.config.enable_vision,"multimodal inference unavailable");
        require(!prompt.empty() && prompt.size()<=r.config.max_prompt_tokens,"prompt capacity");
        require(begin>0 && std::size_t(begin)+880<prompt.size(),"image span bounds");
        require(prompt[begin-1]==248053 && prompt[begin+880]==248054,"image delimiters");
        require(std::count(prompt.begin(),prompt.end(),248056u)==880 &&
            std::all_of(prompt.begin()+begin,prompt.begin()+begin+880,[](auto id){return id==248056;}),"image span must contain exactly 880 placeholders");
        for (auto id:prompt) require(id<motor::MotorLexicon::vocab,"prompt token range");
        require(raw.size()==r.recorded_frame.size(),"expected 1280x720 BGRX frame");
        if (mode_==SessionMode::StatelessWindow) r.reset_window();
        require(!r.recorded_state,"recorded replay state cannot feed model inference; reset the window");
        require(prompt.size()+128<=r.tape.capacity-r.tx.canonical_frontier().tape_pos,"tape capacity exhausted");
        out={}; out.step_id=++step_id_; out.action_tokens.reserve(128); out.action_wire.reserve(1024);
        std::copy(raw.begin(),raw.end(),r.recorded_frame.begin());
        auto stage=Time::now(); out.frame_id=capture(raw,true); out.capture_preprocess_ms=elapsed(stage); stage=Time::now();
        const auto base=r.tx.canonical_frontier().tape_pos;
        const auto origin=std::int32_t(base+r.tx.canonical_frontier().rope.position_delta);
        abi::VisualTokenPlan visual{}; abi::PositionPlan vp{};
        check(r.vit.forward(r.patches.p,r.visual_hidden.p));
        check(r.merger.forward(r.visual_hidden.p,r.visual_embedding.p,visual,vp,out.frame_id,origin+int(begin)));
        check(cudaDeviceSynchronize()); out.vision_ms=elapsed(stage); stage=Time::now();
        r.ids.upload(prompt.data(),prompt.size());
        check(cortex::trunk::embedding_lookup_bf16(r.checkpoint.weights().embedding,r.ids.p,r.embedding.p,int(prompt.size())));
        check(cudaMemcpyAsync(r.embedding.p+std::size_t(begin)*4096,r.visual_embedding.p,880ull*4096*2,cudaMemcpyDeviceToDevice));
        for (std::size_t i=0;i<prompt.size();++i) r.host_positions[i]=origin+int(i)-(i>=begin?840:0);
        abi::DeviceAddr visual_positions[]={vp.positions_t,vp.positions_h,vp.positions_w};
        for (unsigned axis=0;axis<3;++axis) {
            r.positions[axis].upload(r.host_positions.data(),prompt.size());
            check(cudaMemcpyAsync(r.positions[axis].p+begin,reinterpret_cast<void*>(visual_positions[axis]),880*4,cudaMemcpyDeviceToDevice));
        }
        check(r.tx.begin_transaction(nullptr));
        check(r.trunk.forward(nullptr,r.embedding.p,int(prompt.size()),
            {addr(r.positions[0].p),addr(r.positions[1].p),addr(r.positions[2].p),unsigned(prompt.size()),0},r.tape,r.tx.shadow_frontier(),r.output.p));
        r.tx.shadow_frontier().rope.position_delta-=840;
        check(cudaDeviceSynchronize()); out.prefill_ms=elapsed(stage); stage=Time::now();
        motor::MotorGrammar grammar(r.lexicon);
        for (unsigned i=0;i<128 && !grammar.is_complete();++i) {
            std::uint32_t legal[16]; grammar.legal_mask(legal);
            if (!i) { const int thought=r.lexicon.local_id(248080); require(thought>=0,"missing thought token"); legal[thought/32]&=~(1u<<(thought%32)); }
            r.mask.upload(legal,16);
            check(r.head.execute(reinterpret_cast<__nv_bfloat16*>(r.tx.shadow_frontier().last_hidden),1,r.mask.p,r.result.p,nullptr,nullptr));
            motor::HeadResult result{}; check(cudaMemcpy(&result,r.result.p,sizeof(result),cudaMemcpyDeviceToHost));
            require(std::isfinite(result.best_logit) && grammar.is_legal(result.token_id),"invalid model readout");
            check(grammar.advance(result.token_id)); out.action_tokens.push_back(result.token_id); out.action_wire+=r.lexicon.text(result.token_id);
            r.forward_token(result.token_id);
        }
        check(cudaDeviceSynchronize()); out.decode_ms=elapsed(stage); require(grammar.is_complete(),"incomplete action");
        motor::DecodedAction decoded;
        check(motor::decode(out.action_tokens,r.lexicon,decoded,r.tx.current_transaction().transaction_id,0,base+unsigned(prompt.size())));
        out.action=decoded.packet; const auto expected=predict(actuator,out.action); r.tx.shadow_frontier().predicted_motor=expected;
        const auto length=unsigned(prompt.size()+out.action_tokens.size());
        auto& f=r.tx.shadow_frontier(); f.rope.temporal=f.rope.height=f.rope.width=f.tape_pos+f.rope.position_delta;
        check(r.tx.propose(length)); check(r.tx.verify(length)); check(r.tx.commit_transaction(length,{},nullptr));
        complete(out,actuator,expected,false); out.total_step_ms=elapsed(start); return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
host::Status Session::step_recorded_replay(std::span<const abi::TokenId> tokens,clock::IActuator& actuator,StepTelemetry& out) {
    try {
        auto& r=*runtime_.impl_; const auto start=Time::now();
        motor::DecodedAction decoded; check(motor::decode(tokens,r.lexicon,decoded)); require(!decoded.is_thought_escape,"replay requires a complete action");
        require(tokens.size()<r.tape.capacity,"recorded action exceeds tape");
        if (mode_==SessionMode::StatelessWindow) r.reset_window();
        const auto length=unsigned(tokens.size());
        require(length+1<=r.tape.capacity-r.tx.canonical_frontier().tape_pos,"persistent tape full; start an explicit new window");
        out={}; out.step_id=++step_id_; out.action_tokens.assign(tokens.begin(),tokens.end());
        for (auto token:tokens) out.action_wire+=r.lexicon.text(token);
        auto stage=Time::now(); out.frame_id=capture(r.recorded_frame,false); out.capture_preprocess_ms=elapsed(stage);
        r.recorded_state=true;
        check(r.tx.begin_transaction(nullptr)); const auto base=r.tx.current_transaction().base_tape_pos;
        out.action=decoded.packet; out.action.transaction_id=r.tx.current_transaction().transaction_id; out.action.token_begin=base;
        const auto expected=predict(actuator,out.action);
        // Recorded replay deliberately does not claim model-equivalent KV/GDN.
        // Materialize a deterministic recorded marker in shadow hidden and the
        // uncommitted tape suffix; canonical bank bytes remain isolated.
        auto materialize=[&](std::uint32_t n,abi::FrontierView& f,cudaStream_t stream)->host::Status {
            auto status=host::Status::cuda(cudaMemsetAsync(reinterpret_cast<void*>(f.last_hidden),int(out.step_id%127),r.geometry.last_hidden_bytes,stream),"recorded hidden");
            if (!status) return status;
            status=host::Status::cuda(cudaMemsetAsync(r.keys.p+std::size_t(base)*256,int(out.step_id%127),std::size_t(n)*256,stream),"recorded tape suffix");
            if (!status) return status;
            f.tape_pos=base+n; f.rope.temporal=f.rope.height=f.rope.width=f.tape_pos; f.predicted_motor=expected;
            return {};
        };
        const unsigned kind=unsigned(out.step_id%3); const unsigned proposed=length+(kind==2?1:0);
        check(materialize(proposed,r.tx.shadow_frontier(),nullptr)); check(r.tx.propose(proposed));
        const auto accepted=kind==0?0:length; check(r.tx.verify(accepted));
        check(r.tx.commit_transaction(accepted,materialize,nullptr)); check(cudaDeviceSynchronize());
        complete(out,actuator,expected,accepted==0); out.total_step_ms=elapsed(start); return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
}
