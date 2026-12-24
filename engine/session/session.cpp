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
Session::Session(EngineRuntime& runtime,SessionMode mode,bool suffix_burst):runtime_(runtime),mode_(mode),suffix_burst_(suffix_burst) {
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
    try { runtime_.impl_->finish_pipeline(); } catch (...) {}
}
std::uint64_t Session::capture(std::span<const unsigned char> raw,bool preprocess,bool await_commit) {
    auto& r=*runtime_.impl_; retina::FrameLease lease;
    require(raw.size()==1280*720*4,"expected 1280x720 BGRX frame");
    check(r.ring.poll_retirements()); require(r.ring.begin_produce(lease),"FrameRing backpressure");
    std::memcpy(r.shm.slot_ptr(lease.slot_idx),raw.data(),raw.size());
    check(r.ring.publish(lease,1280,720,5120,abi::FrameFormat::BGRX8888,step_id_));
    require(r.ring.acquire_latest(lease),"FrameRing acquire failed");
    try {
        require(!r.pipeline_pending,"previous frame pipeline still active");
        r.pipeline_slot=r.pipeline.slot_for_frame(lease.frame.frame_id);
        if (r.pipeline_used[r.pipeline_slot]) check(r.pipeline.wait_egress_done_on_ingress(r.pipeline_slot));
        const auto ingress=r.pipeline.ingress_stream();
        if (preprocess) {
            check(cudaMemcpyAsync(r.pixels.p,r.shm.slot_ptr(lease.slot_idx),raw.size(),cudaMemcpyHostToDevice,ingress));
            check(retina::preprocess_bf16({r.pixels.p,1280,720,5120,abi::FrameFormat::BGRX8888,{}},r.grid,r.patches.p,r.grid.elements(),ingress));
        }
        check(r.ring.mark_gpu_in_flight(lease.slot_idx,ingress));
        check(r.pipeline.record_frame_ready(r.pipeline_slot));
        check(r.pipeline.wait_frame_ready_on_compute(r.pipeline_slot));
        r.pipeline_pending=true;
        if (!preprocess && !await_commit) r.finish_pipeline();
    } catch (...) { (void)cudaDeviceSynchronize(); (void)r.ring.retire_slot(lease.slot_idx); throw; }
    return lease.frame.frame_id;
}
void Session::complete(StepTelemetry& out,clock::IActuator& actuator,const abi::MotorState& expected,bool aborted) {
    auto& r=*runtime_.impl_; auto start=Time::now();
    r.finish_pipeline();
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
        const auto compute=r.pipeline.compute_stream();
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
        r.staged=0;
        auto mark=[&](unsigned i) { check(cudaEventRecord(r.stages[i].get(),compute)); };
        check(cudaEventRecord(r.stages[0].get(),r.pipeline.ingress_stream()));
        out.frame_id=capture(raw,true);
        mark(1);
        const auto base=r.tx.canonical_frontier().tape_pos;
        const auto origin=std::int32_t(base+r.tx.canonical_frontier().rope.position_delta);
        abi::VisualTokenPlan visual{}; abi::PositionPlan vp{};
        check(r.vit.forward(r.patches.p,r.visual_hidden.p,compute));
        check(r.merger.forward(r.visual_hidden.p,r.visual_embedding.p,visual,vp,out.frame_id,origin+int(begin),compute));
        mark(2);
        check(cudaMemcpyAsync(r.ids.p,prompt.data(),prompt.size_bytes(),cudaMemcpyHostToDevice,compute));
        check(cortex::trunk::embedding_lookup_bf16(r.checkpoint.weights().embedding,r.ids.p,r.embedding.p,int(prompt.size()),compute));
        check(cudaMemcpyAsync(r.embedding.p+std::size_t(begin)*4096,r.visual_embedding.p,880ull*4096*2,cudaMemcpyDeviceToDevice,compute));
        for (std::size_t i=0;i<prompt.size();++i) r.host_positions[i]=origin+int(i)-(i>=begin?840:0);
        abi::DeviceAddr visual_positions[]={vp.positions_t,vp.positions_h,vp.positions_w};
        for (unsigned axis=0;axis<3;++axis) {
            check(cudaMemcpyAsync(r.positions[axis].p,r.host_positions.data(),prompt.size()*4,cudaMemcpyHostToDevice,compute));
            check(cudaMemcpyAsync(r.positions[axis].p+begin,reinterpret_cast<void*>(visual_positions[axis]),880*4,cudaMemcpyDeviceToDevice,compute));
        }
        check(r.tx.begin_transaction(compute));
        check(r.trunk.forward(nullptr,r.embedding.p,int(prompt.size()),
            {addr(r.positions[0].p),addr(r.positions[1].p),addr(r.positions[2].p),unsigned(prompt.size()),0},r.tape,r.tx.shadow_frontier(),r.output.p,compute));
        r.tx.shadow_frontier().rope.position_delta-=840;
        mark(3);
        motor::MotorGrammar grammar(r.lexicon);
        auto append=[&](abi::TokenId token) {
            require(grammar.is_legal(token),"invalid model readout");
            check(grammar.advance(token)); out.action_tokens.push_back(token); out.action_wire+=r.lexicon.text(token);
        };
        for (unsigned iteration=0;iteration<128 && !grammar.is_complete();++iteration) {
            require(out.action_tokens.size()<128,"action token capacity exhausted");
            abi::TokenId candidates[8]{}; std::uint32_t masks[8*16]{};
            const auto length=(suffix_burst_ && r.proposal)?r.proposal->propose(out.action_tokens,grammar,
                std::min<unsigned>(8,128-unsigned(out.action_tokens.size())),candidates):0;
            if (length>=2) {
                auto draft_grammar=grammar;
                for (unsigned i=0;i<length;++i) { draft_grammar.legal_mask(masks+i*16); check(draft_grammar.advance(candidates[i])); }
                auto& committed=r.tx.shadow_frontier();
                auto draft=committed;
                draft.recurrent=addr(r.burst_bank.p);
                draft.convolution=draft.recurrent+r.geometry.recurrent_bytes;
                draft.last_hidden=draft.convolution+r.geometry.conv_bytes;
                // The enclosing action remains unpublished. A separate preallocated
                // scratch bank isolates rejected GDN/conv state from its shadow.
                check(cudaMemcpyAsync(r.burst_bank.p,reinterpret_cast<void*>(committed.recurrent),
                    r.burst_bank.storage.size(),cudaMemcpyDeviceToDevice,compute));
                r.forward_tokens(std::span(candidates,length),draft); ++out.decode_weight_sweeps; ++out.burst_proposals;
                motor::BurstVerifyResult verified{};
                check(r.verifier.verify(r.head,reinterpret_cast<const __nv_bfloat16*>(committed.last_hidden),
                    r.output.p,candidates,masks,length,length<=2?2:length<=4?4:8,verified,compute));
                require(verified.accepted_len<=length,"invalid accepted prefix");
                if (verified.accepted_len==length) {
                    check(cudaMemcpyAsync(reinterpret_cast<void*>(committed.recurrent),r.burst_bank.p,
                        r.burst_bank.storage.size(),cudaMemcpyDeviceToDevice,compute));
                    committed.tape_pos=draft.tape_pos;
                    for (unsigned i=0;i<length;++i) append(candidates[i]);
                } else {
                    // Replay only the accepted prefix; speculative tape rows beyond
                    // tape_pos remain unreachable and are overwritten on correction.
                    for (unsigned i=0;i<verified.accepted_len;++i) {
                        append(candidates[i]); r.forward_token(candidates[i]); ++out.decode_weight_sweeps;
                    }
                    require(std::isfinite(verified.next_logit),"invalid burst correction");
                    append(verified.next_token); r.forward_token(verified.next_token); ++out.decode_weight_sweeps;
                }
                out.burst_accepted_tokens+=verified.accepted_len;
                continue;
            }
            std::uint32_t legal[16]; grammar.legal_mask(legal);
            if (out.action_tokens.empty()) { const int thought=r.lexicon.local_id(248080); require(thought>=0,"missing thought token"); legal[thought/32]&=~(1u<<(thought%32)); }
            check(cudaMemcpyAsync(r.mask.p,legal,sizeof(legal),cudaMemcpyHostToDevice,compute));
            check(r.head.execute(reinterpret_cast<__nv_bfloat16*>(r.tx.shadow_frontier().last_hidden),1,r.mask.p,r.result.p,nullptr,compute));
            motor::HeadResult result{}; check(cudaMemcpyAsync(&result,r.result.p,sizeof(result),cudaMemcpyDeviceToHost,compute));
            check(cudaStreamSynchronize(compute)); require(std::isfinite(result.best_logit),"invalid model readout");
            append(result.token_id); r.forward_token(result.token_id); ++out.decode_weight_sweeps;
        }
        mark(4); require(grammar.is_complete(),"incomplete action");
        out.committed_tokens_per_weight_sweep=double(out.action_tokens.size())/double(out.decode_weight_sweeps);
        motor::DecodedAction decoded;
        check(motor::decode(out.action_tokens,r.lexicon,decoded,r.tx.current_transaction().transaction_id,0,base+unsigned(prompt.size())));
        out.action=decoded.packet; const auto expected=predict(actuator,out.action); r.tx.shadow_frontier().predicted_motor=expected;
        const auto length=unsigned(prompt.size()+out.action_tokens.size());
        auto& f=r.tx.shadow_frontier(); f.rope.temporal=f.rope.height=f.rope.width=f.tape_pos+f.rope.position_delta;
        check(r.tx.propose(length)); check(r.tx.verify(length)); check(r.tx.commit_transaction(length,{},compute));
        complete(out,actuator,expected,false);
        out.total_step_ms=elapsed(start);
        // Egress already waited for compute, including the final token.
        auto ms=[&](int a,int b) {
            float value{};
            check(cudaEventElapsedTime(&value,r.stages[a].get(),r.stages[b].get()));
            return double(value);
        };
        out.capture_preprocess_ms=ms(0,1);
        out.vision_ms=ms(1,2);
        out.prefill_ms=ms(2,3);
        out.decode_ms=ms(3,4);
        out.gpu_step_ms=ms(0,4);
        return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
host::Status Session::step_recorded_replay(std::span<const abi::TokenId> tokens,clock::IActuator& actuator,StepTelemetry& out) {
    try {
        auto& r=*runtime_.impl_; const auto start=Time::now();
        const auto compute=r.pipeline.compute_stream();
        motor::DecodedAction decoded; check(motor::decode(tokens,r.lexicon,decoded)); require(!decoded.is_thought_escape,"replay requires a complete action");
        require(tokens.size()<r.tape.capacity,"recorded action exceeds tape");
        if (mode_==SessionMode::StatelessWindow) r.reset_window();
        const auto length=unsigned(tokens.size());
        require(length+1<=r.tape.capacity-r.tx.canonical_frontier().tape_pos,"persistent tape full; start an explicit new window");
        out={}; out.step_id=++step_id_; out.action_tokens.assign(tokens.begin(),tokens.end());
        for (auto token:tokens) out.action_wire+=r.lexicon.text(token);
        auto stage=Time::now(); out.frame_id=capture(r.recorded_frame,false,true); out.capture_preprocess_ms=elapsed(stage);
        r.recorded_state=true;
        check(r.tx.begin_transaction(compute)); const auto base=r.tx.current_transaction().base_tape_pos;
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
        check(materialize(proposed,r.tx.shadow_frontier(),compute)); check(r.tx.propose(proposed));
        const auto accepted=kind==0?0:length; check(r.tx.verify(accepted));
        check(r.tx.commit_transaction(accepted,materialize,compute));
        complete(out,actuator,expected,accepted==0); out.total_step_ms=elapsed(start); return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
}
