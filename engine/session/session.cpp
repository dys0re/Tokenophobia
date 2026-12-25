#include "engine/session/session.hpp"
#include "engine/bootstrap/runtime_internal.hpp"
#include "engine/session/utf8.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace tp::engine {
using namespace detail;
namespace {
constexpr abi::TokenId action_start=248077, action_end=248078, thought_start=248080, thought_end=248081, im_end=248046;
constexpr abi::TokenId image_pad=248056, vision_start=248053, vision_end=248054;
constexpr unsigned image_rows=880, image_width=40, hidden=4096;
host::Status validate_gdn(const cortex::gdn::GdnTelemetryMetrics& metrics) {
    for (const auto value:{metrics.state_l2,metrics.state_rms,metrics.delta_l2,
            metrics.rel_delta,metrics.cosine,metrics.max_abs}) {
        if (!std::isfinite(value)) return {host::StatusCode::kInvalidState,"nonfinite GDN telemetry"};
    }
    return {};
}
host::Status shadow_pending() { return {host::StatusCode::kInvalidState,"shadow transaction is pending"}; }
std::uint64_t hash_frame_bytes(FrameBytes frame) {
    constexpr std::uint64_t prime=1099511628211ull, basis=14695981039346656037ull;
    std::uint64_t hash[4]{basis,basis,basis,basis};
    // Fixed-size BGRX frames contain a whole number of these groups.
    for (std::size_t i=0;i<frame.size();i+=4*sizeof(std::uint64_t)) {
        std::uint64_t words[4];
        std::memcpy(words,frame.data()+i,sizeof(words));
        for (unsigned j=0;j<4;++j) hash[j]=(hash[j]^words[j])*prime;
    }
    auto result=basis;
    for (auto lane:hash) result=(result^lane)*prime;
    return result;
}
ActionHistory make_action_history(std::span<const abi::TokenId> tokens, bool complete) {
    ActionHistory history{};
    if (complete && tokens.size()<=history.ids.size()) {
        std::copy(tokens.begin(),tokens.end(),history.ids.begin());
        history.length=static_cast<std::uint32_t>(tokens.size());
        history.valid=true;
    }
    return history;
}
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
Session::~Session() {
    auto& r=*runtime_.impl_;
    try {
        if (pending_async_tail_) (void)drain_async_tail();
        const auto phase=r.tx.current_transaction().phase;
        if (phase!=abi::TransactionPhase::Empty && phase!=abi::TransactionPhase::Committed &&
            phase!=abi::TransactionPhase::Aborted) recover();
    } catch (...) { recover(); }
    r.session_active=false;
}
abi::Epoch Session::epoch() const { return runtime_.impl_->tx.canonical_frontier().epoch+pending_async_tail_; }
std::size_t Session::receipt_count() const { return runtime_.impl_->receipts.retained_count(); }
void Session::publish_action(const ActionHistory& history) {
    committed_action_=history;
    action_history_current_=true;
}
void Session::clear_async_tail() {
    pending_action_={};
    pending_async_tail_=false;
    pending_tail_launched_=false;
    pending_tail_len_=0;
    pending_tail_token_=0;
}
host::Status Session::check_tail_health() const {
    if (runtime_.impl_->tail_poisoned)
        return {host::StatusCode::kInvalidState,"session invalidated by failed async tail; reset required"};
    return {};
}
host::Status Session::fail_async_tail(const std::exception& e) {
    runtime_.impl_->tail_poisoned=true;
    recover();
    return {host::StatusCode::kInvalidState,e.what()};
}
host::Status Session::launch_async_tail() {
    if (auto status=check_tail_health(); !status) return status;
    if (!pending_async_tail_ || pending_tail_launched_) return {};
    try {
        auto& r=*runtime_.impl_;
        r.forward_token(pending_tail_token_);
        auto& frontier=r.tx.shadow_frontier();
        check(r.measure_gdn(frontier,&r.tx.canonical_frontier()));
        frontier.rope.temporal=frontier.rope.height=frontier.rope.width=frontier.tape_pos+frontier.rope.position_delta;
        pending_tail_launched_=true;
        return {};
    } catch (const std::exception& e) { return fail_async_tail(e); }
}
host::Status Session::drain_async_tail() {
    if (!pending_async_tail_) return check_tail_health();
    auto status=launch_async_tail();
    if (!status) return status;
    try {
        auto& r=*runtime_.impl_;
        const auto compute=r.pipeline.compute_stream();
        if (r.pipeline_pending) r.finish_pipeline();
        else check(cudaStreamSynchronize(compute));
        r.staged=0;
        check(validate_gdn(r.gdn_metrics(true)));
        require(r.tx.shadow_frontier().tape_pos==r.tx.current_transaction().base_tape_pos+pending_tail_len_,
            "async tail frontier length mismatch");
        check(r.tx.propose(pending_tail_len_));
        check(r.tx.verify(pending_tail_len_));
        check(r.tx.commit_transaction(pending_tail_len_,{},compute));
        publish_action(pending_action_);
        clear_async_tail();
        return {};
    } catch (const std::exception& e) { return fail_async_tail(e); }
}
void Session::recover() noexcept {
    clear_async_tail();
    auto& tx=runtime_.impl_->tx; auto p=tx.current_transaction().phase;
    if (p==abi::TransactionPhase::Open || p==abi::TransactionPhase::Proposed || p==abi::TransactionPhase::Verified || p==abi::TransactionPhase::Committing)
        (void)tx.abort_transaction();
    pending_shadow_commit_=false;
    pending_shadow_len_=0;
    (void)cudaDeviceSynchronize();
    runtime_.impl_->staged=0;
    try { runtime_.impl_->finish_pipeline(); } catch (...) {}
}
std::uint64_t Session::capture(std::span<const unsigned char> raw,bool preprocess,bool await_commit) {
    auto& r=*runtime_.impl_; retina::FrameLease lease;
    require(raw.size()==r.frame_bytes,"expected 1280x720 BGRX frame");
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
host::Status Session::reset() {
    try {
        if (pending_async_tail_) recover();
        auto& r=*runtime_.impl_;
        if (has_pending_shadow()) check(r.tx.abort_transaction());
        pending_shadow_commit_=false;
        pending_shadow_len_=0;
        r.reset_window();
        committed_action_=pending_action_=anchor_action_={};
        action_history_current_=false;
        r.vision_cache={};
        check(cudaStreamSynchronize(r.pipeline.compute_stream()));
        r.tail_poisoned=false;
        return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
host::Status Session::step_multimodal(FrameBytes raw,std::span<const abi::TokenId> prompt,
    std::uint32_t begin,clock::IActuator& actuator,StepTelemetry& out) {
    return step_inference(mode_,std::span(&raw,1),prompt,std::span(&begin,1),false,suffix_burst_,128,&actuator,out);
}
host::Status Session::step_serve(SessionMode mode,std::span<const FrameBytes> frames,
    std::span<const abi::TokenId> prompt,std::span<const std::uint32_t> begins,
    bool allow_thought,bool burst,std::uint32_t max_tokens,StepTelemetry& out) {
    return step_inference(mode,frames,prompt,begins,allow_thought,burst,max_tokens,nullptr,out);
}
host::Status Session::step_serve_shadow(SessionMode mode,std::span<const FrameBytes> frames,
    std::span<const abi::TokenId> prompt,std::span<const std::uint32_t> begins,
    bool allow_thought,bool burst,std::uint32_t max_tokens,StepTelemetry& out) {
    if (auto status=check_tail_health(); !status) return status;
    if (has_pending_shadow()) return shadow_pending();
    if (mode!=SessionMode::PersistentTape)
        return {host::StatusCode::kInvalidArgument,"step_shadow requires persistent mode"};
    return step_inference(mode,frames,prompt,begins,allow_thought,burst,max_tokens,nullptr,out,false);
}
void Session::canonical_position(abi::Epoch& epoch,std::uint32_t& tape_pos) const {
    const auto& frontier=runtime_.impl_->tx.canonical_frontier();
    epoch=frontier.epoch;
    tape_pos=frontier.tape_pos;
}
host::Status Session::finish_shadow(bool commit,abi::Transaction& tx,abi::Epoch& epoch,std::uint32_t& tape_pos) {
    if (auto status=check_tail_health(); !status) return status;
    if (!has_pending_shadow()) return {host::StatusCode::kInvalidState,"no pending shadow transaction"};
    auto& r=*runtime_.impl_;
    auto status=commit?r.tx.commit_transaction(pending_shadow_len_,{},r.pipeline.compute_stream()):
        r.tx.abort_transaction();
    if (!status) return status;
    if (commit) publish_action(pending_action_);
    pending_action_={};
    pending_shadow_commit_=false;
    pending_shadow_len_=0;
    tx=r.tx.current_transaction();
    canonical_position(epoch,tape_pos);
    return {};
}
host::Status Session::commit_shadow(abi::Transaction& tx,abi::Epoch& epoch,std::uint32_t& tape_pos) {
    return finish_shadow(true,tx,epoch,tape_pos);
}
host::Status Session::abort_shadow(abi::Transaction& tx,abi::Epoch& epoch,std::uint32_t& tape_pos) {
    return finish_shadow(false,tx,epoch,tape_pos);
}
host::Status Session::checkpoint_anchor(abi::Epoch& epoch,std::uint32_t& tape_pos) {
    if (auto status=drain_async_tail(); !status) return status;
    auto& r=*runtime_.impl_;
    const auto stream=r.pipeline.compute_stream();
    auto status=r.tx.checkpoint_anchor(stream);
    if (!status) return status;
    status=host::Status::cuda(cudaStreamSynchronize(stream),"synchronize anchor checkpoint");
    if (!status) {
        r.tx.clear_anchor();
        return status;
    }
    r.anchor_recorded_state=r.recorded_state;
    anchor_action_=action_history_current_?committed_action_:ActionHistory{};
    canonical_position(epoch,tape_pos);
    return {};
}
host::Status Session::rollback_anchor(abi::Epoch& epoch,std::uint32_t& tape_pos) {
    if (auto status=drain_async_tail(); !status) return status;
    auto& r=*runtime_.impl_;
    const auto status=r.tx.rollback_anchor(r.pipeline.compute_stream());
    if (!status) return status;
    r.recorded_state=r.anchor_recorded_state;
    publish_action(anchor_action_);
    pending_action_={};
    canonical_position(epoch,tape_pos);
    return {};
}
host::Status Session::attenuate_gdn(float rho,double& state_l2) {
    if (auto status=drain_async_tail(); !status) return status;
    auto& r=*runtime_.impl_;
    const auto stream=r.pipeline.compute_stream();
    auto status=r.tx.apply_canonical_recurrent([rho](float* state,std::size_t count,cudaStream_t compute) {
        return cortex::gdn::scale_gdn_state_async(state,count,rho,compute);
    },stream);
    if (!status) return status;
    status=r.measure_gdn(r.tx.canonical_frontier(),nullptr);
    if (!status) return status;
    status=host::Status::cuda(cudaStreamSynchronize(stream),"synchronize GDN attenuation");
    if (!status) return status;
    const auto gdn=r.gdn_metrics(false);
    status=validate_gdn(gdn);
    if (!status) return status;
    state_l2=gdn.state_l2;
    return {};
}
host::Status Session::step_inference(SessionMode mode,std::span<const FrameBytes> frames,
    std::span<const abi::TokenId> prompt,std::span<const std::uint32_t> begins,
    bool allow_thought,bool burst,std::uint32_t max_tokens,clock::IActuator* actuator,StepTelemetry& out,
    bool commit_on_finish) {
    if (auto status=drain_async_tail(); !status) return status;
    if (has_pending_shadow()) return shadow_pending();
    std::array<std::vector<std::int32_t>,3> coordinates;
    try {
        auto& r=*runtime_.impl_; const auto start=Time::now();
        const auto compute=r.pipeline.compute_stream();
        require(!r.config.recorded_replay_only && (frames.empty() || r.config.enable_vision),"model inference unavailable");
        require(!prompt.empty(),"prompt must not be empty");
        require(frames.size()<=r.max_frames && begins.size()==frames.size(),"frame and image span count mismatch");
        require(max_tokens>0,"max_tokens must be positive");
        const auto base=mode==SessionMode::StatelessWindow?0u:r.tx.canonical_frontier().tape_pos;
        const auto room=r.tape.capacity-base;
        require(prompt.size()<=room && max_tokens<=room-prompt.size(),"tape capacity exhausted");
        for (std::size_t i=0;i<frames.size();++i) {
            const std::size_t begin=begins[i], end=begin+image_rows;
            require(frames[i].size()==r.frame_bytes,"expected 1280x720 BGRX frame");
            require(end<=prompt.size() && (!i || begin>=std::size_t(begins[i-1])+image_rows),"image span bounds or ordering");
            if (actuator) require(begin>0 && end<prompt.size() && prompt[begin-1]==vision_start &&
                prompt[end]==vision_end,"image delimiters");
            require(std::all_of(prompt.begin()+begin,prompt.begin()+end,[](auto id){return id==image_pad;}),
                "image span must contain exactly 880 placeholders");
        }
        require(std::size_t(std::count(prompt.begin(),prompt.end(),image_pad))==frames.size()*image_rows,
            "unmapped image placeholders");
        for (auto id:prompt) require(id<motor::MotorLexicon::vocab,"prompt token range");
        if (mode==SessionMode::StatelessWindow) {
            action_history_current_=false;
            r.reset_window();
        }
        require(!r.recorded_state,"recorded replay state cannot feed model inference; reset the window");
        allow_thought=allow_thought && r.config.enable_thought_escape;
        out={}; out.step_id=++step_id_; out.token_ids.reserve(max_tokens);
        out.action_tokens.reserve(std::min(max_tokens,128u));
        if (actuator) std::copy(frames.front().begin(),frames.front().end(),r.recorded_frame.begin());
        r.staged=0;
        auto mark=[&](unsigned i) { check(cudaEventRecord(r.stages[i].get(),compute)); };
        mark(0);
        check(r.tx.begin_transaction(compute));
        auto& frontier=r.tx.shadow_frontier();
        auto logical=frontier.tape_pos+frontier.rope.position_delta;
        auto image_base=logical;
        for (auto& axis:coordinates) axis.resize(prompt.size());
        std::array<bool,EngineRuntime::Impl::max_frames> captured{};
        // With no cursor overlay, the visual embedding depends only on the frame bytes.
        auto& cache=r.vision_cache;
        auto cache_key=[&](auto slot) { return r.vision_cache_frames.data()+(slot-cache.begin())*r.frame_bytes; };
        auto cache_embedding=[&](auto slot) {
            return r.vision_cache_embeddings.p+(slot-cache.begin())*r.visual_embedding_elements;
        };
        std::size_t frame=0;
        for (std::size_t offset=0;offset<prompt.size();) {
            const auto count=std::min<std::size_t>(r.config.max_prompt_tokens,prompt.size()-offset);
            const auto end=offset+count;
            const auto slice=prompt.subspan(offset,count);
            bool embedded=false;
            auto embed=[&] {
                check(cudaMemcpyAsync(r.ids.p,slice.data(),slice.size_bytes(),cudaMemcpyHostToDevice,compute));
                check(cortex::trunk::embedding_lookup_bf16(r.checkpoint.weights().embedding,r.ids.p,r.embedding.p,int(count),compute));
                embedded=true;
            };
            for (std::size_t i=offset;i<end;) {
                const auto next=frame<begins.size()?std::size_t(begins[frame]):prompt.size();
                if (i<next) {
                    for (;i<std::min(next,end);++i,++logical)
                        coordinates[0][i]=coordinates[1][i]=coordinates[2][i]=int(logical);
                    continue;
                }
                const auto stop=std::min(end,next+image_rows);
                if (i==next) {
                    image_base=logical;
                    const auto raw=frames[frame];
                    auto slot=cache.end();
                    const auto hash=hash_frame_bytes(raw);
                    for (auto entry=cache.begin();entry!=cache.end();++entry) {
                        // Verify the bytes so even a hash collision cannot change inference.
                        if (entry->valid && entry->hash==hash &&
                            std::memcmp(cache_key(entry),raw.data(),raw.size())==0) {
                            slot=entry;
                            break;
                        }
                    }
                    const bool hit=slot!=cache.end();
                    auto& events=r.frame_stages[frame];
                    // Actuator receipts still need a fresh source frame ID.
                    if (!hit || actuator) {
                        // Finish prior compute before ingress reuses pixel and patch buffers.
                        if (r.pipeline_pending) r.finish_pipeline();
                        else if (offset || embedded) check(cudaStreamSynchronize(compute));
                        check(cudaEventRecord(events[0].get(),r.pipeline.ingress_stream()));
                        out.frame_id=capture(raw,!hit,true);
                        captured[frame]=true;
                    }
                    check(cudaEventRecord(events[1].get(),compute));
                    if (hit) {
                        ++out.vision_cache_hits;
                        slot->last_used=++r.vision_cache_clock;
                        check(cudaMemcpyAsync(r.visual_embedding.p,cache_embedding(slot),
                            r.visual_embedding.storage.size(),cudaMemcpyDeviceToDevice,compute));
                    } else {
                        abi::VisualTokenPlan visual{}; abi::PositionPlan positions{};
                        check(r.vit.forward(r.patches.p,r.visual_hidden.p,compute));
                        check(r.merger.forward(r.visual_hidden.p,r.visual_embedding.p,visual,positions,
                            out.frame_id,int(image_base),compute));
                        ++out.vision_cache_misses;
                        slot=std::min_element(cache.begin(),cache.end(),
                            [](const auto& a,const auto& b) { return a.last_used<b.last_used; });
                        check(cudaMemcpyAsync(cache_embedding(slot),r.visual_embedding.p,
                            r.visual_embedding.storage.size(),cudaMemcpyDeviceToDevice,compute));
                        std::memcpy(cache_key(slot),raw.data(),raw.size());
                        *slot={hash,++r.vision_cache_clock,true};
                    }
                    check(cudaEventRecord(events[2].get(),compute));
                }
                if (!embedded) embed();
                check(cudaMemcpyAsync(r.embedding.p+(i-offset)*hidden,r.visual_embedding.p+(i-next)*hidden,
                    (stop-i)*hidden*sizeof(__nv_bfloat16),cudaMemcpyDeviceToDevice,compute));
                for (;i<stop;++i) {
                    coordinates[0][i]=int(image_base);
                    coordinates[1][i]=int(image_base+(i-next)/image_width);
                    coordinates[2][i]=int(image_base+(i-next)%image_width);
                }
                // The largest position reached in a partial visual span
                // comes from width, up to base+39. Keep the base across chunks.
                logical=image_base+int(std::min<std::size_t>(i-next,image_width));
                if (i==next+image_rows) ++frame;
            }
            if (!embedded) embed();
            for (unsigned axis=0;axis<3;++axis)
                check(cudaMemcpyAsync(r.positions[axis].p,coordinates[axis].data()+offset,
                    count*sizeof(std::int32_t),cudaMemcpyHostToDevice,compute));
            check(r.trunk.forward(nullptr,r.embedding.p,int(count),
                {addr(r.positions[0].p),addr(r.positions[1].p),addr(r.positions[2].p),unsigned(count),0},
                r.tape,frontier,r.output.p,compute,cortex::trunk::OutputRows::Last));
            frontier.rope.position_delta=logical-frontier.tape_pos;
            offset=end;
        }
        mark(1);
        motor::MotorGrammar grammar(r.lexicon);
        auto append=[&](abi::TokenId token) {
            require(grammar.is_legal(token),"invalid model readout");
            check(grammar.advance(token)); out.action_tokens.push_back(token); out.action_wire+=r.lexicon.text(token);
            out.token_ids.push_back(token);
        };
        auto readout=[&](motor::IReadoutHead& head,const std::uint32_t* legal=nullptr,float* logits=nullptr,
                         std::span<float> host_logits={}) {
            if (legal) check(cudaMemcpyAsync(r.mask.p,legal,16*sizeof(*legal),cudaMemcpyHostToDevice,compute));
            check(head.execute(reinterpret_cast<const __nv_bfloat16*>(frontier.last_hidden),1,
                legal?r.mask.p:nullptr,r.result.p,logits,compute));
            motor::HeadResult result{};
            check(cudaMemcpyAsync(&result,r.result.p,sizeof(result),cudaMemcpyDeviceToHost,compute));
            if (!host_logits.empty())
                check(cudaMemcpyAsync(host_logits.data(),logits,host_logits.size_bytes(),cudaMemcpyDeviceToHost,compute));
            check(cudaStreamSynchronize(compute)); r.staged=0;
            require(std::isfinite(result.best_logit) && result.token_id<motor::MotorLexicon::vocab,"invalid model readout");
            return result.token_id;
        };
        auto forward=[&](abi::TokenId token) { r.forward_token(token); ++out.decode_weight_sweeps; };
        auto set_mask=[&](std::uint32_t* legal,abi::TokenId token) {
            const auto id=r.lexicon.local_id(token);
            require(id>=0,"missing arbitration token");
            legal[id/32]|=1u<<(id%32);
            return id;
        };
        std::uint32_t first_mask[16]{};
        const auto action_local=set_mask(first_mask,action_start);
        const auto thought_local=set_mask(first_mask,thought_start);
        std::array<float,motor::MotorLexicon::count> first_logits;
        auto first=readout(r.head,first_mask,r.compact_logits.p,first_logits);
        out.action_start_logit=first_logits[action_local];
        out.thought_start_logit=first_logits[thought_local];
        require(std::isfinite(out.action_start_logit) && std::isfinite(out.thought_start_logit),"invalid arbitration logits");
        out.margin_action_minus_thought=out.action_start_logit-out.thought_start_logit;
        // Score both starts for telemetry even when only the action may be emitted.
        if (!allow_thought) first=action_start;
        if (first==thought_start) {
            out.thought_escape=true;
            r.full_head.set_compact_restricted(false);
            auto token=first;
            do {
                out.token_ids.push_back(token); forward(token);
                if (token==thought_end || token==im_end || out.token_ids.size()==max_tokens) break;
                token=readout(r.full_head);
            } while (true);
            first=im_end;
            if (token==thought_end && out.token_ids.size()<max_tokens) {
                if (r.full_logits.p) {
                    // The compact lexicon may omit im_end. Compare the two
                    // actual full-head logits from the same hidden state.
                    (void)readout(r.full_head,nullptr,r.full_logits.p);
                    float action_score{}, end_score{};
                    check(cudaMemcpyAsync(&action_score,r.full_logits.p+action_start,sizeof(float),cudaMemcpyDeviceToHost,compute));
                    check(cudaMemcpyAsync(&end_score,r.full_logits.p+im_end,sizeof(float),cudaMemcpyDeviceToHost,compute));
                    check(cudaStreamSynchronize(compute));
                    require(std::isfinite(action_score) && std::isfinite(end_score),"invalid arbitration logits");
                    if (action_score>end_score) first=action_start;
                } else {
                    std::uint32_t legal[16]{};
                    set_mask(legal,action_start); set_mask(legal,im_end);
                    first=readout(r.head,legal);
                }
                if (first==im_end) { out.token_ids.push_back(first); forward(first); }
            }
        }
        if (first==action_start) { append(first); forward(first); }
        const bool async_tail_eligible=commit_on_finish && !actuator &&
            mode==SessionMode::PersistentTape && !out.thought_escape;
        bool defer_tail=false;
        auto append_readout=[&](abi::TokenId token) {
            append(token);
            defer_tail=async_tail_eligible && grammar.is_complete() && out.token_ids.size()>=2;
            if (defer_tail) ++out.decode_weight_sweeps; // Include the scheduled final sweep.
            else forward(token);
        };
        const bool action_aware=r.config.burst_policy==BurstPolicy::ActionAware;
        const auto previous_action=action_aware && burst && mode==SessionMode::PersistentTape && action_history_current_ &&
            committed_action_.valid?std::span<const abi::TokenId>(committed_action_.ids.data(),committed_action_.length):
            std::span<const abi::TokenId>{};
        std::optional<abi::TokenId> correction;
        while (!out.action_tokens.empty() && out.token_ids.size()<max_tokens && !grammar.is_complete()) {
            abi::TokenId tok0;
            if (correction) {
                tok0=*correction;
                correction.reset();
            } else {
                std::uint32_t legal[16];
                grammar.legal_mask(legal);
                tok0=readout(r.head,legal);
            }

            abi::TokenId candidates[8]{};
            const auto cap=std::min<unsigned>(8,max_tokens-unsigned(out.token_ids.size()));
            unsigned length=0;
            auto draft_family=motor::DraftFamily::None;
            if (burst && r.proposal && cap>=2) {
                if (action_aware && !out.thought_escape && tok0!=action_end) {
                    auto after_first=grammar;
                    check(after_first.advance(tok0));
                    const auto proposal=motor::propose_after_known_first(r.lexicon,out.action_tokens,
                        previous_action,tok0,after_first,cap,candidates);
                    if (proposal.length>=2) {
                        ++out.burst_prechecks;
                        const bool ends_with_action_end=candidates[proposal.length-1]==action_end;
                        if (motor::is_burst_profitable(proposal.family,proposal.length,ends_with_action_end,
                                async_tail_eligible)) {
                            length=proposal.length;
                            draft_family=proposal.family;
                        } else ++out.burst_cost_skips;
                    }
                } else if (!action_aware) {
                    length=r.proposal->propose(out.action_tokens,grammar,cap,candidates);
                    if (length>=2) {
                        ++out.burst_prechecks;
                        if (tok0!=candidates[0]) {
                            ++out.burst_precheck_rejects;
                            length=0;
                        }
                    }
                }
            }
            if (length<2) {
                append_readout(tok0);
                continue;
            }

            std::uint32_t masks[8*16]{};
            auto draft_grammar=grammar;
            check(draft_grammar.advance(tok0));
            for (unsigned i=1;i<length;++i) {
                draft_grammar.legal_mask(masks+i*16);
                check(draft_grammar.advance(candidates[i]));
            }
            auto& committed=r.tx.shadow_frontier();
            auto draft=committed;
            draft.recurrent=addr(r.burst_bank.p);
            draft.convolution=draft.recurrent+r.geometry.recurrent_bytes;
            draft.last_hidden=draft.convolution+r.geometry.conv_bytes;
            // Keep speculative GDN/conv state isolated until the batch is accepted.
            check(cudaMemcpyAsync(r.burst_bank.p,reinterpret_cast<void*>(committed.recurrent),
                r.burst_bank.storage.size(),cudaMemcpyDeviceToDevice,compute));
            require(candidates[0]==tok0,"draft lost known first token");
            r.forward_tokens(std::span(candidates,length),draft);
            ++out.decode_weight_sweeps;
            ++out.burst_proposals;
            if (draft_family==motor::DraftFamily::PreviousAction) ++out.burst_previous_action_proposals;
            motor::BurstVerifyResult verified{};
            check(r.verifier.verify_known_first(r.head,r.output.p,candidates,masks,length,verified,compute));
            r.staged=0;
            require(verified.accepted_len>=1 && verified.accepted_len<=length,"invalid accepted prefix");
            for (unsigned i=0;i<verified.accepted_len;++i) append(candidates[i]);
            out.burst_accepted_tokens+=verified.accepted_len;
            if (verified.accepted_len==length) {
                ++out.burst_full_accepts;
                check(cudaMemcpyAsync(reinterpret_cast<void*>(committed.recurrent),r.burst_bank.p,
                    r.burst_bank.storage.size(),cudaMemcpyDeviceToDevice,compute));
                committed.tape_pos=draft.tape_pos;
            } else {
                ++out.burst_partial_accepts;
                if (verified.accepted_len==1) ++out.burst_j1_rejects;
                // Replay the accepted prefix before reading the correction from
                // its actual frontier. Speculative tape rows remain unreachable.
                r.forward_tokens(std::span(candidates,verified.accepted_len),committed);
                ++out.decode_weight_sweeps;
                ++out.burst_replay_sweeps;
                std::uint32_t legal[16];
                grammar.legal_mask(legal);
                const auto token=readout(r.head,legal);
                if (token!=verified.next_token) ++out.burst_correction_overrides;
                if (action_aware) correction=token;
                else append_readout(token);
            }
        }
        mark(2);
        // Deferred responses report the shadow state immediately before the final token.
        check(r.measure_gdn(frontier,&r.tx.canonical_frontier()));
        if (actuator) require(grammar.is_complete(),"incomplete action");
        out.committed_tokens_per_weight_sweep=double(out.token_ids.size())/double(out.decode_weight_sweeps);
        if (grammar.is_complete()) {
            motor::DecodedAction decoded;
            const auto action_begin=base+unsigned(prompt.size()+out.token_ids.size()-out.action_tokens.size());
            check(motor::decode(out.action_tokens,r.lexicon,decoded,r.tx.current_transaction().transaction_id,0,action_begin));
            out.action=decoded.packet;
        }
        abi::MotorState expected{};
        if (actuator) {
            expected=predict(*actuator,out.action);
            frontier.predicted_motor=expected;
        }
        if (out.thought_escape) {
            std::string bytes;
            for (auto token:out.token_ids) {
                const auto& piece=r.token_bytes[token];
                bytes+=piece.empty()?"\xef\xbf\xbd":piece;
            }
            out.raw_text=clean_utf8(bytes);
        } else {
            out.raw_text=clean_utf8(out.action_wire);
        }
        const auto length=unsigned(prompt.size()+out.token_ids.size());
        require(frontier.tape_pos==base+length-unsigned(defer_tail),"frontier length mismatch");
        if (!defer_tail)
            frontier.rope.temporal=frontier.rope.height=frontier.rope.width=frontier.tape_pos+frontier.rope.position_delta;
        auto ms=[](const host::CudaEvent& a,const host::CudaEvent& b) {
            float value{};
            check(cudaEventElapsedTime(&value,a.get(),b.get()));
            return double(value);
        };
        if (!defer_tail) {
            check(r.tx.propose(length));
            check(r.tx.verify(length));
        }
        if (!defer_tail && !actuator && r.pipeline_pending) r.finish_pipeline();
        else check(cudaStreamSynchronize(compute));
        const auto gdn=r.gdn_metrics(true);
        check(validate_gdn(gdn));
        const bool persistent=mode==SessionMode::PersistentTape;
        const auto history=persistent?make_action_history(out.action_tokens,grammar.is_complete() && !out.thought_escape):
            ActionHistory{};
        if (defer_tail) {
            pending_action_=history;
            out.async_tail=true;
            pending_async_tail_=true;
            pending_tail_token_=out.token_ids.back();
            pending_tail_len_=length;
            pending_tail_launched_=false;
            out.epoch=epoch();
            out.tape_pos=base+length;
            out.transaction=r.tx.current_transaction();
            out.transaction_phase=out.transaction.phase;
        } else if (actuator) {
            check(r.tx.commit_transaction(length,{},compute));
            if (persistent) publish_action(history);
            complete(out,*actuator,expected,false);
        } else {
            if (commit_on_finish) {
                check(r.tx.commit_transaction(length,{},compute));
                if (persistent) publish_action(history);
            } else {
                pending_action_=history;
                pending_shadow_commit_=out.pending_commit=true;
                pending_shadow_len_=length;
            }
            out.transaction=r.tx.current_transaction();
            out.transaction_phase=out.transaction.phase;
            canonical_position(out.epoch,out.tape_pos);
        }
        out.gdn_state_l2=gdn.state_l2;
        out.gdn_state_rms=gdn.state_rms;
        out.gdn_delta_l2=gdn.delta_l2;
        out.gdn_rel_delta=gdn.rel_delta;
        out.gdn_cosine=gdn.cosine;
        out.gdn_max_abs=gdn.max_abs;
        for (std::size_t i=0;i<frames.size();++i) {
            const auto& events=r.frame_stages[i];
            if (captured[i]) out.capture_preprocess_ms+=ms(events[0],events[1]);
            out.vision_ms+=ms(events[1],events[2]);
        }
        out.prefill_ms=std::max(0.0,ms(r.stages[0],r.stages[1])-out.capture_preprocess_ms-out.vision_ms);
        out.decode_ms=ms(r.stages[1],r.stages[2]);
        out.gpu_step_ms=ms(r.stages[0],r.stages[2]);
        out.total_step_ms=elapsed(start);
        return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
host::Status Session::step_recorded_replay(std::span<const abi::TokenId> tokens,clock::IActuator& actuator,StepTelemetry& out) {
    if (auto status=drain_async_tail(); !status) return status;
    if (has_pending_shadow()) return shadow_pending();
    try {
        auto& r=*runtime_.impl_; const auto start=Time::now();
        const auto compute=r.pipeline.compute_stream();
        motor::DecodedAction decoded; check(motor::decode(tokens,r.lexicon,decoded)); require(!decoded.is_thought_escape,"replay requires a complete action");
        require(tokens.size()<r.tape.capacity,"recorded action exceeds tape");
        if (mode_==SessionMode::StatelessWindow) {
            action_history_current_=false;
            r.reset_window();
        }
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
        if (accepted && mode_==SessionMode::PersistentTape) publish_action(make_action_history(tokens,true));
        complete(out,actuator,expected,accepted==0); out.total_step_ms=elapsed(start); return {};
    } catch (const std::exception& e) { recover(); return {host::StatusCode::kInvalidState,e.what()}; }
}
}
