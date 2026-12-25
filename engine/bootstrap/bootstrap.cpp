#include "engine/bootstrap/serve_assets.hpp"
#include "arena/residency/solver.hpp"
#include "core/host/device_probe.hpp"
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <numeric>
#include <string_view>
#include <unistd.h>

namespace tp::engine {
using namespace detail;
namespace {
constexpr std::size_t kFullLmHeadBytes = std::size_t(248320) * 4096 * 2;
constexpr std::size_t kResidentScratchBytes = 64ull * 1024 * 1024;
constexpr std::size_t kSafetyHeadroomBytes = 512ull * 1024 * 1024;
constexpr std::size_t kOverlapHeadroomBytes = 1ull << 30;
void validate_partition_usage(const RuntimeTelemetry& t,const arena::MemoryPlan& plan) {
    const auto& frontier=plan.allocations[static_cast<std::size_t>(abi::PartitionId::FrontierBanks)];
    require(t.frontier_bytes<=frontier.bytes,"frontier allocations exceed FrontierBanks partition");
    if (t.scratch_bytes>plan.profile.workspace_bytes)
        throw std::runtime_error("scratch allocations ("+std::to_string(t.scratch_bytes)+
            " bytes) exceed workspace budget ("+std::to_string(plan.profile.workspace_bytes)+" bytes)");
    require(t.allocated_bytes<=plan.arena_bytes,"module allocations exceed validated MemoryPlan");
}
}
RuntimeTelemetry EngineRuntime::inspect(const EngineConfig& config) {
    RuntimeTelemetry t;
    check(host::probe_device(0,t.device));
    arena::SolverOptions options;
    options.headroom_bytes=config.headroom_bytes;
    options.reserve_anchor_bank=true;
    check(arena::solve_target_profile(t.device,options,t.profile));
    // The checkpoint loader implements CompactOnly; never claim another policy.
    if (config.residency_override)
        require(*config.residency_override==abi::ResidencyPolicy::CompactOnly,"checkpoint loader supports CompactOnly only");
    t.profile.residency=abi::ResidencyPolicy::CompactOnly;
    if (config.tape_capacity) {
        require(config.tape_capacity<=t.profile.max_tape_len,"tape capacity exceeds solved capacity");
        t.profile.max_tape_len=config.tape_capacity;
    }
    arena::MemoryPlan plan; check(arena::build_memory_plan(t.profile,plan));
    check(arena::validate_memory_plan(plan)); t.memory_plan_bytes=plan.arena_bytes;
    t.recorded_replay_only=config.recorded_replay_only;
    return t;
}
void EngineRuntime::Impl::reset_window() {
    recorded_state=false;
    auto meta=tx.canonical_frontier();
    meta.tape_pos=0; meta.rope={}; meta.grammar_state=0;
    for (auto& b:bank_memory) check(cudaMemsetAsync(b.p,0,b.storage.size(),pipeline.compute_stream()));
    check(tx.initialize(geometry,banks[0],banks[1],meta));
    check(tx.initialize_anchor(anchor_storage));
    anchor_recorded_state=false;
}
host::Status EngineRuntime::Impl::measure_gdn(const abi::FrontierView& curr, const abi::FrontierView* prev) {
    return cortex::gdn::compute_gdn_telemetry_async(reinterpret_cast<const float*>(curr.recurrent),
        prev ? reinterpret_cast<const float*>(prev->recurrent) : nullptr, gdn_state_size(), gdn_telemetry_dev.p,
        static_cast<cortex::gdn::GdnTelemetryAccumulator*>(gdn_telemetry_host.data()), pipeline.compute_stream());
}
cortex::gdn::GdnTelemetryMetrics EngineRuntime::Impl::gdn_metrics(bool has_prev) const {
    return cortex::gdn::finalize_gdn_telemetry(
        *static_cast<const cortex::gdn::GdnTelemetryAccumulator*>(gdn_telemetry_host.data()), gdn_state_size(), has_prev);
}
void EngineRuntime::Impl::forward_tokens(std::span<const abi::TokenId> tokens,abi::FrontierView& f) {
    require(!tokens.empty() && tokens.size()<=config.max_prompt_tokens,"forward token capacity");
    const auto stream=pipeline.compute_stream();
    // Keep sources alive until egress, including partial-accept replay.
    require(staged+tokens.size()<=staging_rows,"decode staging exhausted");
    auto src=static_cast<abi::TokenId*>(staging.data())+staged;
    auto pos=reinterpret_cast<std::int32_t*>(src+staging_rows);
    staged+=tokens.size();
    std::copy(tokens.begin(),tokens.end(),src);
    for (std::size_t i=0;i<tokens.size();++i) pos[i]=std::int32_t(f.tape_pos+f.rope.position_delta+i);
    check(cudaMemcpyAsync(ids.p,src,tokens.size_bytes(),cudaMemcpyHostToDevice,stream));
    check(cudaMemcpyAsync(positions[0].p,pos,tokens.size()*4,cudaMemcpyHostToDevice,stream));
    check(trunk.forward(ids.p,nullptr,int(tokens.size()),
        {addr(positions[0].p),addr(positions[0].p),addr(positions[0].p),unsigned(tokens.size()),0},
        tape,f,output.p,stream,cortex::trunk::OutputRows::All));
}
void EngineRuntime::Impl::forward_token(abi::TokenId token) {
    forward_tokens(std::span(&token,1),tx.shadow_frontier());
}
void EngineRuntime::Impl::finish_pipeline() {
    if (!pipeline_pending) return;
    check(pipeline.record_committed(pipeline_slot));
    check(pipeline.wait_committed_on_egress(pipeline_slot));
    // Host actuator dispatch is gated by this egress completion event.
    check(pipeline.record_egress_done(pipeline_slot));
    check(pipeline.synchronize_egress(pipeline_slot));
    pipeline_used[pipeline_slot]=true; pipeline_pending=false;
}
EngineRuntime::EngineRuntime(const EngineConfig& config):impl_(std::make_unique<Impl>()) {
    auto& r=*impl_; r.config=config; r.telemetry=inspect(config); auto& t=r.telemetry;
    require(config.max_prompt_tokens>0 && config.max_prompt_tokens<=std::min(1024u,t.profile.max_tape_len),"invalid prompt capacity");
    require(!config.lexicon_path.empty(),"lexicon path required");
    const auto tokenizer=config.tokenizer_path.empty()?config.model_dir/"tokenizer.json":config.tokenizer_path;
    check(r.lexicon.load(config.lexicon_path.string())); check(r.lexicon.load_tokenizer(tokenizer.string()));
    if (config.enable_thought_escape) {
        require(!config.recorded_replay_only,"thought escape requires model inference");
        r.token_bytes=load_token_bytes(tokenizer);
    }
    t.lexicon_weight_bytes=r.lexicon.weights.size()*2;
    if (!config.recorded_replay_only) {
        require(!config.model_dir.empty(),"model directory required");
        if (config.enable_vision) { r.visual_weights.load(config.model_dir); t.visual_weight_bytes=r.visual_weights.weight_bytes(); }
        r.checkpoint.load(config.model_dir,t.profile.residency); t.language_weight_bytes=r.checkpoint.weight_bytes();
    }
    const auto cap=t.profile.max_tape_len;
    r.keys.allocate(std::size_t(cap)*8192); r.values.allocate(std::size_t(cap)*8192);
    r.key_scales.allocate(std::size_t(cap)*32); r.value_scales.allocate(std::size_t(cap)*32);
    r.tape=cortex::tape::make_tape_view(r.keys.p,r.values.p,r.key_scales.p,r.value_scales.p,cap);
    t.tape_bytes=std::uint64_t(cap)*16512;
    const auto& geometry=r.geometry;
    const auto bank_bytes=geometry.recurrent_bytes+geometry.conv_bytes+geometry.last_hidden_bytes+geometry.router_state_bytes;
    auto allocate_bank=[&](detail::Buffer<unsigned char>& bank) {
        bank.allocate(bank_bytes);
        auto* p=bank.p;
        return clock::FrontierBankStorage{addr(p),addr(p+geometry.recurrent_bytes),
            addr(p+geometry.recurrent_bytes+geometry.conv_bytes),
            geometry.router_state_bytes?addr(p+bank_bytes-geometry.router_state_bytes):0};
    };
    for (unsigned i=0;i<2;++i) r.banks[i]=allocate_bank(r.bank_memory[i]);
    r.anchor_storage=allocate_bank(r.anchor_bank);
    t.frontier_bytes=2*bank_bytes+r.anchor_bank.storage.size();
    r.gdn_telemetry_dev.allocate(1);
    check(r.gdn_telemetry_host.allocate(sizeof(cortex::gdn::GdnTelemetryAccumulator)));
    t.scratch_bytes=r.gdn_telemetry_dev.storage.size();
    static std::atomic<unsigned> serial{0};
    retina::ShmConfig shm; shm.name="/tp_engine_"+std::to_string(getpid())+"_"+std::to_string(serial++);
    shm.slot_count=t.profile.frame_ring_slots; check(r.shm.init(shm)); check(r.ring.init(r.shm));
    t.shm_bytes=r.shm.slot_stride()*r.shm.slot_count();
    check(r.pipeline.initialize(t.profile.frame_ring_slots));
    r.pipeline_used.resize(t.profile.frame_ring_slots,false);
    r.recorded_frame.resize(Impl::frame_bytes); r.host_positions.resize(config.max_prompt_tokens);
    r.reset_window();
    const auto compute=r.pipeline.compute_stream();
    auto warm_prefill=[&](unsigned rows) {
        check(r.trunk.forward(nullptr,r.embedding.p,int(rows),
            {addr(r.positions[0].p),addr(r.positions[1].p),addr(r.positions[2].p),rows,0},
            r.tape,r.tx.shadow_frontier(),r.output.p,compute,cortex::trunk::OutputRows::Last));
    };
    check(r.measure_gdn(r.tx.canonical_frontier(),&r.tx.shadow_frontier()));
    check(r.measure_gdn(r.tx.canonical_frontier(),nullptr));
    check(cortex::gdn::scale_gdn_state_async(reinterpret_cast<float*>(r.tx.shadow_frontier().recurrent),
        r.gdn_state_size(),0.5f,compute));
    if (!config.recorded_replay_only) {
        for (auto& event:r.stages) check(event.create(cudaEventDefault));
        for (auto& frame:r.frame_stages) for (auto& event:frame) check(event.create(cudaEventDefault));
        check(r.staging.allocate(Impl::staging_rows*(sizeof(abi::TokenId)+sizeof(std::int32_t))));
        r.ids.allocate(config.max_prompt_tokens); r.mask.allocate(16); r.result.allocate(1);
        r.compact_logits.allocate(motor::MotorLexicon::count);
        for (auto& p:r.positions) p.allocate(config.max_prompt_tokens);
        r.embedding.allocate(std::size_t(config.max_prompt_tokens)*4096); r.output.allocate(std::size_t(config.max_prompt_tokens)*4096);
        r.trunk.initialize(r.checkpoint.weights(),int(config.max_prompt_tokens),cortex::trunk::fp8_tape_attention);
        check(r.head.initialize(r.lexicon,8));
        if (config.enable_suffix_burst) {
            require(config.max_prompt_tokens>=8,"suffix burst requires at least eight token slots");
            r.burst_bank.allocate(bank_bytes);
            r.proposal=std::make_unique<motor::SuffixProposalSource>(r.lexicon);
            check(r.verifier.initialize(r.lexicon));
        }
        if (config.enable_vision) {
            check(retina::compute_vit_grid(1280,720,r.grid));
            r.pixels.allocate(Impl::frame_bytes); r.patches.allocate(r.grid.elements());
            r.visual_hidden.allocate(3520*1152); r.visual_embedding.allocate(Impl::visual_embedding_elements);
            r.vision_cache_embeddings.allocate(Impl::max_frames*Impl::visual_embedding_elements);
            r.vision_cache_frames.resize(Impl::max_frames*Impl::frame_bytes);
            r.vit.initialize(r.visual_weights.weights()); r.merger.initialize(r.visual_weights.weights());
            check(cudaMemset(r.patches.p,0,r.patches.storage.size()));
            check(r.vit.forward(r.patches.p,r.visual_hidden.p));
            abi::VisualTokenPlan v{}; abi::PositionPlan p{};
            check(r.merger.forward(r.visual_hidden.p,r.visual_embedding.p,v,p));
        }
        check(cudaMemset(r.embedding.p,0,r.embedding.storage.size()));
        for (std::uint32_t i=0;i<config.max_prompt_tokens;++i) r.host_positions[i]=int(i);
        for (auto& p:r.positions) p.upload(r.host_positions.data(),config.max_prompt_tokens);
        // Finish default-stream uploads before switching to nonblocking compute.
        check(cudaStreamSynchronize(nullptr));
        check(r.tx.begin_transaction(compute));
        warm_prefill(config.max_prompt_tokens);
        const auto warm_count=std::min({8u,config.max_prompt_tokens,cap});
        if (warm_count) {
            const std::array<abi::TokenId,8> warm{248079,248079,248079,248079,248079,248079,248079,248078};
            for (unsigned n=1;n<=warm_count;++n) {
                // Cover all decode shapes, including eight-query split attention,
                // even when prefill took most of the configured tape capacity.
                r.tx.shadow_frontier().tape_pos=std::min(config.max_prompt_tokens,cap-n);
                r.forward_tokens(std::span(warm.data(),n),r.tx.shadow_frontier());
            }
        }
        check(r.head.execute(reinterpret_cast<__nv_bfloat16*>(r.tx.shadow_frontier().last_hidden),
            1,nullptr,r.result.p,r.compact_logits.p,compute));
        if (config.enable_suffix_burst) {
            std::array<abi::TokenId,8> candidates{}; candidates.fill(248079);
            std::array<std::uint32_t,8*16> masks{}; masks.fill(~0u);
            motor::BurstVerifyResult verified{};
            for (unsigned n=2;n<=8;++n)
                check(r.verifier.verify_known_first(r.head,r.output.p,candidates.data(),masks.data(),n,verified,compute));
        }
        if (config.enable_thought_escape) {
            if (r.lexicon.local_id(248046)<0) r.full_logits.allocate(motor::MotorLexicon::vocab);
            // Finish the other warmups before measuring the live device budget.
            check(cudaStreamSynchronize(compute));
            std::size_t free_bytes{},total_bytes{};
            check(cudaMemGetInfo(&free_bytes,&total_bytes));
            t.free_bytes_before_full_head=free_bytes;
            const auto* override=std::getenv("TP_FULL_HEAD_POLICY");
            const std::string_view policy=override?override:"auto";
            require(policy=="auto" || policy=="resident" || policy=="compact",
                "TP_FULL_HEAD_POLICY must be auto, resident, or compact");
            const auto resident=policy=="resident" || (policy=="auto" &&
                free_bytes>=kFullLmHeadBytes+kResidentScratchBytes+kSafetyHeadroomBytes);

            load_pinned_head(config.model_dir,r.full_head_weights);
            check(r.full_head.initialize(r.lexicon,static_cast<const __nv_bfloat16*>(r.full_head_weights.data()),
                resident?abi::ResidencyPolicy::FullLmHeadResident:abi::ResidencyPolicy::CompactOnly,1,!resident));
            if (resident) r.full_head_weights={};
            t.full_head_resident=resident;
            check(r.full_head.execute(reinterpret_cast<__nv_bfloat16*>(r.tx.shadow_frontier().last_hidden),
                1,nullptr,r.result.p,r.full_logits.p,compute));
        }
        check(r.tx.abort_transaction()); r.reset_window();
        t.scratch_bytes+=r.trunk.workspace_bytes()+r.vit.workspace_bytes()+r.merger.workspace_bytes()+r.head.gpu_scratch_bytes()+512*4;
        t.scratch_bytes+=r.compact_logits.storage.size()+r.full_head.gpu_scratch_bytes()+r.full_logits.storage.size();
        t.scratch_bytes+=r.ids.storage.size()+r.mask.storage.size()+r.result.storage.size()+r.embedding.storage.size()+r.output.storage.size();
        for (auto& p:r.positions) t.scratch_bytes+=p.storage.size();
        if (config.enable_suffix_burst) {
            t.scratch_bytes+=r.burst_bank.storage.size()+8*4096*2+8*512*4+
                8*sizeof(motor::HeadResult)+8*4+8*16*4+512*4+sizeof(motor::BurstVerifyResult);
        }
        t.scratch_bytes+=r.pixels.storage.size()+r.patches.storage.size()+r.visual_hidden.storage.size()+r.visual_embedding.storage.size();
        t.scratch_bytes+=r.vision_cache_embeddings.storage.size();
    }
    t.allocated_bytes=t.tape_bytes+t.frontier_bytes+(config.recorded_replay_only?0:t.lexicon_weight_bytes)+t.scratch_bytes+r.visual_weights.allocation_bytes()+r.checkpoint.allocation_bytes();
    // Existing module owners allocate their static workspaces at boot; do not
    // allocate a second unused Arena image over those same resident payloads.
    arena::MemoryPlan plan;
    check(arena::build_memory_plan(t.profile,plan));
    validate_partition_usage(t,plan);
    // Budget the optional head in a validated resident plan while keeping the
    // checkpoint loader's compact profile. Fit the partition plan within the
    // device budget after the external reserve. Check physical headroom against
    // cudaMemGetInfo at SEAL because the engine allocates only live payloads.
    if (t.full_head_resident) {
        auto profile=t.profile;
        profile.residency=abi::ResidencyPolicy::FullLmHeadResident;
        const auto budget=profile.vram_budget_bytes-profile.external_reserve;
        std::vector<std::uint64_t> sizes;
        check(arena::partition_sizes(profile,sizes));
        const auto planned=std::accumulate(sizes.begin(),sizes.end(),std::uint64_t{512}*sizes.size());
        if (planned>budget) {
            const auto trim=abi::align_up_u64(planned-budget);
            require(trim<=profile.workspace_bytes-64*256,"resident head exceeds workspace budget");
            profile.workspace_bytes-=trim;
        }
        check(arena::build_memory_plan(profile,plan));
        t.allocated_bytes+=kFullLmHeadBytes;
        validate_partition_usage(t,plan);
        t.memory_plan_bytes=plan.arena_bytes;
        t.profile.workspace_bytes=profile.workspace_bytes;
    }
    check(cudaStreamSynchronize(compute));
    std::size_t free{},total{};
    const auto reserve=config.headroom_bytes?config.headroom_bytes:
        (t.full_head_resident?kSafetyHeadroomBytes:t.device.usable_vram_bytes/100*9);
    // Admit the optional slot against the final partition plan and live device
    // budget, after all required owners (including the resident head) warmed up.
    const auto overlap_reserve=std::max<std::size_t>(reserve,kOverlapHeadroomBytes);
    const auto overlap_budget=std::min(plan.profile.workspace_bytes-t.scratch_bytes,plan.arena_bytes-t.allocated_bytes);
    const auto trunk_bytes=r.trunk.workspace_bytes();
    if (r.trunk.reserve_dequant_overlap(overlap_budget,overlap_reserve)) {
        const auto rows=std::min(896u,config.max_prompt_tokens);
        check(cudaMemcpyAsync(r.positions[0].p,r.host_positions.data(),rows*sizeof(std::int32_t),
            cudaMemcpyHostToDevice,compute));
        // Warm the new stream and both slots before comparing the same prefill
        // on serialized and overlapped paths.
        check(r.tx.begin_transaction(compute));
        warm_prefill(rows);
        check(r.tx.abort_transaction());

        host::CudaEvent begin,end;
        check(begin.create(cudaEventDefault));
        check(end.create(cudaEventDefault));
        auto time_prefill=[&](bool overlap) {
            r.trunk.set_dequant_overlap(overlap);
            check(r.tx.begin_transaction(compute));
            check(cudaEventRecord(begin.get(),compute));
            // The dequant stream can start as soon as forward enqueues work.
            check(cudaEventSynchronize(begin.get()));
            warm_prefill(rows);
            check(cudaEventRecord(end.get(),compute));
            check(cudaEventSynchronize(end.get()));
            float ms{};
            check(cudaEventElapsedTime(&ms,begin.get(),end.get()));
            check(r.tx.abort_transaction());
            return ms;
        };
        // Reverse the trial order on the second pair to balance startup drift.
        const float serialized_first=time_prefill(false);
        const float overlap_first=time_prefill(true);
        const float overlap_second=time_prefill(true);
        const float serialized_second=time_prefill(false);
        const float serialized_ms=(serialized_first+serialized_second)*0.5f;
        const float overlap_ms=(overlap_first+overlap_second)*0.5f;
        r.trunk.set_dequant_overlap(true);
        r.reset_window();
        check(cudaStreamSynchronize(compute));
        check(cudaMemGetInfo(&free,&total));
        if (!(overlap_ms+1.0f<serialized_ms) || free<overlap_reserve) r.trunk.release_dequant_overlap();
        const auto extra=r.trunk.workspace_bytes()-trunk_bytes;
        t.scratch_bytes+=extra;
        t.allocated_bytes+=extra;
        validate_partition_usage(t,plan);
    }
    check(cudaMemGetInfo(&free,&total));
    require(free>=reserve,"boot violates device headroom"); t.free_bytes_at_seal=free; t.sealed=true;
}
EngineRuntime::~EngineRuntime() = default;
const RuntimeTelemetry& EngineRuntime::telemetry() const { return impl_->telemetry; }
}
