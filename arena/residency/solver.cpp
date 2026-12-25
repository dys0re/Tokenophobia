#include "arena/residency/solver.hpp"
#include "arena/layout/memory_plan.hpp"
#include <algorithm>
namespace tp::arena {
host::Status solve_target_profile(const abi::DeviceSpec& spec, const SolverOptions& options, abi::TargetProfile& out) {
    using host::StatusCode;
    if (!spec.usable_vram_bytes || spec.usable_vram_bytes>spec.vram_bytes)
        return {StatusCode::kInvalidArgument,"invalid device memory limits"};
    abi::TargetProfile p{};
    p.vram_budget_bytes=spec.usable_vram_bytes;
    p.external_reserve=options.external_reserve;
    if (options.reserve_anchor_bank) p.reserved|=abi::kAnchorBankProfile;
    p.delta_max_depth=8; p.frame_ring_slots=4;
    std::uint64_t headroom=options.headroom_bytes ? options.headroom_bytes : spec.usable_vram_bytes/100*9;
    if (options.scale_budget_bytes) {
        if (!options.allow_scaled_smoke_plan || options.scale_budget_bytes>spec.usable_vram_bytes ||
            options.scale_budget_bytes<16*kMiB || options.scale_budget_bytes>kGiB)
            return {StatusCode::kInvalidArgument,"scaled smoke budget requires explicit opt-in and 16..1024 MiB"};
        p.vram_budget_bytes=options.scale_budget_bytes;
        p.external_reserve=p.vram_budget_bytes/32;
        headroom=p.vram_budget_bytes/16;
        p.reserved|=abi::kScaledSmokeProfile;
        p.workspace_bytes=(p.vram_budget_bytes/8)&~std::uint64_t{255};
        p.delta_max_nodes=64; p.residency=abi::ResidencyPolicy::CompactOnly;
    } else {
        // Resource budget thresholds, never device identities. Extra workspace is bounded.
        p.workspace_bytes=spec.usable_vram_bytes>=32*kGiB ? 4096*kMiB :
            (spec.usable_vram_bytes>=20*kGiB ? 3072*kMiB : 2048*kMiB);
        p.delta_max_nodes=spec.usable_vram_bytes>=20*kGiB ? 128 : 64;
    }
    if (p.external_reserve>=p.vram_budget_bytes || headroom>=p.vram_budget_bytes-p.external_reserve)
        return {StatusCode::kInsufficientMemory,"reserve and headroom exhaust budget"};
    const auto available=p.vram_budget_bytes-p.external_reserve-headroom;
    const abi::ResidencyPolicy policies[] = {abi::ResidencyPolicy::FullLmHeadResident,
        abi::ResidencyPolicy::CompactOnly,abi::ResidencyPolicy::HotEmbedTiered};
    // Prefer full tape with compact weights over shrinking tape just to keep lm_head.
    for (unsigned attempt=0; attempt<4; ++attempt) {
        if (!(p.reserved & abi::kScaledSmokeProfile)) {
            p.residency=policies[std::min(attempt,2u)];
            if (attempt==0 && spec.usable_vram_bytes<20*kGiB) continue;
        }
        p.max_tape_len=(p.reserved & abi::kScaledSmokeProfile) ? 1024 : 262144;
        std::vector<std::uint64_t> sizes;
        auto status=partition_sizes(p,sizes); if (!status) return status;
        std::uint64_t fixed=512*sizes.size();
        for (std::size_t i=0;i<sizes.size();++i) if (i!=2 && i!=3) fixed+=sizes[i];
        if (available<=fixed) continue;
        const auto capacity=std::min<std::uint64_t>(p.max_tape_len,(available-fixed)/16512);
        if (capacity<p.max_tape_len && attempt<3 && !(p.reserved & abi::kScaledSmokeProfile)) continue;
        p.max_tape_len=static_cast<std::uint32_t>(capacity);
        if (!capacity) continue;
        MemoryPlan plan;
        status=build_memory_plan(p,plan);
        if (status && plan.arena_bytes<=available) { out=p; return {}; }
    }
    return {StatusCode::kInsufficientMemory,"model residency, workspace and tape do not fit"};
}
}
