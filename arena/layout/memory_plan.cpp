#include "arena/layout/memory_plan.hpp"
#include "arena/residency/solver.hpp"
#include "core/abi/model.hpp"
#include <algorithm>
#include <array>
#include <limits>
namespace tp::arena {
namespace {
using host::Status; using host::StatusCode;
constexpr auto count = static_cast<std::size_t>(abi::PartitionId::Count);
Status invalid(const char* message) { return {StatusCode::kInvalidPlan, message}; }
bool add(std::uint64_t a, std::uint64_t b, std::uint64_t& result) {
    if (a > std::numeric_limits<std::uint64_t>::max()-b) return false;
    result=a+b; return true;
}
}
std::vector<WorkspaceSlice> workspace_subregions(std::uint64_t bytes) {
    // Exact binary fractions: 25,12.5,12.5,12.5,12.5,12.5,6.25,1.5625,4.6875%.
    constexpr unsigned units[] = {16,8,8,8,8,8,4,1,3};
    std::vector<WorkspaceSlice> result;
    std::uint64_t offset=0;
    for (unsigned i=0; i<9; ++i) {
        auto size = (bytes/64*units[i]) & ~std::uint64_t{255};
        if (i==8) size=bytes-offset;
        result.push_back({static_cast<WorkspaceSubregion>(i),offset,size}); offset+=size;
    }
    return result;
}
Status partition_sizes(const abi::TargetProfile& p, std::vector<std::uint64_t>& sizes) {
    if (p.max_tape_len == 0 || p.max_tape_len > abi::kOpenSkydive9B.max_supported_tape_len ||
        p.delta_max_nodes == 0 || p.delta_max_nodes > 65536 || p.delta_max_depth == 0 ||
        p.delta_max_depth > p.delta_max_nodes || p.frame_ring_slots != 4 ||
        p.enable_p1_delta > 1 || p.enable_islands > 1 || (p.reserved & ~(abi::kScaledSmokeProfile | abi::kAnchorBankProfile)) ||
        p.workspace_bytes < 64*256 || (p.workspace_bytes & 255) ||
        p.external_reserve >= p.vram_budget_bytes)
        return invalid("invalid profile dimensions or budget");
    std::uint64_t weights;
    switch (p.residency) {
        case abi::ResidencyPolicy::CompactOnly: weights=abi::align_up_u64(abi::kCheckpointWeightBytes-abi::kLmHeadWeightBytes); break;
        case abi::ResidencyPolicy::FullLmHeadResident: weights=abi::align_up_u64(abi::kCheckpointWeightBytes); break;
        case abi::ResidencyPolicy::HotEmbedTiered: weights=5240*kMiB; break;
        default: return invalid("invalid residency policy");
    }
    const auto frontier_bytes = (p.reserved & abi::kAnchorBankProfile ? 156 : 104)*kMiB;
    sizes={weights,4*kMiB,std::uint64_t{p.max_tape_len}*16384,
        std::uint64_t{p.max_tape_len}*128,frontier_bytes,
        abi::align_up_u64(std::uint64_t{p.delta_max_nodes}*(789504+256),16*kMiB),
        abi::align_up_u64(std::uint64_t{p.delta_max_nodes}*256*1024,16*kMiB),
        128*kMiB,p.workspace_bytes,256*kMiB,256};
    if (p.reserved & abi::kScaledSmokeProfile) {
        if (p.vram_budget_bytes > kGiB || p.vram_budget_bytes < 16*kMiB)
            return invalid("smoke profile budget outside explicit test range");
        // Scale only model-fixed resident payloads. Tape and workspace remain explicit.
        for (std::size_t i=0; i<count; ++i) {
            if (i==2 || i==3 || i==8 || i==10) continue;
            sizes[i]=std::max<std::uint64_t>(256, abi::align_up_u64(sizes[i]*p.vram_budget_bytes/(16*kGiB)));
        }
    }
    for (auto& size : sizes) {
        size=abi::align_up_u64(size);
        if (!size) return invalid("partition alignment overflow");
    }
    return {};
}
Status build_memory_plan(const abi::TargetProfile& p, MemoryPlan& out) {
    std::vector<std::uint64_t> sizes;
    auto status=partition_sizes(p,sizes); if (!status) return status;
    MemoryPlan plan; plan.profile=p;
    std::uint64_t cursor=0;
    for (std::size_t i=0; i<count; ++i) {
        std::uint64_t offset=0, end=0;
        if (!add(cursor,256,offset) || !add(offset,sizes[i],end) || !add(end,256,cursor))
            return invalid("partition span overflow");
        auto lifecycle = i==8 ? abi::PartitionLifecycle::Aliased :
            (i==5 || i==6 ? abi::PartitionLifecycle::Reserved : abi::PartitionLifecycle::Permanent);
        plan.allocations.push_back({static_cast<abi::PartitionId>(i),lifecycle,offset,sizes[i],256});
    }
    plan.arena_bytes=cursor;
    status=validate_memory_plan(plan); if (!status) return status;
    out=std::move(plan); return {};
}
Status validate_memory_plan(const MemoryPlan& plan) {
    const auto& p=plan.profile;
    std::vector<std::uint64_t> sizes;
    auto status=partition_sizes(p,sizes); if (!status) return status;
    if (plan.allocations.size()!=count || !plan.arena_bytes || (plan.arena_bytes&255) ||
        plan.arena_bytes > p.vram_budget_bytes-p.external_reserve)
        return invalid("missing partitions or arena over budget");
    std::array<bool,count> seen{};
    std::vector<std::pair<std::uint64_t,std::uint64_t>> spans;
    for (const auto& r:plan.allocations) {
        auto id=static_cast<std::size_t>(r.partition);
        if (id>=count || seen[id]) return invalid("unknown or duplicate partition");
        seen[id]=true;
        auto lifecycle=id==8 ? abi::PartitionLifecycle::Aliased :
            (id==5 || id==6 ? abi::PartitionLifecycle::Reserved : abi::PartitionLifecycle::Permanent);
        if (r.lifecycle!=lifecycle || r.bytes!=sizes[id] || r.guard_bytes!=256 ||
            (r.offset&255) || (r.bytes&255) || r.offset<r.guard_bytes)
            return invalid("partition size, lifecycle, guard or alignment invalid");
        std::uint64_t end=0;
        if (!add(r.offset,r.bytes,end) || !add(end,r.guard_bytes,end) || end>plan.arena_bytes)
            return invalid("partition bounds overflow");
        spans.emplace_back(r.offset-r.guard_bytes,end);
    }
    std::sort(spans.begin(),spans.end());
    for (std::size_t i=1;i<spans.size();++i)
        if (spans[i-1].second>spans[i].first) return invalid("partition or guard overlap");
    return {};
}
}
