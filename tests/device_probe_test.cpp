#include "core/host/device_probe.hpp"
#include "arena/residency/solver.hpp"
#include "arena/layout/memory_plan.hpp"
#include <iostream>
#include <stdexcept>
#include <limits>
using namespace tp;
static void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
static void require(host::Status status) { if (!status) throw std::runtime_error(status.message()); }
int main() try {
    abi::DeviceSpec spec{}; require(host::probe_device(0,spec));
    std::cout << host::format_device_spec(spec) << '\n';
    check(spec.sm_arch>=80 && spec.sm_count>0 && spec.vram_bytes>0 && spec.usable_vram_bytes<=spec.vram_bytes,"invalid real device");
    check(spec.bf16_tc==(spec.sm_arch>=80) && spec.fp8_tc==(spec.sm_arch>=89) &&
        spec.fp4_tc==(spec.sm_arch>=100) && spec.tma_support==(spec.sm_arch>=90),"capability flags");
    constexpr std::uint64_t usable_mib[]={15923,23500,79000};
    for (unsigned i=0;i<3;++i) {
        auto synthetic=spec; synthetic.vram_bytes=synthetic.usable_vram_bytes=usable_mib[i]*arena::kMiB;
        abi::TargetProfile profile{}; require(arena::solve_target_profile(synthetic,{},profile));
        check(profile.residency==(i==0 ? abi::ResidencyPolicy::CompactOnly : abi::ResidencyPolicy::FullLmHeadResident),"residency mismatch");
        check(profile.max_tape_len==262144,"full tape must fit");
        check(profile.workspace_bytes>=(i==0 ? 2048 : i==1 ? 3072 : 4096)*arena::kMiB,"workspace too small");
        check(profile.delta_max_nodes>=(i==0 ? 64u : 128u),"delta capacity");
        arena::MemoryPlan plan; require(arena::build_memory_plan(profile,plan)); require(arena::validate_memory_plan(plan));
        check(plan.arena_bytes<=profile.vram_budget_bytes-profile.external_reserve-profile.vram_budget_bytes/100*9,"headroom violated");
        auto invalid=plan; invalid.allocations[1].offset=invalid.allocations[0].offset;
        check(!arena::validate_memory_plan(invalid),"overlap accepted");
        invalid=plan; invalid.allocations[0].offset=std::numeric_limits<std::uint64_t>::max()-255;
        check(!arena::validate_memory_plan(invalid),"overflow accepted");
        invalid=plan; invalid.allocations[0].offset+=1;
        check(!arena::validate_memory_plan(invalid),"unaligned plan accepted");
        invalid=plan; invalid.allocations.pop_back(); check(!arena::validate_memory_plan(invalid),"missing partition accepted");
        auto slices=arena::workspace_subregions(profile.workspace_bytes);
        std::uint64_t bytes=0;
        for (const auto& slice:slices) { check(slice.offset==bytes && !(slice.offset&255),"workspace layout"); bytes+=slice.bytes; }
        check(bytes==profile.workspace_bytes && slices[0].bytes==profile.workspace_bytes/4 && slices[7].bytes==profile.workspace_bytes/64,"workspace fractions");
        std::cout << usable_mib[i] << " MiB: policy=" << static_cast<unsigned>(profile.residency)
                  << " tape=" << profile.max_tape_len << " workspace=" << profile.workspace_bytes
                  << " arena=" << plan.arena_bytes << '\n';
    }
    // Tight budgets must tier embeddings and shrink tape, never silently offload math.
    auto tight=spec; tight.vram_bytes=tight.usable_vram_bytes=9*arena::kGiB;
    abi::TargetProfile p{}; require(arena::solve_target_profile(tight,{},p));
    check(p.residency==abi::ResidencyPolicy::HotEmbedTiered && p.max_tape_len<262144,"tight budget policy");
    arena::SolverOptions bad; bad.scale_budget_bytes=256*arena::kMiB;
    check(!arena::solve_target_profile(spec,bad,p),"implicit smoke scaling accepted");
    tight.vram_bytes=tight.usable_vram_bytes=arena::kMiB;
    check(!arena::solve_target_profile(tight,{},p),"impossible budget accepted");
    check(!host::probe_device(-1,spec),"invalid device ordinal accepted");
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
