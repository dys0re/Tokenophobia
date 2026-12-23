#pragma once
#include "core/abi/memory.hpp"
#include "core/host/status.hpp"
#include <vector>
namespace tp::arena {
struct MemoryPlan {
    abi::TargetProfile profile{};
    std::uint64_t arena_bytes = 0;
    std::vector<abi::AllocationRecord> allocations;
};
enum class WorkspaceSubregion : std::uint32_t { Vision, Gemm, Dequant, Mlp, Attn, Gdn, Hidden, Control, Guard, Count };
struct WorkspaceSlice { WorkspaceSubregion id; std::uint64_t offset, bytes; };
std::vector<WorkspaceSlice> workspace_subregions(std::uint64_t bytes);
host::Status build_memory_plan(const abi::TargetProfile&, MemoryPlan&);
host::Status validate_memory_plan(const MemoryPlan&);
// Model-fixed sizes, parameterized solely by the profile. Also used by the solver.
host::Status partition_sizes(const abi::TargetProfile&, std::vector<std::uint64_t>&);
}
