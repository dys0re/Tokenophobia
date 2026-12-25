#pragma once
#include "core/abi/device_spec.hpp"
#include "core/host/status.hpp"
namespace tp::arena {
inline constexpr std::uint64_t kMiB = 1024ull * 1024;
inline constexpr std::uint64_t kGiB = 1024ull * kMiB;
struct SolverOptions {
    std::uint64_t external_reserve = 512*kMiB;
    // Zero selects 9% of usable memory.
    std::uint64_t headroom_bytes = 0;
    std::uint64_t scale_budget_bytes = 0;
    bool allow_scaled_smoke_plan = false;
    bool reserve_anchor_bank = false;
};
host::Status solve_target_profile(const abi::DeviceSpec&, const SolverOptions&, abi::TargetProfile&);
}
