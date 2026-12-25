#pragma once
#include "core/abi/scalar.hpp"

namespace tp::abi {
enum class ResidencyPolicy : std::uint32_t { CompactOnly = 1, FullLmHeadResident = 2, HotEmbedTiered = 3 };
struct alignas(16) DeviceSpec {
    std::uint32_t sm_arch, sm_count;
    std::uint64_t vram_bytes, usable_vram_bytes;
    std::uint32_t l2_bytes, max_smem_per_block;
    std::uint32_t fp8_tc, fp4_tc, tma_support, bf16_tc, arch_plugin_mask, reserved;
};
struct alignas(16) TargetProfile {
    std::uint64_t vram_budget_bytes, external_reserve, workspace_bytes;
    std::uint32_t max_tape_len, delta_max_nodes, delta_max_depth, frame_ring_slots;
    ResidencyPolicy residency;
    std::uint32_t enable_p1_delta, enable_islands, reserved;
};
// TargetProfile flags retain the original two-bank layout when unset.
inline constexpr std::uint32_t kScaledSmokeProfile = 1;
inline constexpr std::uint32_t kAnchorBankProfile = 2;
struct alignas(16) BackendCaps {
    std::uint32_t abi_version, arch_plugin_mask, bf16, fp8, fp4, tma, flags, reserved;
};
static_assert(sizeof(DeviceSpec) == 64 && std::is_trivially_copyable_v<DeviceSpec>);
static_assert(sizeof(TargetProfile) == 64 && std::is_trivially_copyable_v<TargetProfile>);
static_assert(sizeof(BackendCaps) == 32 && std::is_trivially_copyable_v<BackendCaps>);
}
