#pragma once
#include "core/abi/device_spec.hpp"
#include "cortex/gdn/gdn_ops.hpp"

namespace tp::islands {
struct GdnIslandTileConfig { int tile_rows{32}; };
GdnIslandTileConfig select_gdn_island_tile(const abi::DeviceSpec&);
// Model-specialized single-token Q|K|V: 16/32 heads, 128 key/value dimensions.
// State layout matches sequential: [32,128 key,128 value], NOT its transpose.
// All buffers are caller-owned device pointers. State may alias initial_state.
// Tail must be disjoint from initial_tail (Q/K is shared by adjacent CTAs).
// All other buffers must be disjoint; weights may be FP32 or BF16.
struct GdnStateIsland {
    const float *qkv{}, *initial_tail{}, *initial_state{}, *a{}, *b{}, *A_log{}, *dt_bias{}, *z{};
    cortex::gdn::Weight conv_weight{}, norm_weight{};
    float *final_tail{}, *final_state{}, *output{};
    float eps{1e-6f};
    bool bf16_conv_boundary{false};  // Round activated Q/K/V and the raw tail as in the trunk.
};
host::Status gdn_state_island(const GdnStateIsland&, GdnIslandTileConfig,
                            cudaStream_t stream = nullptr);
}
