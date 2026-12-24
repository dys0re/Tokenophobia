#pragma once
#include "core/abi/device_spec.hpp"
#include "motor/burst/suffix_burst.hpp"

namespace tp::islands {
// vocab_rows is 4 or 8; rows_per_pass is 1,2,4. Always 256 threads so the
// final-norm reduction has precisely the same order as rmsnorm_bf16.
struct MotorIslandTileConfig { int vocab_rows{8}, rows_per_pass{4}; };
MotorIslandTileConfig select_motor_island_tile(const abi::DeviceSpec&);
std::size_t motor_island_workspace_bytes(MotorIslandTileConfig);
// Scratch must be 16-byte aligned, initially zero, and owned by one stream at
// a time. Completion resets its counter inside the kernel, including on replay.
// Scratch and all tensors must be disjoint. No allocation or host synchronization.
// EXACT BurstVerifier contract: M=valid_len (1..bucket), row 0=last_hidden,
// rows 1..M-1=draft_hidden[0..M-2]. There is NO bonus row: full acceptance
// returns {M,kInvalidToken,-inf,M,bucket}. Padding is never inspected.
struct MotorVerifyIsland {
    const __nv_bfloat16 *last_hidden{}, *draft_hidden{}, *norm_weight{};
    motor::CompactLexiconHead head{};
    const abi::TokenId* candidates{};
    const std::uint32_t* legal_masks{}; // [valid_len,16]
    std::uint32_t valid_len{}, bucket_capacity{};
    motor::BurstVerifyResult* verify_out{};
    motor::HeadResult* heads_out{}; // optional [valid_len], masked argmax
    float* logits_out{}; // optional [valid_len,512], masked values = -inf
    void* workspace{};
    std::size_t workspace_bytes{};
};
host::Status motor_verify_island(const MotorVerifyIsland&, MotorIslandTileConfig,
                               cudaStream_t stream = nullptr);
}
