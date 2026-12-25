#pragma once
#include "core/abi/scalar.hpp"

namespace tp::abi {
struct alignas(256) DeviceStepControlBlock {
    std::uint64_t step_id, transaction_id, base_epoch, frame_id;
    std::uint32_t tape_pos, tape_capacity, token_count, context_len;
    std::uint32_t delta_begin, delta_len, branch_count, active_depth;
    std::uint32_t proposed_len, accepted_len, bucket_capacity, visual_token_count;
    std::uint32_t readout_id, grammar_state, frontier_bank, frame_slot;
    std::uint32_t mode, flags, status, error_code;
    DeviceAddr input_tokens, candidate_nodes, position_plan, legal_mask;
    DeviceAddr readout_output, transaction, frontier, reserved_ptr;
    std::uint64_t reserved[10];
};
struct alignas(16) DeviceBindings {
    DeviceAddr model, tape, frontiers, journal, readouts, frames, workspace, control;
};
// Host input is [0,68), [72,104), [112,176); output is accepted_len,
// status/error_code and reserved results by default. Decode1 also stages
// reserved[0] and reserved[1] as input.
static_assert(sizeof(DeviceStepControlBlock) == 256 && alignof(DeviceStepControlBlock) == 256 && std::is_trivially_copyable_v<DeviceStepControlBlock>);
static_assert(sizeof(DeviceBindings) == 64 && std::is_trivially_copyable_v<DeviceBindings>);
}
