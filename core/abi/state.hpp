#pragma once
#include "core/abi/scalar.hpp"

namespace tp::abi {
struct alignas(16) TapeView {
    DeviceAddr keys, values, key_scales, value_scales;
    std::uint32_t capacity, layer_count, kv_heads, head_dim;
    std::uint32_t token_stride, layer_stride, scale_block_tokens, layout;
};
struct alignas(16) RopeClock { std::int64_t temporal, height, width, position_delta; };
struct alignas(16) MotorState {
    std::uint64_t pressed_keys[4];
    std::int32_t cursor_x, cursor_y;
    std::uint32_t mouse_buttons, modifiers;
    std::uint64_t last_event_seq, reserved;
};
struct alignas(16) FrontierView {
    DeviceAddr recurrent, convolution, last_hidden, router_state;
    std::uint32_t recurrent_bank, conv_bank;
    RopeClock rope;
    MotorState predicted_motor;
    Epoch epoch;
    std::uint32_t tape_pos, grammar_state;
};
struct alignas(16) PositionPlan {
    DeviceAddr positions_t, positions_h, positions_w;
    std::uint32_t count, layout;
};
static_assert(sizeof(TapeView) == 64 && std::is_trivially_copyable_v<TapeView>);
static_assert(sizeof(RopeClock) == 32 && std::is_trivially_copyable_v<RopeClock>);
static_assert(sizeof(MotorState) == 64 && std::is_trivially_copyable_v<MotorState>);
static_assert(sizeof(FrontierView) == 160 && std::is_trivially_copyable_v<FrontierView>);
static_assert(sizeof(PositionPlan) == 32 && std::is_trivially_copyable_v<PositionPlan>);
}
