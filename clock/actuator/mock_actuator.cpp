#include "clock/actuator/actuator.hpp"
#include <algorithm>
#include <limits>

namespace tp::clock {
namespace {
std::int32_t add(std::int32_t a, std::int32_t b) {
    return static_cast<std::int32_t>(std::clamp<std::int64_t>(std::int64_t{a} + b,
        std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()));
}
}
void MockActuator::set_key_faults(const std::uint64_t stuck[4], const std::uint64_t missing[4]) {
    for (unsigned i = 0; i < 4; ++i) { stuck_[i] = stuck[i]; missing_[i] = missing[i]; }
}
DispatchAck MockActuator::dispatch(const tp::abi::ExecutionReceipt& receipt,
    const tp::abi::ActionPacket& packet, std::uint32_t cmd_idx) {
    const auto key = std::make_pair(receipt.receipt_id, cmd_idx);
    if (std::find(history_.begin(), history_.end(), key) != history_.end()) ++duplicates_;
    ++calls_;
    if (history_limit_) {
        if (history_.size() == history_limit_) history_.pop_front();
        history_.push_back(key);
    }
    DispatchOutcome outcome = DispatchOutcome::kAcked;
    std::uint32_t count = 1, error = 0;
    switch (mode_) {
    case FaultMode::kNormal: break;
    case FaultMode::kPartialAck: outcome = DispatchOutcome::kPartialAck; count = partial_ack_count_; break;
    case FaultMode::kTimeout: outcome = DispatchOutcome::kTimeout; count = 0; error = 1; break;
    case FaultMode::kFailed: outcome = DispatchOutcome::kFailed; count = 0; error = 2; break;
    }
    if (mode_ == FaultMode::kNormal || (mode_ == FaultMode::kPartialAck && count)) {
        observed_state_.cursor_x = add(add(observed_state_.cursor_x, packet.dx), dx_);
        observed_state_.cursor_y = add(add(observed_state_.cursor_y, packet.dy), dy_);
        // ActionPacket has no typed key payload. This deterministic mock uses the
        // receipt's expected key/button targets; real actuators decode commands.
        for (unsigned i = 0; i < 4; ++i)
            observed_state_.pressed_keys[i] = (receipt.expected.pressed_keys[i] | stuck_[i]) & ~missing_[i];
        observed_state_.mouse_buttons = receipt.expected.mouse_buttons ^ mouse_drift_;
        observed_state_.modifiers = receipt.expected.modifiers ^ modifier_drift_;
        ++observed_state_.last_event_seq;
    }
    return {outcome, count, error, calls_, observed_state_};
}
} // namespace tp::clock
