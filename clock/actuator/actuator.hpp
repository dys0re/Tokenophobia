#pragma once
#include <cstddef>
#include <deque>
#include <utility>
#include "core/abi/receipt.hpp"
#include "core/abi/transaction.hpp"

namespace tp::clock {
enum class DispatchOutcome : std::uint32_t { kAcked, kPartialAck, kTimeout, kRejected, kFailed };
struct DispatchAck {
    DispatchOutcome outcome{};
    std::uint32_t acknowledged_count{}, error_code{};
    std::uint64_t timestamp_ns{};
    tp::abi::MotorState observed_state{};
};
class IActuator {
public:
    virtual ~IActuator() = default;
    virtual DispatchAck dispatch(const tp::abi::ExecutionReceipt&, const tp::abi::ActionPacket&,
                                 std::uint32_t cmd_idx) = 0;
    virtual tp::abi::MotorState query_observed_state() const = 0;
};
class MockActuator final : public IActuator {
public:
    enum class FaultMode : std::uint32_t { kNormal, kPartialAck, kTimeout, kFailed };
    explicit MockActuator(std::size_t history_limit = 16384) : history_limit_(history_limit) {}
    void set_fault_mode(FaultMode mode, std::uint32_t partial_ack_count = 0) {
        mode_ = mode; partial_ack_count_ = partial_ack_count;
    }
    void set_cursor_drift(std::int32_t dx, std::int32_t dy) { dx_ = dx; dy_ = dy; }
    void set_key_faults(const std::uint64_t stuck[4], const std::uint64_t missing[4]);
    void set_mouse_button_drift(std::uint32_t mask) { mouse_drift_ = mask; }
    void set_modifier_drift(std::uint32_t mask) { modifier_drift_ = mask; }
    void set_observed_state(const tp::abi::MotorState& state) { observed_state_ = state; }
    DispatchAck dispatch(const tp::abi::ExecutionReceipt&, const tp::abi::ActionPacket&,
                         std::uint32_t cmd_idx) override;
    tp::abi::MotorState query_observed_state() const override { return observed_state_; }
    const auto& history() const { return history_; }
    std::uint64_t total_dispatch_calls() const { return calls_; }
    // Duplicate detection covers retained invocation history (configurable bound).
    std::uint64_t duplicate_dispatch_calls() const { return duplicates_; }
private:
    FaultMode mode_ = FaultMode::kNormal;
    std::uint32_t partial_ack_count_ = 0;
    std::int32_t dx_{}, dy_{};
    std::uint64_t stuck_[4]{}, missing_[4]{};
    std::uint32_t mouse_drift_{}, modifier_drift_{};
    tp::abi::MotorState observed_state_{};
    std::deque<std::pair<std::uint64_t, std::uint32_t>> history_;
    std::size_t history_limit_;
    std::uint64_t calls_{}, duplicates_{};
};
} // namespace tp::clock
