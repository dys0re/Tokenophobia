#pragma once
#include <vector>
#include "core/abi/receipt.hpp"

namespace tp::clock {
enum class CompensationKind : std::uint32_t {
    kReleaseStuckKey, kPressMissingKey, kSyncCursorDrift, kSyncMouseButtons,
    kSyncModifiers, kInjectObservedState
};
struct CompensationAction {
    CompensationKind kind{};
    std::uint32_t key_or_mask{};
    std::int32_t delta_x{}, delta_y{};
};
struct ReconcileResult {
    bool matched{}, frame_evidence_fresh{};
    std::uint64_t observed_frame_id{};
    std::int32_t cursor_dx{}, cursor_dy{};
    std::uint64_t stuck_keys[4]{}, missing_keys[4]{};
    std::uint32_t mouse_buttons_diff{}, modifiers_diff{};
    tp::abi::MotorState resolved_motor_state{};
    std::vector<CompensationAction> plan;
};
class Reconciler {
public:
    static ReconcileResult reconcile(const tp::abi::ExecutionReceipt&,
                                    const tp::abi::MotorState&, std::uint64_t observed_frame_id);
};
} // namespace tp::clock
