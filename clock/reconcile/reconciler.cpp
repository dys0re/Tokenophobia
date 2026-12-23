#include "clock/reconcile/reconciler.hpp"
#include <algorithm>
#include <limits>

namespace tp::clock {
namespace {
std::int32_t difference(std::int32_t a, std::int32_t b) {
    // ABI deltas are int32; saturate extreme cursor differences without UB.
    return static_cast<std::int32_t>(std::clamp<std::int64_t>(std::int64_t{a} - b,
        std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()));
}
}
ReconcileResult Reconciler::reconcile(const tp::abi::ExecutionReceipt& receipt,
    const tp::abi::MotorState& observed, std::uint64_t frame) {
    ReconcileResult r{};
    const auto& expected = receipt.expected;
    r.matched = true;
    r.frame_evidence_fresh = frame > receipt.source_frame_id;
    r.observed_frame_id = frame;
    r.resolved_motor_state = observed;
    r.cursor_dx = difference(observed.cursor_x, expected.cursor_x);
    r.cursor_dy = difference(observed.cursor_y, expected.cursor_y);
    r.mouse_buttons_diff = observed.mouse_buttons ^ expected.mouse_buttons;
    r.modifiers_diff = observed.modifiers ^ expected.modifiers;
    for (unsigned word = 0; word < 4; ++word) {
        r.stuck_keys[word] = observed.pressed_keys[word] & ~expected.pressed_keys[word];
        r.missing_keys[word] = expected.pressed_keys[word] & ~observed.pressed_keys[word];
        for (unsigned bit = 0; bit < 64; ++bit) {
            const auto mask = std::uint64_t{1} << bit;
            if (r.stuck_keys[word] & mask)
                r.plan.push_back({CompensationKind::kReleaseStuckKey, word * 64 + bit, 0, 0});
            if (r.missing_keys[word] & mask)
                r.plan.push_back({CompensationKind::kPressMissingKey, word * 64 + bit, 0, 0});
        }
    }
    // Sync entries describe observed-minus-expected drift and target masks.
    if (r.cursor_dx || r.cursor_dy)
        r.plan.push_back({CompensationKind::kSyncCursorDrift, 0, r.cursor_dx, r.cursor_dy});
    if (r.mouse_buttons_diff)
        r.plan.push_back({CompensationKind::kSyncMouseButtons, expected.mouse_buttons, 0, 0});
    if (r.modifiers_diff)
        r.plan.push_back({CompensationKind::kSyncModifiers, expected.modifiers, 0, 0});
    // Sequence is state evidence too; reserved is deliberately not semantic.
    r.matched = r.plan.empty() && observed.last_event_seq == expected.last_event_seq;
    if (!r.matched) r.plan.push_back({CompensationKind::kInjectObservedState, 0, 0, 0});
    return r;
}
} // namespace tp::clock
