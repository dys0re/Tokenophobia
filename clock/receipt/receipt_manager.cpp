#include "clock/receipt/receipt_manager.hpp"
#include <algorithm>
#include <limits>

namespace tp::clock {
namespace {
using tp::host::Status;
using tp::host::StatusCode;
using Phase = tp::abi::ReceiptPhase;
using TxPhase = tp::abi::TransactionPhase;
Status invalid(const char* message) { return {StatusCode::kInvalidState, message}; }
bool terminal(Phase phase) {
    return phase == Phase::Reconciled || phase == Phase::Rejected || phase == Phase::Failed;
}
}
Status ReceiptManager::propose_receipt(const tp::abi::Transaction& tx, std::uint64_t frame,
    std::uint32_t begin, std::uint32_t count, const tp::abi::MotorState& expected,
    std::uint64_t now, tp::abi::ExecutionReceipt& out) {
    if (!tx.transaction_id || !count || count > command_limit_ ||
        begin > std::numeric_limits<std::uint32_t>::max() - (count - 1) ||
        tx.base_epoch == std::numeric_limits<tp::abi::Epoch>::max())
        return {StatusCode::kInvalidArgument, "invalid receipt proposal"};
    if (!next_id_) return invalid("receipt ids exhausted");
    if (entries_.size() >= capacity_)
        return {StatusCode::kInsufficientMemory, "receipt capacity exhausted; prune terminal receipts"};
    tp::abi::ExecutionReceipt receipt{};
    receipt.receipt_id = next_id_;
    receipt.transaction_id = tx.transaction_id;
    receipt.model_epoch = tx.base_epoch + 1;
    receipt.source_frame_id = frame;
    receipt.command_begin = begin;
    receipt.command_count = count;
    receipt.expected = expected;
    receipt.proposed_ns = now;
    receipt.phase = tx.phase == TxPhase::Aborted ? Phase::Rejected : Phase::Proposed;
    entries_.emplace(next_id_, Entry{receipt, {}});
    ++next_id_;
    out = receipt;
    return {};
}
Status ReceiptManager::reject_for_aborted_tx(std::uint64_t id) {
    auto it = entries_.find(id);
    if (it == entries_.end() || it->second.receipt.phase != Phase::Proposed)
        return invalid("reject requires Proposed receipt");
    it->second.receipt.phase = Phase::Rejected;
    return {};
}
Status ReceiptManager::dispatch_command(std::uint64_t id, std::uint32_t cmd,
    const tp::abi::Transaction& tx, const tp::abi::ActionPacket& packet,
    IActuator& actuator, std::uint64_t now) {
    auto it = entries_.find(id);
    if (it == entries_.end()) return invalid("unknown receipt id");
    auto& entry = it->second;
    auto& r = entry.receipt;
    if (tx.phase != TxPhase::Committed || !tx.accepted_len) {
        if (r.phase == Phase::Proposed) r.phase = Phase::Rejected;
        return invalid("external dispatch requires nonempty committed transaction");
    }
    if (r.phase == Phase::Unknown || terminal(r.phase) || r.phase == Phase::Reconciling)
        return invalid("receipt prohibits blind dispatch");
    if (tx.transaction_id != r.transaction_id || tx.base_epoch + 1 != r.model_epoch ||
        packet.transaction_id != r.transaction_id || packet.receipt_id != id)
        return {StatusCode::kInvalidArgument, "transaction/packet provenance mismatch"};
    if (cmd < r.command_begin || cmd - r.command_begin >= r.command_count)
        return {StatusCode::kInvalidArgument, "command outside receipt span"};
    if (entry.attempted.contains(cmd)) { ++deduplicated_count_; return {}; }
    if (r.phase != Phase::Proposed && r.phase != Phase::Dispatching)
        return invalid("receipt is already dispatched");
    // Allocate the dedup record BEFORE any irreversible call, including calls that
    // throw or return an ambiguous acknowledgement.
    entry.attempted.insert(cmd);
    r.phase = Phase::Dispatching;
    r.dispatched_ns = now;
    DispatchAck ack{};
    try { ack = actuator.dispatch(r, packet, cmd); }
    catch (...) { r.phase = Phase::Unknown; return invalid("actuator threw; outcome unknown"); }
    r.observed = ack.observed_state;
    r.error_code = ack.error_code;
    r.acknowledged_count += std::min(ack.acknowledged_count, std::uint32_t{1});
    switch (ack.outcome) {
    case DispatchOutcome::kAcked:
        if (ack.acknowledged_count != 1) {
            r.phase = Phase::Unknown;
            return invalid("invalid command acknowledgement; outcome unknown");
        }
        if (r.acknowledged_count == r.command_count) r.phase = Phase::Dispatched;
        return {};
    case DispatchOutcome::kPartialAck:
    case DispatchOutcome::kTimeout:
        r.phase = Phase::Unknown;
        return invalid("dispatch outcome requires reconciliation");
    case DispatchOutcome::kRejected: r.phase = Phase::Rejected; break;
    case DispatchOutcome::kFailed: r.phase = Phase::Failed; break;
    default: r.phase = Phase::Unknown; break;
    }
    return invalid("dispatch unsuccessful");
}
Status ReceiptManager::reconcile_receipt(std::uint64_t id, const tp::abi::MotorState& observed,
    std::uint64_t frame, std::uint64_t now, ReconcileResult& out) {
    auto it = entries_.find(id);
    if (it == entries_.end()) return invalid("unknown receipt id");
    auto& r = it->second.receipt;
    if (r.phase != Phase::Dispatched && r.phase != Phase::Unknown)
        return invalid("reconcile requires Dispatched or Unknown");
    const auto previous = r.phase;
    r.phase = Phase::Reconciling;
    try { out = Reconciler::reconcile(r, observed, frame); }
    catch (...) { r.phase = previous; return invalid("reconciliation failed"); }
    r.observed = observed;
    r.reconciled_ns = now;
    r.phase = Phase::Reconciled;
    return {};
}
void ReceiptManager::prune_reconciled(std::size_t retained) {
    std::size_t count = 0;
    for (const auto& [id, e] : entries_) { (void)id; if (terminal(e.receipt.phase)) ++count; }
    for (auto it = entries_.begin(); it != entries_.end() && count > retained;) {
        if (terminal(it->second.receipt.phase)) { it = entries_.erase(it); --count; }
        else ++it;
    }
}
const tp::abi::ExecutionReceipt* ReceiptManager::find(std::uint64_t id) const {
    auto it = entries_.find(id);
    return it == entries_.end() ? nullptr : &it->second.receipt;
}
std::size_t ReceiptManager::retained_attempt_count() const {
    std::size_t count = 0;
    for (const auto& [id, e] : entries_) { (void)id; count += e.attempted.size(); }
    return count;
}
} // namespace tp::clock
