#pragma once
#include <map>
#include <set>
#include "clock/actuator/actuator.hpp"
#include "clock/reconcile/reconciler.hpp"
#include "core/host/status.hpp"

namespace tp::clock {
// Single host owner. Unknown/active receipts are never pruned: capacity exhaustion
// applies backpressure rather than forgetting an uncertain external side effect.
class ReceiptManager {
public:
    explicit ReceiptManager(std::size_t capacity = 1024, std::uint32_t command_limit = 1024)
        : capacity_(capacity), command_limit_(command_limit) {}
    tp::host::Status propose_receipt(const tp::abi::Transaction&, std::uint64_t source_frame_id,
        std::uint32_t command_begin, std::uint32_t command_count, const tp::abi::MotorState& expected,
        std::uint64_t now_ns, tp::abi::ExecutionReceipt& out_receipt);
    tp::host::Status reject_for_aborted_tx(std::uint64_t receipt_id);
    tp::host::Status dispatch_command(std::uint64_t receipt_id, std::uint32_t cmd_idx,
        const tp::abi::Transaction&, const tp::abi::ActionPacket&, IActuator&, std::uint64_t now_ns);
    tp::host::Status reconcile_receipt(std::uint64_t receipt_id, const tp::abi::MotorState& observed,
        std::uint64_t observed_frame_id, std::uint64_t now_ns, ReconcileResult&);
    // Retains at most max_retained terminal receipts, plus all in-flight receipts.
    // Removed receipt IDs stay invalid forever (IDs never reused).
    void prune_reconciled(std::size_t max_retained);
    const tp::abi::ExecutionReceipt* find(std::uint64_t receipt_id) const;
    std::size_t retained_count() const { return entries_.size(); }
    std::size_t retained_attempt_count() const;
    std::uint64_t deduplicated_count() const { return deduplicated_count_; }
private:
    struct Entry {
        tp::abi::ExecutionReceipt receipt{};
        std::set<std::uint32_t> attempted;
    };
    std::map<std::uint64_t, Entry> entries_;
    std::size_t capacity_;
    std::uint32_t command_limit_;
    std::uint64_t next_id_ = 1, deduplicated_count_ = 0;
};
} // namespace tp::clock
