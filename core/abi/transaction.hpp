#pragma once
#include "core/abi/scalar.hpp"
#include "core/abi/state.hpp"
namespace tp::abi {
enum class TransactionPhase : std::uint32_t { Empty, Open, Proposed, Verified, Committing, Committed, Aborted };
struct alignas(16) Transaction {
    std::uint64_t transaction_id;
    Epoch base_epoch;
    std::uint32_t base_tape_pos, proposed_len, accepted_len, materialized_len;
    NodeId root_node, accepted_leaf;
    std::uint32_t journal_begin, journal_count, shadow_bank;
    TransactionPhase phase;
    std::uint64_t receipt_id;
};
struct alignas(16) ActionPacket {
    std::uint64_t transaction_id, receipt_id;
    std::int32_t dx, dy, wheel;
    std::uint32_t motor_class, token_begin, token_count, flags, reserved;
};
struct alignas(16) DeltaNode {
    NodeId parent, branch;
    TokenId token;
    std::uint32_t depth, logical_pos, flags, kv_slot, conv_slot;
    Epoch epoch;
    std::uint32_t grammar_state, reserved;
};
struct alignas(16) DeltaJournalView {
    DeviceAddr nodes, alpha, update_u, update_k, conv_input, branch_kv, branch_scales, position_snapshots;
    std::uint32_t capacity, max_depth, layout, generation;
};
static_assert(sizeof(Transaction) == 64 && std::is_trivially_copyable_v<Transaction>);
static_assert(sizeof(ActionPacket) == 48 && std::is_trivially_copyable_v<ActionPacket>);
static_assert(sizeof(DeltaNode) == 48 && std::is_trivially_copyable_v<DeltaNode>);
static_assert(sizeof(DeltaJournalView) == 80 && std::is_trivially_copyable_v<DeltaJournalView>);
}
