#pragma once
#include "core/abi/scalar.hpp"
#include "core/abi/state.hpp"
namespace tp::abi {
enum class ReceiptPhase : std::uint32_t { Proposed, Dispatching, Dispatched, Reconciling, Reconciled, Rejected, Failed, Unknown };
struct alignas(16) ExecutionReceipt {
    std::uint64_t receipt_id, transaction_id;
    Epoch model_epoch;
    std::uint64_t source_frame_id, proposed_ns, dispatched_ns, reconciled_ns;
    std::uint32_t command_begin, command_count, acknowledged_count;
    ReceiptPhase phase;
    std::uint32_t error_code, flags;
    MotorState expected, observed;
};
static_assert(sizeof(ExecutionReceipt) == 208 && std::is_trivially_copyable_v<ExecutionReceipt>);
}
