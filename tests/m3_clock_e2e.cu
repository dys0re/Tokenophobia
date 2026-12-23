#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "clock/transaction/shadow_tx.hpp"
#include "clock/receipt/receipt_manager.hpp"

namespace {
using namespace tp::clock;
using tp::host::Status;
using tp::host::StatusCode;
using TxPhase = tp::abi::TransactionPhase;
using RPhase = tp::abi::ReceiptPhase;
std::uint64_t checks = 0;
void check(bool condition, const std::string& name) {
    ++checks;
    if (!condition) throw std::runtime_error(name);
}
void ok(const Status& s) { check(s.ok(), s.message()); }
void gpu(cudaError_t error) { ok(Status::cuda(error, "GPU E2E")); }
struct Stream {
    cudaStream_t value{};
    Stream() { gpu(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Bank {
    FrontierBankStorage storage{};
    explicit Bank(const FrontierBankGeometry& g) {
        auto allocate = [](std::size_t size, tp::abi::DeviceAddr& address) {
            if (!size) return;
            void* pointer = nullptr;
            gpu(cudaMalloc(&pointer, size));
            address = reinterpret_cast<tp::abi::DeviceAddr>(pointer);
        };
        try {
            allocate(g.recurrent_bytes, storage.recurrent);
            allocate(g.conv_bytes, storage.convolution);
            allocate(g.last_hidden_bytes, storage.last_hidden);
            allocate(g.router_state_bytes, storage.router_state);
        } catch (...) { release(); throw; }
    }
    Bank(const Bank&) = delete;
    Bank& operator=(const Bank&) = delete;
    void release() {
        cudaFree(reinterpret_cast<void*>(storage.recurrent));
        cudaFree(reinterpret_cast<void*>(storage.convolution));
        cudaFree(reinterpret_cast<void*>(storage.last_hidden));
        cudaFree(reinterpret_cast<void*>(storage.router_state));
    }
    ~Bank() { release(); }
    tp::abi::FrontierView view(const tp::abi::FrontierView& meta = {}) const {
        auto v = meta;
        v.recurrent = storage.recurrent; v.convolution = storage.convolution;
        v.last_hidden = storage.last_hidden; v.router_state = storage.router_state;
        return v;
    }
};
// Synthetic state-transition math belongs exclusively in this test. No model
// operators or kernel launches live in clock/.
__global__ void initialize_state(float* recurrent, std::size_t count) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += std::size_t{gridDim.x} * blockDim.x)
        recurrent[i] = float((i % 101) + 1) * 0.015625f;
}
__global__ void synthetic_step(float* recurrent, std::size_t count, std::uint16_t* conv,
    std::size_t channels, std::uint16_t* hidden, std::size_t hidden_count, unsigned token) {
    const auto start = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
    const auto stride = std::size_t{gridDim.x} * blockDim.x;
    for (auto i = start; i < count; i += stride) {
        const float alpha = ((token + i) % 3 == 0) ? 0.5f : 0.75f;
        const float u = float(token % 23 + 1) * 0.0625f;
        const float k = float(i % 17 + 1) * 0.03125f;
        recurrent[i] = alpha * recurrent[i] + u * k;
    }
    for (auto i = start; i < channels; i += stride) {
        // Full geometry is [24,3,8192]; small stress geometry uses one layer.
        const auto width = channels >= 8192 ? std::size_t{8192} : channels;
        const auto offset = (i / width) * 3 * width + i % width;
        conv[offset] = conv[offset + width];
        conv[offset + width] = conv[offset + 2 * width];
        conv[offset + 2 * width] = static_cast<std::uint16_t>(0x3f00u + (token * 13 + i) % 127);
    }
    for (auto i = start; i < hidden_count; i += stride)
        hidden[i] = static_cast<std::uint16_t>((unsigned(hidden[i]) * 3 + token * 7 + i) & 0xffffu);
}
void reset(const FrontierBankGeometry& g, const tp::abi::FrontierView& v, cudaStream_t s) {
    initialize_state<<<256, 256, 0, s>>>(reinterpret_cast<float*>(v.recurrent), g.recurrent_bytes / 4);
    gpu(cudaGetLastError());
    gpu(cudaMemsetAsync(reinterpret_cast<void*>(v.convolution), 0x3f, g.conv_bytes, s));
    gpu(cudaMemsetAsync(reinterpret_cast<void*>(v.last_hidden), 0x40, g.last_hidden_bytes, s));
    if (g.router_state_bytes)
        gpu(cudaMemsetAsync(reinterpret_cast<void*>(v.router_state), 0x5a, g.router_state_bytes, s));
}
Status steps(const FrontierBankGeometry& g, std::uint32_t length,
    tp::abi::FrontierView& v, cudaStream_t s, std::uint32_t first_token) {
    for (std::uint32_t i = 0; i < length; ++i) {
        const auto token = first_token + i;
        synthetic_step<<<256, 256, 0, s>>>(reinterpret_cast<float*>(v.recurrent), g.recurrent_bytes / 4,
            reinterpret_cast<std::uint16_t*>(v.convolution), g.conv_bytes / 6,
            reinterpret_cast<std::uint16_t*>(v.last_hidden), g.last_hidden_bytes / 2, token);
        auto status = Status::cuda(cudaGetLastError(), "synthetic step");
        if (!status) return status;
        ++v.rope.temporal; ++v.rope.position_delta;
        v.grammar_state = (v.grammar_state * 31 + token) & 0xffffu;
        v.predicted_motor.cursor_x += static_cast<std::int32_t>(token % 5 + 1);
        ++v.predicted_motor.last_event_seq;
    }
    return {};
}
void equal_bytes(tp::abi::DeviceAddr a, tp::abi::DeviceAddr b, std::size_t count,
    cudaStream_t s, const char* label) {
    if (!count) return;
    std::vector<unsigned char> first(count), second(count);
    gpu(cudaMemcpyAsync(first.data(), reinterpret_cast<void*>(a), count, cudaMemcpyDeviceToHost, s));
    gpu(cudaMemcpyAsync(second.data(), reinterpret_cast<void*>(b), count, cudaMemcpyDeviceToHost, s));
    gpu(cudaStreamSynchronize(s));
    check(std::memcmp(first.data(), second.data(), count) == 0, label);
}
void equal_frontier(const FrontierBankGeometry& g, const tp::abi::FrontierView& a,
    const tp::abi::FrontierView& b, cudaStream_t s) {
    equal_bytes(a.recurrent, b.recurrent, g.recurrent_bytes, s, "bit-exact recurrent");
    equal_bytes(a.convolution, b.convolution, g.conv_bytes, s, "bit-exact causal conv tail");
    equal_bytes(a.last_hidden, b.last_hidden, g.last_hidden_bytes, s, "bit-exact last_hidden");
    equal_bytes(a.router_state, b.router_state, g.router_state_bytes, s, "bit-exact router state");
    check(std::memcmp(&a.rope, &b.rope, sizeof(a.rope)) == 0, "all RoPE metadata");
    check(std::memcmp(&a.predicted_motor, &b.predicted_motor, sizeof(a.predicted_motor)) == 0,
          "all predicted motor metadata");
    check(a.epoch == b.epoch && a.tape_pos == b.tape_pos && a.grammar_state == b.grammar_state,
          "epoch/tape/grammar metadata");
}
tp::abi::FrontierView initial_meta() {
    tp::abi::FrontierView m{};
    m.epoch = 17; m.tape_pos = 101; m.grammar_state = 73;
    m.rope = {99, 13, 27, -4};
    m.predicted_motor = {{1, 2, 4, 8}, 19, -7, 3, 5, 31, 0x1234};
    return m;
}
void transactions(const FrontierBankGeometry& g, Bank& a, Bank& b, Bank& truth, cudaStream_t s) {
    check(g.recurrent_bytes == 50331648 && g.conv_bytes == 1179648 && g.last_hidden_bytes == 8192,
          "full OpenSkydive bank geometry");
    unsigned combinations = 0;
    for (unsigned length = 1; length <= 8; ++length) {
        for (unsigned accepted = 0; accepted <= length; ++accepted) {
            ShadowTransactionManager manager;
            const auto meta = initial_meta();
            auto expected = truth.view(meta);
            ok(manager.initialize(g, a.storage, b.storage, meta));
            reset(g, manager.canonical_frontier(), s); reset(g, expected, s);
            ok(manager.begin_transaction(s));
            check(manager.current_transaction().phase == TxPhase::Open &&
                  manager.current_transaction().transaction_id == 1, "Open transaction identity");
            ok(steps(g, length, manager.shadow_frontier(), s, 7));
            ok(manager.propose(length));
            if ((length + accepted) % 2) ok(manager.verify(accepted));
            const auto before = manager.stats();
            unsigned replayed = 0;
            ok(manager.commit_transaction(accepted,
                [&](std::uint32_t n, tp::abi::FrontierView& v, cudaStream_t stream) {
                    replayed += n;
                    return steps(g, n, v, stream, 7);
                }, s));
            ok(steps(g, accepted, expected, s, 7));
            if (accepted) { ++expected.epoch; expected.tape_pos += accepted; }
            equal_frontier(g, manager.canonical_frontier(), expected, s);
            const bool partial = accepted > 0 && accepted < length;
            check(manager.stats().d2d_bank_copies - before.d2d_bank_copies == unsigned(partial),
                  "commit D2D bank copy count");
            check(replayed == (partial ? accepted : 0), "exact accepted replay prefix");
            check(manager.stats().begins == 1 && manager.stats().aborts == unsigned(!accepted) &&
                  manager.stats().fast_publishes == unsigned(accepted == length) &&
                  manager.stats().partial_replays == unsigned(partial), "transaction statistics");
            const auto& tx = manager.current_transaction();
            check(tx.phase == (accepted ? TxPhase::Committed : TxPhase::Aborted) &&
                  tx.accepted_len == accepted && tx.materialized_len == accepted, "terminal transaction");
            const auto& canonical = manager.canonical_frontier();
            check(canonical.recurrent_bank == unsigned(accepted != 0) &&
                  canonical.conv_bank == canonical.recurrent_bank &&
                  canonical.recurrent == (accepted ? b.storage.recurrent : a.storage.recurrent) &&
                  canonical.convolution == (accepted ? b.storage.convolution : a.storage.convolution) &&
                  canonical.last_hidden == (accepted ? b.storage.last_hidden : a.storage.last_hidden),
                  "canonical bank identities and addresses");
            ++combinations;
            std::cout << "[PASS] O5 L=" << length << " a=" << accepted
                      << " full-bank bit-exact copies=" << unsigned(partial) << '\n';
        }
    }
    check(combinations == 44, "44 acceptance combinations");
    ShadowTransactionManager manager;
    auto expected = truth.view(initial_meta());
    ok(manager.initialize(g, a.storage, b.storage, initial_meta()));
    reset(g, manager.canonical_frontier(), s); reset(g, expected, s);
    const unsigned lengths[] = {5, 3, 4, 7, 2};
    const unsigned accepts[] = {2, 0, 4, 3, 0};
    unsigned bank = 0;
    for (unsigned i = 0; i < 5; ++i) {
        const auto token = expected.tape_pos + 1;
        ok(manager.begin_transaction(s));
        check(manager.current_transaction().transaction_id == i + 1, "monotonic transaction ids");
        ok(steps(g, lengths[i], manager.shadow_frontier(), s, token));
        ok(manager.propose(lengths[i])); ok(manager.verify(accepts[i]));
        ok(manager.commit_transaction(accepts[i], [&](unsigned n, auto& v, auto stream) {
            return steps(g, n, v, stream, token);
        }, s));
        ok(steps(g, accepts[i], expected, s, token));
        if (accepts[i]) { ++expected.epoch; expected.tape_pos += accepts[i]; bank ^= 1; }
        equal_frontier(g, manager.canonical_frontier(), expected, s);
        check(manager.canonical_frontier().recurrent_bank == bank, "chained bank alternation");
    }
    std::cout << "[PASS] O5 chained partial -> abort -> full -> partial -> abort\n";
    // Invalid lifecycle operations must not disturb the canonical snapshot.
    check(!manager.propose(1), "propose from terminal blocked");
    for (unsigned phase = 0; phase < 3; ++phase) {
        ok(manager.begin_transaction(s));
        check(!manager.begin_transaction(s), "nested begin blocked");
        check(!manager.propose(0), "zero proposal blocked");
        ok(steps(g, 3, manager.shadow_frontier(), s, 29));
        if (phase > 0) ok(manager.propose(3));
        if (phase > 1) {
            check(!manager.verify(4), "overaccept verify blocked");
            ok(manager.verify(2));
            check(!manager.commit_transaction(1, {}, s), "verified accept mismatch blocked");
        }
        ok(manager.abort_transaction());
        equal_frontier(g, manager.canonical_frontier(), expected, s);
    }
    for (unsigned fault = 0; fault < 3; ++fault) {
        ok(manager.begin_transaction(s));
        ok(steps(g, 4, manager.shadow_frontier(), s, 41)); ok(manager.propose(4));
        ReplayCallback replay;
        if (fault) replay = [&](unsigned, auto& v, auto stream) -> Status {
            ok(steps(g, 1, v, stream, 41));
            if (fault == 2) throw std::runtime_error("injected replay failure");
            return {StatusCode::kInvalidState, "injected replay failure"};
        };
        check(!manager.commit_transaction(2, replay, s), "failed replay status");
        check(manager.current_transaction().phase == TxPhase::Aborted, "failed replay aborts");
        equal_frontier(g, manager.canonical_frontier(), expected, s);
    }
    std::cout << "[PASS] O5 lifecycle validation + all abort phases + missing/failed/throwing replay\n";
}

tp::abi::Transaction committed(std::uint64_t id) {
    tp::abi::Transaction tx{};
    tx.transaction_id = id; tx.base_epoch = id; tx.proposed_len = tx.accepted_len = tx.materialized_len = 1;
    tx.phase = TxPhase::Committed;
    return tx;
}
tp::abi::ActionPacket packet_for(const tp::abi::ExecutionReceipt& receipt, int dx = 0, int dy = 0) {
    tp::abi::ActionPacket packet{};
    packet.receipt_id = receipt.receipt_id; packet.transaction_id = receipt.transaction_id;
    packet.dx = dx; packet.dy = dy;
    return packet;
}
void receipt_tests() {
    ReceiptManager manager;
    MockActuator actuator;
    tp::abi::ExecutionReceipt receipt{};
    tp::abi::MotorState expected{};
    ReconcileResult result{};
    auto tx = committed(1); tx.phase = TxPhase::Aborted;
    ok(manager.propose_receipt(tx, 7, 0, 1, expected, 1, receipt));
    check(receipt.phase == RPhase::Rejected, "aborted proposal rejected");
    check(!manager.dispatch_command(receipt.receipt_id, 0, tx, packet_for(receipt), actuator, 2),
          "aborted transaction dispatch blocked");
    check(actuator.total_dispatch_calls() == 0, "zero aborted side effects");
    tx = committed(2); tx.phase = TxPhase::Proposed;
    ok(manager.propose_receipt(tx, 7, 0, 1, expected, 1, receipt));
    check(!manager.dispatch_command(receipt.receipt_id, 0, tx, packet_for(receipt), actuator, 2),
          "uncommitted transaction dispatch blocked");
    check(manager.find(receipt.receipt_id)->phase == RPhase::Rejected &&
          actuator.total_dispatch_calls() == 0, "uncommitted rejected without effects");
    ok(manager.propose_receipt(tx, 7, 0, 1, expected, 1, receipt));
    ok(manager.reject_for_aborted_tx(receipt.receipt_id));
    check(actuator.total_dispatch_calls() == 0, "explicit rejection no effects");
    tx = committed(3);
    expected.cursor_x = 6; expected.cursor_y = -4; expected.last_event_seq = 2;
    ok(manager.propose_receipt(tx, 10, 3, 2, expected, 4, receipt));
    auto packet = packet_for(receipt, 3, -2);
    auto wrong = packet; ++wrong.transaction_id;
    check(!manager.dispatch_command(receipt.receipt_id, 3, tx, wrong, actuator, 5), "packet provenance");
    check(!manager.dispatch_command(receipt.receipt_id, 2, tx, packet, actuator, 5), "command span");
    ok(manager.dispatch_command(receipt.receipt_id, 3, tx, packet, actuator, 5));
    check(manager.find(receipt.receipt_id)->phase == RPhase::Dispatching &&
          manager.find(receipt.receipt_id)->acknowledged_count == 1, "multi-command dispatching");
    ok(manager.dispatch_command(receipt.receipt_id, 3, tx, packet, actuator, 6));
    ok(manager.dispatch_command(receipt.receipt_id, 4, tx, packet, actuator, 7));
    ok(manager.dispatch_command(receipt.receipt_id, 4, tx, packet, actuator, 8));
    check(manager.find(receipt.receipt_id)->phase == RPhase::Dispatched &&
          manager.find(receipt.receipt_id)->acknowledged_count == 2 &&
          actuator.total_dispatch_calls() == 2 && manager.deduplicated_count() == 2 &&
          actuator.duplicate_dispatch_calls() == 0, "idempotent multi-command dedup");
    ok(manager.reconcile_receipt(receipt.receipt_id, actuator.query_observed_state(), 11, 9, result));
    check(result.matched && result.frame_evidence_fresh &&
          manager.find(receipt.receipt_id)->reconciled_ns == 9, "normal reconcile");
    check(!manager.dispatch_command(receipt.receipt_id, 3, tx, packet, actuator, 10), "reconciled blocked");
    std::cout << "[PASS] O7 aborted/uncommitted rejection + provenance + multi-command idempotency\n";
    for (auto mode : {MockActuator::FaultMode::kTimeout, MockActuator::FaultMode::kPartialAck}) {
        ++tx.transaction_id;
        actuator.set_fault_mode(mode, 1);
        ok(manager.propose_receipt(tx, 20, 0, 1, expected, 11, receipt));
        packet = packet_for(receipt, 1, 1);
        check(!manager.dispatch_command(receipt.receipt_id, 0, tx, packet, actuator, 12), "uncertain dispatch");
        check(manager.find(receipt.receipt_id)->phase == RPhase::Unknown, "uncertain enters Unknown");
        const auto calls = actuator.total_dispatch_calls();
        for (unsigned retry = 0; retry < 5; ++retry) {
            auto status = manager.dispatch_command(receipt.receipt_id, 0, tx, packet, actuator, 13 + retry);
            check(status.code() == StatusCode::kInvalidState, "Unknown retry InvalidState");
        }
        check(actuator.total_dispatch_calls() == calls, "Unknown zero blind resends");
        ok(manager.reconcile_receipt(receipt.receipt_id, actuator.query_observed_state(), 21, 20, result));
        check(manager.find(receipt.receipt_id)->phase == RPhase::Reconciled, "Unknown reconciled");
        std::cout << "[PASS] O7 " << (mode == MockActuator::FaultMode::kTimeout ? "timeout" : "partial ack")
                  << " -> Unknown -> 5 blocked retries -> Reconciled\n";
    }
    actuator.set_fault_mode(MockActuator::FaultMode::kFailed);
    ok(manager.propose_receipt(tx, 1, 0, 1, expected, 1, receipt));
    check(!manager.dispatch_command(receipt.receipt_id, 0, tx, packet_for(receipt), actuator, 2), "failed dispatch");
    check(manager.find(receipt.receipt_id)->phase == RPhase::Failed, "failed phase");
    const auto calls = actuator.total_dispatch_calls();
    check(!manager.dispatch_command(receipt.receipt_id, 0, tx, packet_for(receipt), actuator, 3), "failed retry blocked");
    check(actuator.total_dispatch_calls() == calls, "failed zero resend");
    // Every key word, including bit 255, plus cursor/buttons/modifier divergence.
    receipt = {}; receipt.source_frame_id = 30;
    auto observed = receipt.expected;
    for (unsigned word = 0; word < 4; ++word) {
        receipt.expected.pressed_keys[word] = std::uint64_t{1} << 17;
        observed.pressed_keys[word] = std::uint64_t{1} << 63;
    }
    observed.cursor_x = 9; observed.cursor_y = -11;
    observed.mouse_buttons = 5; observed.modifiers = 3;
    result = Reconciler::reconcile(receipt, observed, 30);
    check(!result.matched && !result.frame_evidence_fresh && result.cursor_dx == 9 && result.cursor_dy == -11 &&
          result.mouse_buttons_diff == 5 && result.modifiers_diff == 3 && result.plan.size() == 12,
          "all divergence fields and stale evidence");
    for (unsigned word = 0; word < 4; ++word) {
        check(result.stuck_keys[word] == (std::uint64_t{1} << 63) &&
              result.missing_keys[word] == (std::uint64_t{1} << 17), "key difference masks");
        check(std::any_of(result.plan.begin(), result.plan.end(), [word](const auto& action) {
            return action.kind == CompensationKind::kReleaseStuckKey && action.key_or_mask == word * 64 + 63;
        }), "concrete stuck-key release");
        check(std::any_of(result.plan.begin(), result.plan.end(), [word](const auto& action) {
            return action.kind == CompensationKind::kPressMissingKey && action.key_or_mask == word * 64 + 17;
        }), "concrete missing-key press");
    }
    for (auto kind : {CompensationKind::kSyncCursorDrift, CompensationKind::kSyncMouseButtons,
                      CompensationKind::kSyncModifiers, CompensationKind::kInjectObservedState})
        check(std::count_if(result.plan.begin(), result.plan.end(), [kind](const auto& action) {
            return action.kind == kind;
        }) == 1, "concrete compensation entry");
    check(std::memcmp(&result.resolved_motor_state, &observed, sizeof(observed)) == 0, "authoritative observed injection");
    check(Reconciler::reconcile(receipt, observed, 31).frame_evidence_fresh, "fresh frame evidence");
    check(!Reconciler::reconcile(receipt, observed, 29).frame_evidence_fresh, "older frame evidence");
    result = Reconciler::reconcile(receipt, receipt.expected, 31);
    check(result.matched && result.plan.empty(), "matching state no compensation");
    std::cout << "[PASS] O7 failure blocking + all compensation kinds + 256-key masks + stale/fresh evidence\n";
    ReceiptManager bounded(2);
    tx = committed(90); actuator.set_fault_mode(MockActuator::FaultMode::kTimeout);
    for (unsigned i = 0; i < 2; ++i) {
        ok(bounded.propose_receipt(tx, 1, 0, 1, expected, 1, receipt));
        check(!bounded.dispatch_command(receipt.receipt_id, 0, tx, packet_for(receipt), actuator, 2), "capacity unknown");
    }
    bounded.prune_reconciled(0);
    check(bounded.retained_count() == 2, "Unknown never pruned");
    check(bounded.propose_receipt(tx, 1, 0, 1, expected, 1, receipt).code() == StatusCode::kInsufficientMemory,
          "bounded backpressure");
    manager.prune_reconciled(0);
    check(manager.retained_count() == 0 && manager.retained_attempt_count() == 0, "terminal cleanup frees dedup records");
    std::cout << "[PASS] O7 bounded backpressure + Unknown retention + terminal cleanup\n";
}
void stress(cudaStream_t s) {
    FrontierBankGeometry g;
    g.recurrent_bytes = 256 * sizeof(float); g.conv_bytes = 32 * 3 * 2;
    g.last_hidden_bytes = 64 * 2; g.router_state_bytes = 64;
    Bank a(g), b(g), truth(g);
    ShadowTransactionManager manager;
    ok(manager.initialize(g, a.storage, b.storage, initial_meta()));
    auto expected_frontier = truth.view(initial_meta());
    reset(g, manager.canonical_frontier(), s); reset(g, expected_frontier, s);
    ReceiptManager receipts(32);
    MockActuator actuator(128);
    std::uint64_t aborted = 0, timeout = 0, partial_ack = 0, drift = 0, actual_calls = 0;
    std::uint64_t duplicate_probes = 0, previous_id = 0;
    std::size_t peak_receipts = 0, peak_attempts = 0;
    for (unsigned i = 0; i < 10000; ++i) {
        const unsigned kind = i % 10;
        const unsigned accepted = kind == 0 ? 0 : (i % 3 == 0 ? 1 : 2);
        const unsigned token = i % 100 + 1;
        const auto before_epoch = manager.canonical_frontier().epoch;
        const auto before_tape = manager.canonical_frontier().tape_pos;
        ok(manager.begin_transaction(s));
        ok(steps(g, 2, manager.shadow_frontier(), s, token));
        ok(manager.propose(2)); ok(manager.verify(accepted));
        ok(manager.commit_transaction(accepted, [&](unsigned n, auto& v, auto stream) {
            return steps(g, n, v, stream, token);
        }, s));
        ok(steps(g, accepted, expected_frontier, s, token));
        if (accepted) { ++expected_frontier.epoch; expected_frontier.tape_pos += accepted; }
        check(manager.canonical_frontier().epoch == before_epoch + unsigned(accepted != 0) &&
              manager.canonical_frontier().tape_pos == before_tape + accepted, "stress timeline");
        const auto tx = manager.current_transaction();
        tp::abi::ExecutionReceipt receipt{};
        const auto expected = manager.canonical_frontier().predicted_motor;
        ok(receipts.propose_receipt(tx, i, 0, 1, expected, i * 10 + 1, receipt));
        check(receipt.receipt_id > previous_id, "monotonic receipt ids after pruning");
        previous_id = receipt.receipt_id;
        auto observed = actuator.query_observed_state();
        // Keep this mock command's event sequence aligned with model token steps.
        observed.last_event_seq = expected.last_event_seq ? expected.last_event_seq - 1 : 0;
        actuator.set_observed_state(observed);
        auto packet = packet_for(receipt, expected.cursor_x - observed.cursor_x, expected.cursor_y - observed.cursor_y);
        actuator.set_fault_mode(kind == 1 ? MockActuator::FaultMode::kTimeout :
            kind == 2 ? MockActuator::FaultMode::kPartialAck : MockActuator::FaultMode::kNormal, 1);
        actuator.set_cursor_drift(kind == 3 ? 3 : 0, kind == 3 ? -2 : 0);
        const std::uint64_t stuck[4] = {kind == 3 ? 8ull : 0ull, 0, 0, 0};
        const std::uint64_t missing[4] = {kind == 3 ? 1ull : 0ull, 0, 0, 0};
        actuator.set_key_faults(stuck, missing);
        actuator.set_mouse_button_drift(kind == 3 ? 4 : 0);
        actuator.set_modifier_drift(kind == 3 ? 2 : 0);
        const auto calls_before = actuator.total_dispatch_calls();
        auto status = receipts.dispatch_command(receipt.receipt_id, 0, tx, packet, actuator, i * 10 + 2);
        if (!accepted) {
            ++aborted;
            check(!status && receipts.find(receipt.receipt_id)->phase == RPhase::Rejected &&
                  actuator.total_dispatch_calls() == calls_before, "stress zero aborted side effects");
        } else {
            ++actual_calls;
            check(actuator.total_dispatch_calls() == calls_before + 1, "exactly one physical dispatch");
            if (kind == 1 || kind == 2) {
                if (kind == 1) ++timeout; else ++partial_ack;
                check(!status && receipts.find(receipt.receipt_id)->phase == RPhase::Unknown, "stress Unknown");
                for (unsigned retry = 0; retry < 5; ++retry)
                    check(receipts.dispatch_command(receipt.receipt_id, 0, tx, packet, actuator,
                        i * 10 + 3).code() == StatusCode::kInvalidState, "stress blind resend blocked");
            } else {
                ok(status);
                ok(receipts.dispatch_command(receipt.receipt_id, 0, tx, packet, actuator, i * 10 + 3));
                ++duplicate_probes;
            }
            check(actuator.total_dispatch_calls() == calls_before + 1, "probe zero physical resends");
            ReconcileResult result{};
            observed = actuator.query_observed_state();
            ok(receipts.reconcile_receipt(receipt.receipt_id, observed, i + 1, i * 10 + 4, result));
            check(result.frame_evidence_fresh && receipts.find(receipt.receipt_id)->phase == RPhase::Reconciled,
                  "stress fresh reconciliation");
            check(std::memcmp(&result.resolved_motor_state, &observed, sizeof(observed)) == 0,
                  "stress authoritative state");
            if (kind == 3) {
                ++drift;
                check(!result.matched && result.cursor_dx == 3 && result.cursor_dy == -2 &&
                      result.stuck_keys[0] == 8 && result.missing_keys[0] == 1 &&
                      result.mouse_buttons_diff == 4 && result.modifiers_diff == 2 && result.plan.size() == 6,
                      "stress drift compensation");
            } else if (kind != 1) check(result.matched, "stress normal/partial observed match");
        }
        peak_receipts = std::max(peak_receipts, receipts.retained_count());
        peak_attempts = std::max(peak_attempts, receipts.retained_attempt_count());
        const auto old_id = receipt.receipt_id > 17 ? receipt.receipt_id - 17 : 0;
        receipts.prune_reconciled(16);
        check(receipts.retained_count() <= 16 && receipts.retained_attempt_count() <= 16 &&
              actuator.history().size() <= 128, "bounded continuous-run memory");
        if (old_id) check(!receipts.find(old_id), "pruned receipt gone");
    }
    equal_frontier(g, manager.canonical_frontier(), expected_frontier, s);
    check(aborted == 1000 && timeout == 1000 && partial_ack == 1000 && drift == 1000 && actual_calls == 9000,
          "stress category totals");
    check(actuator.total_dispatch_calls() == 9000 && actuator.duplicate_dispatch_calls() == 0 &&
          receipts.deduplicated_count() == duplicate_probes && duplicate_probes == 7000,
          "stress exactly-once totals");
    receipts.prune_reconciled(0);
    check(receipts.retained_count() == 0 && receipts.retained_attempt_count() == 0, "stress final memory cleanup");
    std::cout << "[PASS] O7 10000-step GPU/host stress: dispatches=9000 aborts=1000 timeouts=1000"
                 " partial_acks=1000 drift_compensations=1000 duplicate_probes=7000"
                 " blocked_blind_retries=10000 duplicate_dispatches=0 aborted_side_effects=0\n";
    std::cout << "[PASS] O7 memory: peak_receipts=" << peak_receipts << " peak_attempt_records=" << peak_attempts
              << " retained_limit=16 mock_history_limit=128 final_receipts=0 final_attempt_records=0\n";
    std::cout << "[PASS] optional router state D2D + stress final bank bit-exact sequential comparison\n";
}
} // namespace
int main() {
    try {
        Stream stream;
        {
            FrontierBankGeometry geometry;
            Bank a(geometry), b(geometry), truth(geometry);
            std::cout << "[SUITE 1] Full 48 MiB recurrent + 1179648 B conv + 8192 B hidden per bank\n";
            transactions(geometry, a, b, truth, stream.value);
        }
        std::cout << "[SUITE 2] ExecutionReceipt / MockActuator / Reconciler O7\n";
        receipt_tests();
        stress(stream.value);
        gpu(cudaStreamSynchronize(stream.value));
        std::cout << "[RESULT] 100% PASS: 44/44 accept combinations; chained/lifecycle/replay failures;"
                     " all O7 tests; 10000/10000 stress steps; checks=" << checks << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] " << error.what() << " after checks=" << checks << '\n';
        return 1;
    }
}
