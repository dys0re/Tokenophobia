#include "clock/transaction/shadow_tx.hpp"
#include <limits>

namespace tp::clock {
namespace {
using tp::host::Status;
using tp::host::StatusCode;
using Phase = tp::abi::TransactionPhase;
Status invalid(const char* message) { return {StatusCode::kInvalidState, message}; }
bool active(Phase p) { return p != Phase::Empty && p != Phase::Committed && p != Phase::Aborted; }
}
Status ShadowTransactionManager::initialize(const FrontierBankGeometry& g,
    FrontierBankStorage a, FrontierBankStorage b, const tp::abi::FrontierView& meta) {
    if (active(tx_.phase)) return invalid("initialize during transaction");
    const tp::abi::DeviceAddr addresses[] = {a.recurrent, a.convolution, a.last_hidden,
        a.router_state, b.recurrent, b.convolution, b.last_hidden, b.router_state};
    const std::size_t sizes[] = {g.recurrent_bytes, g.conv_bytes, g.last_hidden_bytes,
        g.router_state_bytes};
    for (unsigned i = 0; i < 8; ++i) {
        const auto size = sizes[i % 4];
        if (!size) continue;
        if (!addresses[i] || addresses[i] > std::numeric_limits<std::uint64_t>::max() - size)
            return {StatusCode::kInvalidArgument, "invalid bank range"};
        for (unsigned j = 0; j < i; ++j) {
            if (sizes[j % 4] && addresses[i] < addresses[j] + sizes[j % 4] &&
                addresses[j] < addresses[i] + size)
                return {StatusCode::kInvalidArgument, "overlapping bank storage"};
        }
    }
    geometry_ = g;
    canonical_bank_ = 0;
    for (unsigned i = 0; i < 2; ++i) {
        bank_[i] = meta;
        bank_[i].recurrent = addresses[i * 4];
        bank_[i].convolution = addresses[i * 4 + 1];
        bank_[i].last_hidden = addresses[i * 4 + 2];
        bank_[i].router_state = addresses[i * 4 + 3];
        bank_[i].recurrent_bank = bank_[i].conv_bank = i;
    }
    tx_ = {};
    stats_ = {};
    initialized_ = true;
    return {};
}
void ShadowTransactionManager::restore_metadata() {
    auto& dst = shadow_frontier();
    const auto& src = canonical_frontier();
    dst.rope = src.rope;
    dst.predicted_motor = src.predicted_motor;
    dst.epoch = src.epoch;
    dst.tape_pos = src.tape_pos;
    dst.grammar_state = src.grammar_state;
}
Status ShadowTransactionManager::copy_bank(cudaStream_t stream) {
    const auto& src = canonical_frontier();
    const auto& dst = shadow_frontier();
    const tp::abi::DeviceAddr from[] = {src.recurrent, src.convolution, src.last_hidden, src.router_state};
    const tp::abi::DeviceAddr to[] = {dst.recurrent, dst.convolution, dst.last_hidden, dst.router_state};
    const std::size_t bytes[] = {geometry_.recurrent_bytes, geometry_.conv_bytes,
        geometry_.last_hidden_bytes, geometry_.router_state_bytes};
    for (unsigned i = 0; i < 4; ++i) {
        if (!bytes[i]) continue;
        auto status = Status::cuda(cudaMemcpyAsync(reinterpret_cast<void*>(to[i]),
            reinterpret_cast<const void*>(from[i]), bytes[i], cudaMemcpyDeviceToDevice, stream), "copy frontier bank");
        if (!status) return status;
    }
    ++stats_.d2d_bank_copies; // One complete bank copy, independent of component count.
    restore_metadata();
    return {};
}
Status ShadowTransactionManager::begin_transaction(cudaStream_t stream) {
    if (!initialized_ || active(tx_.phase)) return invalid("begin requires idle initialized manager");
    if (!next_id_) return invalid("transaction ids exhausted");
    auto status = copy_bank(stream);
    if (!status) return status;
    stream_ = stream;
    tx_ = {};
    tx_.transaction_id = next_id_++;
    tx_.base_epoch = canonical_frontier().epoch;
    tx_.base_tape_pos = canonical_frontier().tape_pos;
    tx_.shadow_bank = 1 - canonical_bank_;
    tx_.root_node = tx_.accepted_leaf = tp::abi::kRootNode;
    tx_.phase = Phase::Open;
    ++stats_.begins;
    return {};
}
Status ShadowTransactionManager::propose(std::uint32_t length) {
    if (tx_.phase != Phase::Open) return invalid("propose requires Open");
    if (!length || length > std::numeric_limits<std::uint32_t>::max() - tx_.base_tape_pos ||
        tx_.base_epoch == std::numeric_limits<tp::abi::Epoch>::max())
        return {StatusCode::kInvalidArgument, "invalid proposal length or exhausted timeline"};
    tx_.proposed_len = length;
    tx_.phase = Phase::Proposed;
    return {};
}
Status ShadowTransactionManager::verify(std::uint32_t length) {
    if (tx_.phase != Phase::Proposed) return invalid("verify requires Proposed");
    if (length > tx_.proposed_len) return {StatusCode::kInvalidArgument, "accept exceeds proposal"};
    tx_.accepted_len = length;
    tx_.phase = Phase::Verified;
    return {};
}
Status ShadowTransactionManager::abort_transaction() {
    if (tx_.phase != Phase::Open && tx_.phase != Phase::Proposed &&
        tx_.phase != Phase::Verified && tx_.phase != Phase::Committing)
        return invalid("abort requires active transaction");
    tx_.phase = Phase::Aborted;
    tx_.accepted_len = tx_.materialized_len = 0;
    ++stats_.aborts;
    return {};
}
Status ShadowTransactionManager::commit_transaction(std::uint32_t length,
    const ReplayCallback& replay, cudaStream_t stream) {
    if (tx_.phase != Phase::Proposed && tx_.phase != Phase::Verified)
        return invalid("commit requires Proposed or Verified");
    if (stream != stream_) return invalid("commit must use begin stream");
    if (length > tx_.proposed_len || (tx_.phase == Phase::Verified && length != tx_.accepted_len))
        return {StatusCode::kInvalidArgument, "invalid accepted prefix"};
    if (!length) return abort_transaction();
    tx_.phase = Phase::Committing;
    if (length < tx_.proposed_len) {
        if (!replay) {
            abort_transaction();
            return {StatusCode::kInvalidArgument, "partial accept requires replay"};
        }
        auto status = copy_bank(stream);
        if (!status) { abort_transaction(); return status; }
        ++stats_.partial_replays;
        // Callback exceptions cannot leave a half-committed transaction.
        try { status = replay(length, shadow_frontier(), stream); }
        catch (...) {
            abort_transaction();
            return invalid("replay threw an exception");
        }
        if (!status) { abort_transaction(); return status; }
    } else {
        ++stats_.fast_publishes;
    }
    canonical_bank_ = tx_.shadow_bank;
    bank_[canonical_bank_].epoch = tx_.base_epoch + 1;
    bank_[canonical_bank_].tape_pos = tx_.base_tape_pos + length;
    tx_.accepted_len = tx_.materialized_len = length;
    tx_.phase = Phase::Committed;
    return {};
}
} // namespace tp::clock
