#include "clock/transaction/shadow_tx.hpp"
#include <limits>

namespace tp::clock {
namespace {
using tp::host::Status;
using tp::host::StatusCode;
using Phase = tp::abi::TransactionPhase;
Status invalid(const char* message) { return {StatusCode::kInvalidState, message}; }
bool active(Phase p) { return p != Phase::Empty && p != Phase::Committed && p != Phase::Aborted; }
using tp::abi::FrontierView;
FrontierBankStorage storage(const FrontierView& view) {
    return {view.recurrent, view.convolution, view.last_hidden, view.router_state};
}
void assign_storage(FrontierView& view, FrontierBankStorage bank, unsigned index) {
    view.recurrent = bank.recurrent;
    view.convolution = bank.convolution;
    view.last_hidden = bank.last_hidden;
    view.router_state = bank.router_state;
    view.recurrent_bank = view.conv_bank = index;
}
Status validate_storage(const FrontierBankGeometry& g, FrontierBankStorage a,
    FrontierBankStorage b, const FrontierBankStorage* anchor = nullptr) {
    const auto c = anchor ? *anchor : FrontierBankStorage{};
    const tp::abi::DeviceAddr addresses[] = {a.recurrent, a.convolution, a.last_hidden,
        a.router_state, b.recurrent, b.convolution, b.last_hidden, b.router_state,
        c.recurrent, c.convolution, c.last_hidden, c.router_state};
    const std::size_t sizes[] = {g.recurrent_bytes, g.conv_bytes, g.last_hidden_bytes, g.router_state_bytes};
    for (unsigned i = 0; i < (anchor ? 12u : 8u); ++i) {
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
    return {};
}
}
Status ShadowTransactionManager::initialize(const FrontierBankGeometry& g,
    FrontierBankStorage a, FrontierBankStorage b, const FrontierView& meta) {
    if (active(tx_.phase)) return invalid("initialize during transaction");
    auto status = validate_storage(g, a, b);
    if (!status) return status;
    geometry_ = g;
    canonical_bank_ = 0;
    bank_[0] = bank_[1] = meta;
    assign_storage(bank_[0], a, 0);
    assign_storage(bank_[1], b, 1);
    anchor_ = {};
    has_anchor_storage_ = anchor_valid_ = false;
    tx_ = {};
    stats_ = {};
    initialized_ = true;
    return {};
}
Status ShadowTransactionManager::initialize_anchor(FrontierBankStorage anchor) {
    if (!initialized_ || active(tx_.phase)) return invalid("anchor setup requires idle initialized manager");
    auto status = validate_storage(geometry_, storage(bank_[0]), storage(bank_[1]), &anchor);
    if (!status) return status;
    assign_storage(anchor_, anchor, 2);
    has_anchor_storage_ = true;
    anchor_valid_ = false;
    return {};
}
Status ShadowTransactionManager::checkpoint_anchor(cudaStream_t stream) {
    if (!initialized_ || !has_anchor_storage_ || active(tx_.phase))
        return invalid("checkpoint requires idle manager with anchor storage");
    clear_anchor();
    auto status = copy_bank(canonical_frontier(), anchor_, stream);
    if (!status) return status;
    anchor_valid_ = true;
    ++stats_.anchor_checkpoints;
    return {};
}
Status ShadowTransactionManager::rollback_anchor(cudaStream_t stream) {
    if (!initialized_ || !has_anchor_storage_ || !has_anchor() || active(tx_.phase))
        return invalid("rollback requires idle manager with a valid anchor");
    auto status = copy_bank(anchor_, shadow_frontier(), stream);
    if (!status) return status;
    status = Status::cuda(cudaStreamSynchronize(stream), "synchronize anchor rollback");
    if (!status) return status;
    canonical_bank_ = 1 - canonical_bank_;
    ++stats_.anchor_rollbacks;
    return {};
}
Status ShadowTransactionManager::apply_canonical_recurrent(
    const std::function<Status(float*, std::size_t, cudaStream_t)>& apply, cudaStream_t stream) {
    if (!initialized_ || active(tx_.phase)) return invalid("attenuation requires idle initialized manager");
    if (!apply) return {StatusCode::kInvalidArgument, "missing recurrent state operation"};
    auto status = apply(reinterpret_cast<float*>(canonical_frontier().recurrent),
        geometry_.recurrent_bytes / sizeof(float), stream);
    if (status) ++stats_.gdn_attenuations;
    return status;
}
Status ShadowTransactionManager::copy_bank(const FrontierView& src, FrontierView& dst, cudaStream_t stream) {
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
    dst.rope = src.rope;
    dst.predicted_motor = src.predicted_motor;
    dst.epoch = src.epoch;
    dst.tape_pos = src.tape_pos;
    dst.grammar_state = src.grammar_state;
    return {};
}
Status ShadowTransactionManager::begin_transaction(cudaStream_t stream) {
    if (!initialized_ || active(tx_.phase)) return invalid("begin requires idle initialized manager");
    if (!next_id_) return invalid("transaction ids exhausted");
    auto status = copy_bank(canonical_frontier(), shadow_frontier(), stream);
    if (!status) return status;
    ++stats_.d2d_bank_copies;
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
        auto status = copy_bank(canonical_frontier(), shadow_frontier(), stream);
        if (!status) { abort_transaction(); return status; }
        ++stats_.d2d_bank_copies;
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
