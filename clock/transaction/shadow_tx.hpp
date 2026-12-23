#pragma once
#include <cstddef>
#include <functional>
#include "core/abi/model.hpp"
#include "core/abi/transaction.hpp"
#include "core/host/status.hpp"

namespace tp::clock {
struct FrontierBankGeometry {
    std::size_t recurrent_bytes = std::size_t{tp::abi::kOpenSkydive9B.gdn_layers} *
        tp::abi::kOpenSkydive9B.gdn_v_heads * tp::abi::kOpenSkydive9B.gdn_head_dim *
        tp::abi::kOpenSkydive9B.gdn_head_dim * sizeof(float);
    std::size_t conv_bytes = 24 * 3 * 8192 * 2;
    std::size_t last_hidden_bytes = tp::abi::kOpenSkydive9B.hidden_size * 2;
    std::size_t router_state_bytes = 0;
};
struct FrontierBankStorage {
    tp::abi::DeviceAddr recurrent{}, convolution{}, last_hidden{}, router_state{};
};
struct ShadowTxStats {
    std::uint64_t begins{}, fast_publishes{}, partial_replays{}, aborts{}, d2d_bank_copies{};
};
using ReplayCallback = std::function<tp::host::Status(
    std::uint32_t, tp::abi::FrontierView&, cudaStream_t)>;

// Single host owner; buffers are non-owning. All speculative GPU work and replay
// must use the begin stream. Caller orders buffer reuse across streams and keeps
// storage alive until queued work completes. Publish is a host logical publish;
// consumers on other streams must establish CUDA dependencies before reading.
class ShadowTransactionManager {
public:
    tp::host::Status initialize(const FrontierBankGeometry&, FrontierBankStorage bank0,
                               FrontierBankStorage bank1, const tp::abi::FrontierView&);
    tp::host::Status begin_transaction(cudaStream_t);
    tp::host::Status propose(std::uint32_t proposed_len);
    tp::host::Status verify(std::uint32_t accepted_len);
    tp::host::Status abort_transaction();
    tp::host::Status commit_transaction(std::uint32_t, const ReplayCallback&, cudaStream_t);
    const tp::abi::FrontierView& canonical_frontier() const { return bank_[canonical_bank_]; }
    tp::abi::FrontierView& shadow_frontier() { return bank_[1 - canonical_bank_]; }
    const tp::abi::FrontierView& shadow_frontier() const { return bank_[1 - canonical_bank_]; }
    const tp::abi::Transaction& current_transaction() const { return tx_; }
    const ShadowTxStats& stats() const { return stats_; }
private:
    tp::host::Status copy_bank(cudaStream_t);
    void restore_metadata();
    FrontierBankGeometry geometry_{};
    tp::abi::FrontierView bank_[2]{};
    tp::abi::Transaction tx_{};
    ShadowTxStats stats_{};
    std::uint64_t next_id_ = 1;
    std::uint32_t canonical_bank_ = 0;
    cudaStream_t stream_{};
    bool initialized_ = false;
};
} // namespace tp::clock
