#pragma once
#include "motor/burst/proposal_source.hpp"
#include "motor/readout/readout_head.hpp"
#include <utility>

namespace tp::motor {
class SuffixProposalSource final : public IProposalSource {
public:
    // Tokenized contents of S0..S5, excluding separator/end tokens.
    using SliceTemplate = std::array<std::vector<abi::TokenId>,6>;
    explicit SuffixProposalSource(const MotorLexicon& lex, SliceTemplate slices = {})
        : lex_(&lex), slices_(std::move(slices)) {}
    std::uint32_t propose(std::span<const abi::TokenId>, const MotorGrammar&,
                          std::uint32_t, abi::TokenId*) const override;
private:
    const MotorLexicon* lex_;
    SliceTemplate slices_;
};
struct BurstVerifyResult {
    std::uint32_t accepted_len;
    abi::TokenId next_token;
    float next_logit;
    std::uint32_t valid_len;
    std::uint32_t bucket_capacity;
};
// One owner/stream at a time. verify synchronizes its stream to return a host
// result. IDs and masks may independently be host, device, or managed pointers
// (cudaMemcpyDefault). Only valid_len entries are accessed; padding is identity.
class BurstVerifier {
public:
    BurstVerifier() = default;
    ~BurstVerifier();
    BurstVerifier(const BurstVerifier&) = delete;
    BurstVerifier& operator=(const BurstVerifier&) = delete;
    host::Status initialize(const MotorLexicon&, std::uint32_t max_bucket = kMaxBurstBucket);
    host::Status verify(CompactLexiconReadout&, const __nv_bfloat16* last_hidden_dev,
        const __nv_bfloat16* draft_hidden_dev, const abi::TokenId* candidates_host_or_dev,
        const std::uint32_t* legal_masks_host_or_dev, std::uint32_t valid_len,
        std::uint32_t bucket_capacity, BurstVerifyResult&, cudaStream_t stream = nullptr);
private:
    __nv_bfloat16* hidden_{};
    float* logits_{};
    HeadResult* heads_{};
    abi::TokenId* candidates_{};
    std::uint32_t* masks_{};
    std::uint32_t* ids_{};
    BurstVerifyResult* result_{};
    std::uint32_t max_bucket_{};
};
}
