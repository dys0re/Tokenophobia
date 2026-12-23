#pragma once
#include "motor/grammar/motor_grammar.hpp"
#include <span>

namespace tp::motor {
inline constexpr std::uint32_t kMaxBurstBucket = 8;
class IProposalSource {
public:
    virtual ~IProposalSource() = default;
    virtual std::uint32_t propose(std::span<const abi::TokenId> committed_tokens,
        const MotorGrammar& grammar, std::uint32_t max_len,
        abi::TokenId* out_candidates) const = 0;
};
}
