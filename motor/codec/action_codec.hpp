#pragma once
#include "motor/grammar/motor_grammar.hpp"
#include "core/abi/transaction.hpp"
#include <span>

namespace tp::motor {
struct DecodedAction {
    tp::abi::ActionPacket packet{};
    std::array<std::vector<std::string>,6> slices;
    bool is_thought_escape=false;
};
// Thought escape is the single arbitration token, not an action or thought parser.
host::Status decode(std::span<const abi::TokenId> tokens,const MotorLexicon& lexicon,
                    DecodedAction& out,std::uint64_t transaction_id=0,std::uint64_t receipt_id=0,std::uint32_t token_begin=0);
// Packet provenance is not serialized by the native motor wire protocol.
host::Status encode(const DecodedAction& action,const MotorLexicon& lexicon,std::vector<abi::TokenId>& out_tokens);
// Greedy longest-match byte tokenization; rejects special tokens in text segments.
host::Status tokenize_motor_text(std::string_view text,const MotorLexicon& lexicon,std::vector<abi::TokenId>& out);
}
