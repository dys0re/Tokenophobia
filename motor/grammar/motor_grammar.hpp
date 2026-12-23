#pragma once
#include "motor/lexicon/lexicon.hpp"
#include <array>
#include <map>

namespace tp::motor {
// The lookup contains the case-folded _KEY_NAME_MAP and its canonical values.
const std::map<std::string,std::string>& motor_key_lookup();
std::string canonical_motor_key(std::string key);
class MotorGrammar {
public:
    explicit MotorGrammar(const MotorLexicon& lexicon) : lexicon_(&lexicon) { reset(); }
    void reset();
    void legal_mask(std::uint32_t mask[16]) const;
    bool is_legal(abi::TokenId global_token_id) const;
    host::Status advance(abi::TokenId global_token_id);
    bool is_complete() const { return state_.phase==Phase::Complete; }
    bool is_thought_escape() const { return state_.phase==Phase::Thought; }
    bool is_error() const { return state_.phase==Phase::Error; }
private:
    enum class Phase { Start, Numbers, Slices, Complete, Thought, Error };
    struct State {
        Phase phase=Phase::Start;
        unsigned field=0, value=0, slice=0;
        bool sign=false, digits=false, after_space=false;
        std::string key;
    };
    bool transition(State& s,abi::TokenId token) const;
    bool character(State& s,char c) const;
    const MotorLexicon* lexicon_;
    State state_;
};
}
