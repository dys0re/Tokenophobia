#include "motor/codec/action_codec.hpp"
#include <algorithm>
#include <limits>
#include <sstream>

namespace tp::motor {
namespace {
host::Status invalid(const char* msg) { return {host::StatusCode::kInvalidArgument,msg}; }
}
host::Status tokenize_motor_text(std::string_view text,const MotorLexicon& lexicon,std::vector<abi::TokenId>& out) {
    if(!lexicon.strings_ready()) return invalid("token strings not loaded");
    std::vector<abi::TokenId> result;
    while(!text.empty()) {
        std::size_t best=0; abi::TokenId id=abi::kInvalidToken;
        for(unsigned i=0;i<512;++i) {
            auto candidate=lexicon.local_to_global[i]; if(candidate>=248077 && candidate<=248081) continue;
            const auto& s=lexicon.token_strings[i];
            if(!s.empty() && s.size()<=text.size() && text.substr(0,s.size())==s && (s.size()>best || (s.size()==best && candidate<id))) { best=s.size(); id=candidate; }
        }
        if(!best) return invalid("text cannot be encoded by compact vocabulary");
        result.push_back(id); text.remove_prefix(best);
    }
    out.insert(out.end(),result.begin(),result.end()); return {};
}
host::Status decode(std::span<const abi::TokenId> tokens,const MotorLexicon& lexicon,DecodedAction& out,std::uint64_t tx,std::uint64_t receipt,std::uint32_t begin) {
    if(tokens.empty() || tokens.size()>std::numeric_limits<std::uint32_t>::max() || tokens.size()>std::numeric_limits<std::uint32_t>::max()-begin) return invalid("invalid token span");
    MotorGrammar grammar(lexicon);
    for(auto t:tokens) { auto s=grammar.advance(t); if(!s) return s; }
    DecodedAction result;
    result.packet.transaction_id=tx; result.packet.receipt_id=receipt; result.packet.token_begin=begin; result.packet.token_count=static_cast<std::uint32_t>(tokens.size());
    if(grammar.is_thought_escape() && tokens.size()==1) { result.is_thought_escape=true; out=std::move(result); return {}; }
    if(!grammar.is_complete()) return invalid("incomplete action packet");
    std::array<std::string,7> segments; unsigned segment=0;
    for(std::size_t i=1;i+1<tokens.size();++i) {
        if(tokens[i]==248079) ++segment;
        else segments[segment]+=lexicon.text(tokens[i]);
    }
    std::istringstream numbers(segments[0]); numbers>>result.packet.dx>>result.packet.dy>>result.packet.wheel;
    // Grammar permits arbitrarily many leading zeros; stream extraction still
    // represents the same bounded values on all supported standard libraries.
    if(!numbers) return invalid("integer decoding failed");
    for(unsigned i=0;i<6;++i) {
        std::istringstream keys(segments[i+1]); std::string key;
        while(keys>>key) result.slices[i].push_back(canonical_motor_key(key));
        auto& v=result.slices[i]; std::sort(v.begin(),v.end()); v.erase(std::unique(v.begin(),v.end()),v.end());
    }
    out=std::move(result); return {};
}
host::Status encode(const DecodedAction& a,const MotorLexicon& lexicon,std::vector<abi::TokenId>& out) {
    std::vector<abi::TokenId> result;
    if(a.is_thought_escape) result.push_back(248080);
    else {
        result.push_back(248077);
        auto s=tokenize_motor_text(std::to_string(a.packet.dx)+" "+std::to_string(a.packet.dy)+" "+std::to_string(a.packet.wheel),lexicon,result); if(!s) return s;
        for(const auto& slice:a.slices) {
            result.push_back(248079); std::vector<std::string> keys;
            for(const auto& key:slice) { auto canon=canonical_motor_key(key); if(canon.empty()) return invalid("unknown key in action"); keys.push_back(std::move(canon)); }
            std::sort(keys.begin(),keys.end()); keys.erase(std::unique(keys.begin(),keys.end()),keys.end());
            std::string segment;
            for(auto key:keys) { if(!segment.empty()) segment+=' '; if(key=="LMB") key="LB"; else if(key=="RMB") key="RB"; else if(key=="MMB") key="MB"; segment+=key; }
            s=tokenize_motor_text(segment,lexicon,result); if(!s) return s;
        }
        result.push_back(248078);
    }
    MotorGrammar grammar(lexicon);
    for(auto t:result) { auto s=grammar.advance(t); if(!s) return s; }
    if(!(grammar.is_complete() || grammar.is_thought_escape())) return invalid("encoded action incomplete");
    out=std::move(result); return {};
}
}
