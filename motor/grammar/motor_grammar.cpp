#include "motor/grammar/motor_grammar.hpp"
#include <algorithm>

namespace tp::motor {
namespace {
std::string fold(std::string s) { for(char& c:s) if(c>='A'&&c<='Z') c=char(c-'A'+'a'); return s; }
}
const std::map<std::string,std::string>& motor_key_lookup() {
    static const auto lookup=[] {
        std::map<std::string,std::string> m;
        auto add=[&](std::string a,std::string b) { m[fold(a)]=b; m[fold(b)]=b; };
        add("LB","LMB"); add("RB","RMB"); add("MB","MMB");
        const char* nums[]={"Zero","One","Two","Three","Four","Five","Six","Seven","Eight","Nine"};
        for(int i=0;i<10;++i) add(nums[i],std::to_string(i));
        for(char c='A';c<='Z';++c) add(std::string(1,c),std::string(1,char(c-'A'+'a')));
        for(int i=1;i<=12;++i) add("F"+std::to_string(i),"f"+std::to_string(i));
        add("Caps","capslock"); add("Esc","esc"); add("Escape","esc");
        for(auto s:{"Alt","Ctrl","Shift","Space","Tab","Backspace","Enter","PrintScreen","Insert","Delete","PageUp","PageDown","End","Home","Left","Up","Right","Down"}) add(s,fold(s));
        add("LALT","alt"); add("LCTRL","ctrl"); add("LSHIFT","shift");
        add("RAlt","altright"); add("RCtrl","ctrlright"); add("RShift","shiftright");
        for(char c:std::string(";=,-./`[\\]'")) add(std::string(1,c),std::string(1,c));
        return m;
    }();
    return lookup;
}
std::string canonical_motor_key(std::string key) { auto it=motor_key_lookup().find(fold(std::move(key))); return it==motor_key_lookup().end()?std::string{}:it->second; }
void MotorGrammar::reset() { state_=State{}; }
bool MotorGrammar::character(State& s,char c) const {
    if(s.phase==Phase::Numbers) {
        if(c==' ' && s.digits && s.field<2) { ++s.field; s.value=0; s.sign=false; s.digits=false; return true; }
        if((c=='+' || c=='-') && !s.sign && !s.digits) { s.sign=true; return true; }
        if(c<'0' || c>'9') return false;
        unsigned bound=s.field==2?120:10000;
        unsigned next=s.value*10+unsigned(c-'0'); if(next>bound) return false;
        s.value=next; s.digits=true; return true;
    }
    if(s.phase!=Phase::Slices) return false;
    if(c==' ') {
        // OpenSkydive also emits a space-prefixed first key after action_sep
        // (e.g. the single BPE token " LB"). Require a key after any space.
        if(s.after_space || (!s.key.empty() && canonical_motor_key(s.key).empty())) return false;
        s.key.clear(); s.after_space=true; return true;
    }
    if(c>='A'&&c<='Z') c=char(c-'A'+'a');
    s.key+=c;
    auto it=motor_key_lookup().lower_bound(s.key);
    if(it==motor_key_lookup().end() || it->first.compare(0,s.key.size(),s.key)!=0) return false;
    s.after_space=false; return true;
}
bool MotorGrammar::transition(State& s,abi::TokenId token) const {
    if(!lexicon_->strings_ready() || lexicon_->local_id(token)<0) return false;
    if(s.phase==Phase::Start) {
        if(token==248077) { s.phase=Phase::Numbers; return true; }
        if(token==248080) { s.phase=Phase::Thought; return true; }
        return false;
    }
    if(token==248079) {
        if(s.phase==Phase::Numbers && s.field==2 && s.digits) { s.phase=Phase::Slices; return true; }
        if(s.phase!=Phase::Slices || s.slice>=5 || s.after_space || (!s.key.empty() && canonical_motor_key(s.key).empty())) return false;
        ++s.slice; s.key.clear(); return true;
    }
    if(token==248078) {
        if(s.phase!=Phase::Slices || s.slice!=5 || s.after_space || (!s.key.empty() && canonical_motor_key(s.key).empty())) return false;
        s.phase=Phase::Complete; return true;
    }
    if(token>=248077 && token<=248081) return false;
    const auto& text=lexicon_->text(token);
    if(text.empty()) return false;
    for(char c:text) if(!character(s,c)) return false;
    return true;
}
bool MotorGrammar::is_legal(abi::TokenId id) const { auto s=state_; return transition(s,id); }
void MotorGrammar::legal_mask(std::uint32_t mask[16]) const {
    std::fill(mask,mask+16,0u);
    for(unsigned i=0;i<512;++i) if(is_legal(lexicon_->local_to_global[i])) mask[i/32]|=1u<<(i%32);
}
host::Status MotorGrammar::advance(abi::TokenId id) {
    auto next=state_;
    if(!transition(next,id)) { state_.phase=Phase::Error; return {host::StatusCode::kInvalidArgument,"illegal motor grammar token " + std::to_string(id)}; }
    state_=std::move(next); return {};
}
}
