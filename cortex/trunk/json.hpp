#pragma once
// Deliberately small, strict JSON reader for checkpoint metadata; no dependencies.
#include <charconv>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace tp::cortex::trunk::detail {
struct Json {
    enum Kind { Object, Array, String, Number, Literal } kind{};
    std::map<std::string,Json> object;
    std::vector<Json> array;
    std::string text;
    const Json& at(const std::string& key) const {
        if (kind!=Object) throw std::runtime_error("JSON object required");
        return object.at(key);
    }
    std::uint64_t uint() const {
        std::uint64_t v{};
        auto r=std::from_chars(text.data(),text.data()+text.size(),v);
        if (kind!=Number || r.ec!=std::errc{} || r.ptr!=text.data()+text.size())
            throw std::runtime_error("JSON unsigned integer required");
        return v;
    }
    const std::string& string() const {
        if (kind!=String) throw std::runtime_error("JSON string required");
        return text;
    }
};
class JsonParser {
    std::string_view s_; std::size_t p_{};
    [[noreturn]] void bad() const { throw std::runtime_error("invalid checkpoint JSON at "+std::to_string(p_)); }
    void ws() { while (p_<s_.size() && (s_[p_]==' ' || s_[p_]=='\r' || s_[p_]=='\n' || s_[p_]=='\t')) ++p_; }
    bool eat(char c) { ws(); if (p_<s_.size() && s_[p_]==c) { ++p_; return true; } return false; }
    unsigned hex4() {
        unsigned v=0;
        for (int i=0;i<4;++i) { if (p_==s_.size()) bad(); char c=s_[p_++]; unsigned n;
            if (c>='0' && c<='9') n=c-'0'; else if (c>='a' && c<='f') n=c-'a'+10;
            else if (c>='A' && c<='F') n=c-'A'+10; else bad();
            v=v*16+n; }
        return v;
    }
    void utf8(std::string& out,unsigned v) {
        if (v<128) out+=char(v);
        else if (v<2048) { out+=char(192|(v>>6)); out+=char(128|(v&63)); }
        else if (v<65536) { out+=char(224|(v>>12)); out+=char(128|((v>>6)&63)); out+=char(128|(v&63)); }
        else { out+=char(240|(v>>18)); out+=char(128|((v>>12)&63)); out+=char(128|((v>>6)&63)); out+=char(128|(v&63)); }
    }
    std::string str() {
        if (!eat('"')) bad();
        std::string out;
        while (p_<s_.size()) { unsigned char c=s_[p_++]; if (c=='"') return out; if (c<32) bad();
            if (c!='\\') { out+=char(c); continue; }
            if (p_==s_.size()) bad();
            c=s_[p_++];
            switch(c) {
            case '"': case '\\': case '/': out+=char(c); break;
            case 'b': out+='\b'; break; case 'f': out+='\f'; break; case 'n': out+='\n'; break;
            case 'r': out+='\r'; break; case 't': out+='\t'; break;
            case 'u': { unsigned u=hex4(); if (u>=0xd800 && u<=0xdbff) {
                if (p_+2>s_.size() || s_.substr(p_,2)!="\\u") bad();
                p_+=2; auto lo=hex4();
                if (lo<0xdc00 || lo>0xdfff) bad();
                u=0x10000+((u-0xd800)<<10)+lo-0xdc00;
            } else if (u>=0xdc00 && u<=0xdfff) bad(); utf8(out,u); break; }
            default: bad(); }
        } bad();
    }
    Json value(unsigned depth) {
        if (depth>64) bad();
        ws();
        if (p_==s_.size()) bad();
        Json j;
        if (eat('{')) { j.kind=Json::Object; if (eat('}')) return j;
            do { auto k=str(); if (!eat(':')) bad(); auto v=value(depth+1);
                 if (!j.object.emplace(k,std::move(v)).second) bad(); } while (eat(','));
            if (!eat('}')) bad();
            return j; }
        if (eat('[')) { j.kind=Json::Array; if (eat(']')) return j;
            do { j.array.push_back(value(depth+1)); } while (eat(',')); if (!eat(']')) bad(); return j; }
        if (s_[p_]=='"') { j.kind=Json::String; j.text=str(); return j; }
        auto start=p_;
        if (s_[p_]=='-' || (s_[p_]>='0' && s_[p_]<='9')) {
            j.kind=Json::Number; if (s_[p_]=='-') ++p_;
            if (p_==s_.size()) bad();
            if (s_[p_]=='0') ++p_; else {
                if (s_[p_]<'1' || s_[p_]>'9') bad();
                while (p_<s_.size() && s_[p_]>='0' && s_[p_]<='9') ++p_; }
            auto digits=[&] { auto b=p_; while (p_<s_.size() && s_[p_]>='0' && s_[p_]<='9') ++p_; if (p_==b) bad(); };
            if (p_<s_.size() && s_[p_]=='.') { ++p_; digits(); }
            if (p_<s_.size() && (s_[p_]=='e' || s_[p_]=='E')) { ++p_; if (p_<s_.size() && (s_[p_]=='+' || s_[p_]=='-')) ++p_; digits(); }
        } else { j.kind=Json::Literal; bool found=false;
            for (auto v:{"true","false","null"}) if (s_.substr(p_,std::char_traits<char>::length(v))==v) { p_+=std::char_traits<char>::length(v); found=true; break; }
            if (!found) bad(); }
        j.text=std::string(s_.substr(start,p_-start)); return j;
    }
public:
    explicit JsonParser(std::string_view s):s_(s) {}
    Json parse() { auto j=value(0); ws(); if (p_!=s_.size()) bad(); return j; }
};
}
