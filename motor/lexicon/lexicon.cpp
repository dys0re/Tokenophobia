#include "motor/lexicon/lexicon.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

namespace tp::motor {
namespace {
using host::Status;
using host::StatusCode;
void utf8(std::string& s, unsigned c) {
    if (c < 128) s += char(c);
    else if (c < 2048) { s += char(192 | (c >> 6)); s += char(128 | (c & 63)); }
    else if (c < 65536) { s += char(224 | (c >> 12)); s += char(128 | ((c >> 6) & 63)); s += char(128 | (c & 63)); }
    else { s += char(240 | (c >> 18)); s += char(128 | ((c >> 12) & 63)); s += char(128 | ((c >> 6) & 63)); s += char(128 | (c & 63)); }
}
struct Parser {
    std::string_view s; std::size_t p = 0;
    [[noreturn]] void fail() const { throw std::runtime_error("invalid JSON at byte " + std::to_string(p)); }
    void ws() { while (p < s.size() && (s[p]==' ' || s[p]=='\n' || s[p]=='\r' || s[p]=='\t')) ++p; }
    char get() { if (p == s.size()) fail(); return s[p++]; }
    unsigned hex4() {
        unsigned v=0;
        for (int i=0;i<4;++i) {
            char c=get(); unsigned d=c>='0'&&c<='9'?unsigned(c-'0'):c>='a'&&c<='f'?unsigned(c-'a'+10):c>='A'&&c<='F'?unsigned(c-'A'+10):16;
            if (d==16) fail();
            v=v*16+d;
        }
        return v;
    }
    std::string str() {
        if (get()!='"') fail();
        std::string r;
        for (;;) {
            unsigned char c=static_cast<unsigned char>(get());
            if (c=='"') return r;
            if (c<32) fail();
            if (c!='\\') { r+=char(c); continue; }
            char e=get();
            switch(e) {
                case '"': case '\\': case '/': r+=e; break;
                case 'b': r+='\b'; break; case 'f': r+='\f'; break;
                case 'n': r+='\n'; break; case 'r': r+='\r'; break; case 't': r+='\t'; break;
                case 'u': {
                    unsigned u=hex4();
                    if (u>=0xd800 && u<=0xdbff) {
                        if (get()!='\\' || get()!='u') fail();
                        unsigned v=hex4(); if (v<0xdc00 || v>0xdfff) fail();
                        u=0x10000+((u-0xd800)<<10)+(v-0xdc00);
                    } else if (u>=0xdc00 && u<=0xdfff) fail();
                    utf8(r,u); break;
                }
                default: fail();
            }
        }
    }
    detail::Json value(unsigned depth=0) {
        if (depth>128) fail();
        ws(); if (p==s.size()) fail();
        detail::Json j; char c=s[p];
        if (c=='"') { j.kind=detail::Json::Kind::String; j.scalar=str(); return j; }
        if (c=='{' || c=='[') {
            ++p; bool obj=c=='{'; j.kind=obj?detail::Json::Kind::Object:detail::Json::Kind::Array;
            ws(); if (p<s.size() && s[p]==(obj?'}':']')) { ++p; return j; }
            for (;;) {
                ws(); std::string key;
                if (obj) { key=str(); ws(); if (get()!=':') fail(); }
                auto v=value(depth+1);
                if (obj) { if (!j.object.emplace(std::move(key),std::move(v)).second) fail(); }
                else j.array.push_back(std::move(v));
                ws(); c=get(); if (c==(obj?'}':']')) return j;
                if (c!=',') fail();
            }
        }
        for (auto literal : {"true", "false", "null"}) {
            std::string_view l(literal);
            if (s.substr(p,l.size())==l) { p+=l.size(); j.kind=l=="null"?detail::Json::Kind::Null:detail::Json::Kind::Boolean; j.scalar=l; return j; }
        }
        j.kind=detail::Json::Kind::Number; auto start=p;
        if (s[p]=='-') ++p;
        if (p==s.size() || s[p]<'0' || s[p]>'9') fail();
        if (s[p]=='0') ++p; else while (p<s.size() && s[p]>='0' && s[p]<='9') ++p;
        if (p<s.size() && s[p]=='.') {
            ++p; auto b=p; while (p<s.size() && s[p]>='0' && s[p]<='9') ++p; if (p==b) fail();
        }
        if (p<s.size() && (s[p]=='e' || s[p]=='E')) {
            ++p; if (p<s.size() && (s[p]=='+' || s[p]=='-')) ++p;
            auto b=p; while (p<s.size() && s[p]>='0' && s[p]<='9') ++p; if (p==b) fail();
        }
        j.scalar=s.substr(start,p-start); return j;
    }
};
std::string read(const std::string& path) {
    std::ifstream f(path,std::ios::binary); if (!f) throw std::runtime_error("cannot open " + path);
    return {std::istreambuf_iterator<char>(f),{}};
}
std::uint64_t le(const std::string& b,std::size_t off,unsigned n) {
    std::uint64_t v=0; for (unsigned i=0;i<n;++i) v |= std::uint64_t(static_cast<unsigned char>(b.at(off+i)))<<(8*i); return v;
}
std::string byte_decode(const std::string& s) {
    std::map<unsigned,unsigned> reverse; unsigned extra=256;
    for (unsigned b=0;b<256;++b) {
        bool visible=(b>=33&&b<=126)||(b>=161&&b<=172)||(b>=174);
        reverse[visible?b:extra++]=b;
    }
    std::string out;
    for (std::size_t i=0;i<s.size();) {
        unsigned c=static_cast<unsigned char>(s[i++]), n=0;
        if (c>=0xc2 && c<=0xdf) { c&=31; n=1; }
        else if (c>=0xe0 && c<=0xef) { c&=15; n=2; }
        else if (c>=0xf0 && c<=0xf4) { c&=7; n=3; }
        else if (c>=128) throw std::runtime_error("invalid tokenizer UTF-8");
        for (unsigned k=0;k<n;++k) {
            if (i==s.size()) throw std::runtime_error("truncated tokenizer UTF-8");
            unsigned d=static_cast<unsigned char>(s[i++]); if ((d&192)!=128) throw std::runtime_error("invalid tokenizer UTF-8");
            c=(c<<6)|(d&63);
        }
        auto it=reverse.find(c); if (it==reverse.end()) throw std::runtime_error("non byte-level tokenizer symbol");
        out+=char(it->second);
    }
    return out;
}
}
const detail::Json& detail::Json::at(const std::string& k) const { return object.at(k); }
std::uint64_t detail::Json::integer() const {
    if (kind!=Kind::Number || scalar.empty()) throw std::runtime_error("expected unsigned JSON integer");
    std::uint64_t n=0;
    for (char c:scalar) {
        if (c<'0' || c>'9' || n>(std::numeric_limits<std::uint64_t>::max()-unsigned(c-'0'))/10) throw std::runtime_error("invalid JSON integer");
        n=n*10+unsigned(c-'0');
    }
    return n;
}
detail::Json detail::Json::parse(std::string_view s) { Parser p{s}; auto j=p.value(); p.ws(); if(p.p!=s.size()) p.fail(); return j; }
Status MotorLexicon::load(const std::string& path) {
    try {
        auto b=read(path); auto require=[](bool ok) { if (!ok) throw std::runtime_error("invalid lexicon envelope/descriptor/mapping/padding"); };
        require(b.size()>=128);
        require(b.compare(0,8,std::string("TPLEXIC\0",8))==0 && le(b,8,4)==1 && le(b,12,4)==64 && le(b,16,4)==0 && le(b,24,8)==b.size()-64 && le(b,32,8)==b.size());
        auto zero=[&](std::size_t a,std::size_t z) { for (;a<z;++a) require(b[a]==0); };
        zero(40,64); zero(112,128);
        std::uint32_t crc=0xffffffffu;
        for (std::size_t i=0;i<b.size();++i) {
            crc^=(i>=20&&i<24)?0:static_cast<unsigned char>(b[i]);
            for (int k=0;k<8;++k) crc=(crc>>1)^(0xedb88320u & (0u-(crc&1)));
        }
        require((crc^0xffffffffu)==le(b,20,4));
        constexpr std::size_t wo=(2304+vocab*4+255)&~std::size_t(255), wb=std::size_t(count)*hidden*2;
        require(le(b,64,4)==count && le(b,68,4)==hidden && le(b,72,4)==vocab && le(b,76,4)==0 && le(b,80,8)==256 && le(b,88,8)==2304 && le(b,96,8)==wo && le(b,104,8)==wb && b.size()==wo+wb);
        zero(128,256); zero(2304+vocab*4,wo);
        MotorLexicon next; next.global_to_local.resize(vocab); next.weights.resize(count*hidden);
        std::vector<std::int32_t> expected(vocab,-1);
        for(unsigned i=0;i<count;++i) {
            auto id=static_cast<std::uint32_t>(le(b,256+i*4,4)); require(id<vocab && expected[id]==-1);
            next.local_to_global[i]=id; expected[id]=static_cast<int>(i);
        }
        for(unsigned i=0;i<vocab;++i) { auto raw=static_cast<std::uint32_t>(le(b,2304+i*4,4)); require(raw==static_cast<std::uint32_t>(expected[i])); next.global_to_local[i]=expected[i]; }
        for(unsigned id=248077;id<=248081;++id) require(expected[id]>=0);
        for(std::size_t i=0;i<next.weights.size();++i) next.weights[i]=static_cast<std::uint16_t>(le(b,wo+i*2,2));
        *this=std::move(next); return {};
    } catch(const std::exception& e) { return {StatusCode::kCorruptImage,e.what()}; }
}
Status MotorLexicon::load_tokenizer(const std::string& path) {
    if (!ready()) return {StatusCode::kInvalidState,"load lexicon before tokenizer"};
    try {
        auto json=detail::Json::parse(read(path));
        std::array<std::string,count> strings; std::array<bool,count> found{};
        // Added tokens override the byte decoder and are always verbatim.
        std::map<unsigned,std::string> added;
        for(const auto& t:json.at("added_tokens").array) added.emplace(static_cast<unsigned>(t.at("id").integer()),t.at("content").scalar);
        for(const auto& [s,v]:json.at("model").at("vocab").object) {
            auto id=v.integer(); int local=id<vocab?local_id(static_cast<unsigned>(id)):-1;
            if(local>=0) { auto a=added.find(static_cast<unsigned>(id)); strings[local]=a==added.end()?byte_decode(s):a->second; found[local]=true; }
        }
        for(const auto& [id,s]:added) { int local=local_id(id); if(local>=0) { strings[local]=s; found[local]=true; } }
        const char* special[]={"<|action_start|>","<|action_end|>","<|action_sep|>","<|thought_start|>","<|thought_end|>"};
        for(unsigned i=0;i<5;++i) if(strings[local_id(248077+i)]!=special[i]) throw std::runtime_error("special token spelling mismatch");
        if(std::find(found.begin(),found.end(),false)!=found.end()) throw std::runtime_error("missing compact token text");
        token_strings=std::move(strings); strings_ready_=true; return {};
    } catch(const std::exception& e) { return {StatusCode::kCorruptImage,e.what()}; }
}
int MotorLexicon::local_id(abi::TokenId id) const { return id<global_to_local.size()?global_to_local[id]:-1; }
const std::string& MotorLexicon::text(abi::TokenId id) const { int i=local_id(id); if(i<0 || !strings_ready_) throw std::out_of_range("token absent from decoded compact lexicon"); return token_strings[i]; }
}
