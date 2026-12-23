#include "fixture_reader.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tp::oracle {
namespace {
[[noreturn]] void fail(const char* message) { throw std::runtime_error(message); }
std::uint64_t add(std::uint64_t a, std::uint64_t b) {
    if (b > std::numeric_limits<std::uint64_t>::max()-a) fail("uint64 addition overflow");
    return a+b;
}
std::uint64_t mul(std::uint64_t a, std::uint64_t b) {
    if (a && b > std::numeric_limits<std::uint64_t>::max()/a) fail("uint64 multiplication overflow");
    return a*b;
}
// Validate Unicode scalar values, rejecting overlong encodings and surrogates.
bool utf8(std::string_view s) {
    std::size_t i=0;
    while (i<s.size()) {
        auto c=static_cast<unsigned char>(s[i++]);
        if (c<128) continue;
        unsigned n=0; std::uint32_t value=0, minimum=0;
        if (c>=0xc2 && c<=0xdf) { n=1; value=c&31; minimum=0x80; }
        else if (c>=0xe0 && c<=0xef) { n=2; value=c&15; minimum=0x800; }
        else if (c>=0xf0 && c<=0xf4) { n=3; value=c&7; minimum=0x10000; }
        else return false;
        if (n>s.size()-i) return false;
        while (n--) {
            c=static_cast<unsigned char>(s[i++]);
            if ((c&0xc0)!=0x80) return false;
            value=(value<<6)|(c&63);
        }
        if (value<minimum || value>0x10ffff || (value>=0xd800 && value<=0xdfff)) return false;
    }
    return true;
}
// Complete JSON grammar validation without external dependencies. Retain the
// original metadata string; consumers can use their own JSON representation.
class Json {
    std::string_view s_; std::size_t p_=0;
    void ws() { while (p_<s_.size() && (s_[p_]==' ' || s_[p_]=='\n' || s_[p_]=='\r' || s_[p_]=='\t')) ++p_; }
    bool take(char c) { ws(); if (p_<s_.size() && s_[p_]==c) { ++p_; return true; } return false; }
    void need(char c) { if (!take(c)) fail("invalid JSON punctuation"); }
    void str() {
        need('"');
        while (p_<s_.size()) {
            auto c=static_cast<unsigned char>(s_[p_++]);
            if (c=='"') return;
            if (c<32) fail("JSON control character");
            if (c=='\\') {
                if (p_==s_.size()) fail("JSON escape truncated");
                char e=s_[p_++];
                if (e=='u') {
                    for (int i=0; i<4; ++i) {
                        if (p_==s_.size()) fail("JSON unicode escape truncated");
                        char h=s_[p_++];
                        if (!((h>='0' && h<='9') || (h>='a' && h<='f') || (h>='A' && h<='F'))) fail("JSON hex escape");
                    }
                } else if (std::string_view("\"\\/bfnrt").find(e)==std::string_view::npos) fail("JSON escape");
            }
        }
        fail("JSON string truncated");
    }
    void digits() {
        auto start=p_;
        while (p_<s_.size() && s_[p_]>='0' && s_[p_]<='9') ++p_;
        if (start==p_) fail("JSON digits missing");
    }
    void value(unsigned depth) {
        if (depth>256) fail("JSON nesting too deep");
        ws(); if (p_==s_.size()) fail("JSON value missing");
        char c=s_[p_];
        if (c=='"') { str(); return; }
        if (take('{')) {
            if (take('}')) return;
            do { str(); need(':'); value(depth+1); } while (take(','));
            need('}'); return;
        }
        if (take('[')) {
            if (take(']')) return;
            do { value(depth+1); } while (take(','));
            need(']'); return;
        }
        for (auto literal : {std::string_view("true"), std::string_view("false"), std::string_view("null")}) {
            if (s_.substr(p_, literal.size())==literal) { p_+=literal.size(); return; }
        }
        if (s_[p_]=='-') ++p_;
        if (p_<s_.size() && s_[p_]=='0') ++p_; else digits();
        if (p_<s_.size() && s_[p_]=='.') { ++p_; digits(); }
        if (p_<s_.size() && (s_[p_]=='e' || s_[p_]=='E')) {
            ++p_; if (p_<s_.size() && (s_[p_]=='+' || s_[p_]=='-')) ++p_;
            digits();
        }
    }
public:
    explicit Json(std::string_view s):s_(s) {}
    void object() {
        ws(); if (p_==s_.size() || s_[p_]!='{') fail("metadata must be a JSON object");
        value(0); ws(); if (p_!=s_.size()) fail("trailing JSON bytes");
    }
};
// Explicit field decoding also supports big-endian hosts; never reinterpret
// potentially unaligned file data as native structs.
std::uint64_t le(std::span<const std::uint8_t> b, std::size_t p, unsigned n) {
    std::uint64_t result=0;
    for (unsigned i=0; i<n; ++i) result |= std::uint64_t(b[p+i]) << (8*i);
    return result;
}
}  // namespace
std::uint32_t crc32(std::span<const std::uint8_t> bytes) {
    std::uint32_t c=0xffffffffu;
    for (auto b: bytes) {
        c ^= b;
        for (unsigned i=0; i<8; ++i) c=(c>>1)^(0xedb88320u & (0u-(c&1u)));
    }
    return c^0xffffffffu;
}
FixtureReader::FixtureReader(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) fail("cannot open fixture");
    bytes_.assign(std::istreambuf_iterator<char>(f), {});
    if (f.bad()) fail("fixture read error");
    validate();
}
FixtureReader::FixtureReader(std::span<const std::uint8_t> b):bytes_(b.begin(),b.end()) { validate(); }
void FixtureReader::validate() {
    if (bytes_.size()<128) fail("truncated header");
    auto b=std::span<const std::uint8_t>(bytes_);
    auto& h=header_;
    std::copy_n(b.begin(),8,h.magic.begin());
    h.version=le(b,8,4); h.flags=le(b,12,4); h.header_size=le(b,16,4); h.tensor_count=le(b,20,4);
    h.table_offset=le(b,24,8); h.table_bytes=le(b,32,8);
    h.metadata_offset=le(b,40,8); h.metadata_bytes=le(b,48,8);
    h.string_table_offset=le(b,56,8); h.string_table_bytes=le(b,64,8);
    h.payload_offset=le(b,72,8); h.payload_bytes=le(b,80,8);
    std::copy_n(b.begin()+88,16,h.model_fingerprint.begin());
    std::copy_n(b.begin()+104,16,h.input_fingerprint.begin());
    h.header_crc32=le(b,120,4); h.reserved=le(b,124,4);
    if (std::string_view(h.magic.data(),8)!="TPFIXT01" || h.version!=1 || h.header_size!=128) fail("invalid header");
    std::array<std::uint8_t,128> copy{};
    std::copy_n(b.begin(),128,copy.begin()); std::fill_n(copy.begin()+120,4,0);
    if (crc32(copy)!=h.header_crc32) fail("header CRC32 mismatch");
    if (h.table_bytes!=mul(h.tensor_count,128)) fail("table size mismatch");
    using Region=std::pair<std::uint64_t,std::uint64_t>;
    std::vector<Region> regions{{0,128}};
    auto region=[&](std::uint64_t o,std::uint64_t n) {
        auto end=add(o,n);
        if (end>b.size()) fail("truncated region");
        if (n) {
            for (auto [a,z]:regions) if (o<z && a<end) fail("overlapping regions");
            regions.emplace_back(o,end);
        }
    };
    region(h.table_offset,h.table_bytes); region(h.metadata_offset,h.metadata_bytes);
    region(h.string_table_offset,h.string_table_bytes); region(h.payload_offset,h.payload_bytes);
    if (h.payload_offset%256) fail("misaligned payload region");
    metadata_.assign(reinterpret_cast<const char*>(b.data()+h.metadata_offset),h.metadata_bytes);
    if (!utf8(metadata_)) fail("invalid metadata UTF-8");
    Json(metadata_).object();
    std::vector<Region> payloads;
    for (std::uint64_t i=0;i<h.tensor_count;++i) {
        auto p=h.table_offset+i*128;
        FixtureTensorRecord r{};
        r.name_offset=le(b,p,8); r.name_len=le(b,p+8,4); r.dtype=le(b,p+12,2); r.rank=le(b,p+14,2);
        for (unsigned j=0;j<4;++j) r.dims[j]=le(b,p+16+j*8,8);
        r.payload_offset=le(b,p+48,8); r.payload_bytes=le(b,p+56,8);
        r.payload_crc32=le(b,p+64,4); r.flags=le(b,p+68,4);
        std::copy_n(b.begin()+p+72,56,r.reserved.begin());
        if (add(r.name_offset,r.name_len)>h.string_table_bytes) fail("name out of bounds");
        std::string name(reinterpret_cast<const char*>(b.data()+h.string_table_offset+r.name_offset),r.name_len);
        if (!utf8(name)) fail("invalid name UTF-8");
        if (std::find(names_.begin(),names_.end(),name)!=names_.end()) fail("duplicate tensor name");
        if (r.rank>4 || r.dtype>10) fail("invalid rank/dtype");
        std::uint64_t count=1;
        for (unsigned j=0;j<r.rank;++j) count=mul(count,r.dims[j]);
        for (unsigned j=r.rank;j<4;++j) if (r.dims[j]) fail("nonzero unused dimensions");
        constexpr unsigned sizes[]{2,2,4,1,0,4,1,8,8,4,8};
        auto expected=r.dtype==4 ? count/2+count%2 : mul(count,sizes[r.dtype]);
        if (expected!=r.payload_bytes) fail("tensor size mismatch");
        auto end=add(r.payload_offset,r.payload_bytes);
        if (r.payload_offset%256 || r.payload_offset<h.payload_offset || end>add(h.payload_offset,h.payload_bytes)) fail("tensor bounds/alignment");
        if (r.payload_bytes) {
            for (auto [a,z]:payloads) if (r.payload_offset<z && a<end) fail("overlapping tensors");
            payloads.emplace_back(r.payload_offset,end);
        }
        if (crc32(b.subspan(r.payload_offset,r.payload_bytes))!=r.payload_crc32) fail("payload CRC32 mismatch");
        records_.push_back(r); names_.push_back(std::move(name));
    }
}
const FixtureTensorRecord& FixtureReader::tensor(std::string_view name) const {
    for (std::size_t i=0;i<names_.size();++i) if (names_[i]==name) return records_[i];
    throw std::out_of_range("unknown tensor");
}
std::span<const std::uint8_t> FixtureReader::payload(std::size_t i) const {
    const auto& r=tensor(i); return std::span<const std::uint8_t>(bytes_).subspan(r.payload_offset,r.payload_bytes);
}
std::span<const std::uint8_t> FixtureReader::payload(std::string_view name) const {
    const auto& r=tensor(name); return std::span<const std::uint8_t>(bytes_).subspan(r.payload_offset,r.payload_bytes);
}
}  // namespace tp::oracle
