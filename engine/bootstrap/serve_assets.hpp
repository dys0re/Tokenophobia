#pragma once
#include "engine/bootstrap/runtime_internal.hpp"
#include "cortex/trunk/json.hpp"
#include <array>
#include <fstream>

namespace tp::engine::detail {
inline auto read_json(const std::filesystem::path& path) {
    std::ifstream file(path,std::ios::binary);
    if (!file) throw std::runtime_error("cannot open "+path.string());
    const std::string content{std::istreambuf_iterator<char>(file),{}};
    return cortex::trunk::detail::JsonParser(content).parse();
}

inline void load_pinned_head(const std::filesystem::path& dir,host::PinnedHostBuffer& pinned) {
    const auto index=read_json(dir/"model.safetensors.index.json");
    const auto& map=index.at("weight_map").object;
    const auto name=map.contains("lm_head.weight")?"lm_head.weight":"model.language_model.embed_tokens.weight";
    const auto& shard=map.at(name).string();
    require(std::filesystem::path(shard).filename()==shard,"invalid readout shard path");
    std::ifstream file(dir/shard,std::ios::binary);
    std::array<unsigned char,8> prefix{};
    require(bool(file.read(reinterpret_cast<char*>(prefix.data()),prefix.size())),"missing safetensors header");
    std::uint64_t header_size=0;
    for (unsigned i=0;i<prefix.size();++i) header_size|=std::uint64_t(prefix[i])<<(8*i);
    const auto size=std::filesystem::file_size(dir/shard);
    require(header_size<=64*1024*1024 && header_size<=size-prefix.size(),"invalid safetensors header size");
    std::string content(header_size,'\0');
    require(bool(file.read(content.data(),content.size())),"truncated safetensors header");
    const auto header=cortex::trunk::detail::JsonParser(content).parse();
    const auto& tensor=header.at(name);
    const auto& shape=tensor.at("shape").array;
    const auto& offsets=tensor.at("data_offsets").array;
    constexpr auto vocab=motor::MotorLexicon::vocab, hidden=motor::MotorLexicon::hidden;
    constexpr auto bytes=std::size_t(vocab)*hidden*sizeof(__nv_bfloat16);
    require(tensor.at("dtype").string()=="BF16" && shape.size()==2 && shape[0].uint()==vocab &&
        shape[1].uint()==hidden && offsets.size()==2,"invalid full readout tensor");
    const auto first=offsets[0].uint(), last=offsets[1].uint();
    const auto data_start=prefix.size()+header_size;
    require(first<=last && last-first==bytes && last<=size-data_start,"invalid full readout offsets");
    check(pinned.allocate(bytes));
    file.seekg(data_start+first);
    require(bool(file.read(static_cast<char*>(pinned.data()),bytes)),"truncated full readout tensor");
}

inline std::vector<std::string> load_token_bytes(const std::filesystem::path& path) {
    const auto tokenizer=read_json(path);
    // GPT-2 byte-to-Unicode uses printable bytes as themselves, then maps
    // the remaining bytes to consecutive code points starting at U+0100.
    std::array<int,324> reverse;
    reverse.fill(-1);
    unsigned extra=256;
    for (unsigned b=0;b<256;++b) {
        const bool visible=(b>=33 && b<=126) || (b>=161 && b<=172) || b>=174;
        reverse[visible?b:extra++]=int(b);
    }
    std::vector<std::string> bytes(motor::MotorLexicon::vocab);
    for (const auto& [piece,value]:tokenizer.at("model").at("vocab").object) {
        const auto id=value.uint();
        require(id<bytes.size(),"tokenizer ID outside model vocabulary");
        auto& decoded=bytes[id];
        for (std::size_t i=0;i<piece.size();) {
            unsigned cp=static_cast<unsigned char>(piece[i++]);
            if (cp>=128) {
                require(cp>=0xc2 && cp<=0xdf && i<piece.size(),"invalid byte-level tokenizer symbol");
                const unsigned tail=static_cast<unsigned char>(piece[i++]);
                require((tail&0xc0)==0x80,"invalid byte-level tokenizer continuation");
                cp=((cp&31)<<6)|(tail&63);
            }
            require(cp<reverse.size() && reverse[cp]>=0,"invalid byte-level tokenizer code point");
            decoded+=char(reverse[cp]);
        }
    }
    for (const auto& token:tokenizer.at("added_tokens").array) {
        const auto id=token.at("id").uint();
        require(id<bytes.size(),"added tokenizer ID outside model vocabulary");
        bytes[id]=token.at("content").string();
    }
    return bytes;
}
}
