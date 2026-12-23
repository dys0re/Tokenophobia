#include "cortex/trunk/checkpoint_loader.hpp"
#include "cortex/trunk/json.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>

namespace tp::cortex::trunk {
namespace {
void check(cudaError_t e) { if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
std::uint64_t add(std::uint64_t a,std::uint64_t b) {
    if (a>std::numeric_limits<std::uint64_t>::max()-b) throw std::runtime_error("checkpoint size overflow");
    return a+b;
}
std::string read(std::ifstream& f,std::uint64_t n) {
    std::string s(n,'\0');
    if (!f.read(s.data(),n)) throw std::runtime_error("truncated checkpoint");
    return s;
}
struct Source { std::filesystem::path path; std::uint64_t offset{}, bytes{}, destination{}; };
struct Pinned {
    void* data{};
    Pinned() { check(cudaMallocHost(&data,8<<20)); }
    ~Pinned() { if (data) cudaFreeHost(data); }
};
}
CheckpointLoader::~CheckpointLoader() { free(); }
void CheckpointLoader::free() noexcept {
    if (storage_) cudaFree(storage_);
    storage_=nullptr; tensors_.clear(); weights_={}; payload_bytes_=allocation_bytes_=0;
}
void CheckpointLoader::load(const std::filesystem::path& dir,abi::ResidencyPolicy policy) {
    if (storage_) throw std::runtime_error("checkpoint already loaded");
    if (policy!=abi::ResidencyPolicy::CompactOnly) throw std::runtime_error("trunk loader requires CompactOnly");
    try {
        std::ifstream index_file(dir/"model.safetensors.index.json",std::ios::binary);
        if (!index_file) throw std::runtime_error("missing checkpoint index");
        auto index=detail::JsonParser(read(index_file,std::filesystem::file_size(dir/"model.safetensors.index.json"))).parse();
        const auto& map=index.at("weight_map");
        if (map.kind!=detail::Json::Object) throw std::runtime_error("invalid weight map");
        std::map<std::string,std::pair<std::string,std::vector<std::uint64_t>>> expected;
        const std::string prefix="model.language_model.";
        auto expect=[&](std::string name,std::string dtype,std::vector<std::uint64_t> shape) {
            expected.emplace(prefix+name,std::make_pair(dtype,std::move(shape)));
        };
        expect("embed_tokens.weight","BF16",{248320,4096}); expect("norm.weight","BF16",{4096});
        for (int l=0;l<32;++l) {
            auto p="layers."+std::to_string(l)+".";
            auto bf=[&](std::string name,std::vector<std::uint64_t> shape) { expect(p+name,"BF16",std::move(shape)); };
            auto nv=[&](std::string name,std::uint64_t n,std::uint64_t k) {
                expect(p+name+".weight","U8",{n,k/2});
                expect(p+name+".weight_scale","F8_E4M3",{n,k/16});
                expect(p+name+".weight_scale_2","F32",{1});
            };
            bf("input_layernorm.weight",{4096}); bf("post_attention_layernorm.weight",{4096});
            nv("mlp.gate_proj",12288,4096); nv("mlp.up_proj",12288,4096); nv("mlp.down_proj",4096,12288);
            if (l%4==3) {
                bf("self_attn.q_proj.weight",{8192,4096}); bf("self_attn.k_proj.weight",{1024,4096});
                bf("self_attn.v_proj.weight",{1024,4096}); bf("self_attn.o_proj.weight",{4096,4096});
                bf("self_attn.q_norm.weight",{256}); bf("self_attn.k_norm.weight",{256});
            } else {
                nv("linear_attn.in_proj_qkv",8192,4096); nv("linear_attn.in_proj_z",4096,4096); nv("linear_attn.out_proj",4096,4096);
                bf("linear_attn.in_proj_a.weight",{32,4096}); bf("linear_attn.in_proj_b.weight",{32,4096});
                bf("linear_attn.A_log",{32}); bf("linear_attn.dt_bias",{32}); bf("linear_attn.norm.weight",{128});
                bf("linear_attn.conv1d.weight",{8192,1,4});
            }
        }
        std::set<std::string> shards;
        for (const auto& [name,j]:map.object) if (name.starts_with(prefix)) {
            if (!expected.contains(name)) throw std::runtime_error("unexpected language tensor: "+name);
            auto file=j.string();
            if (std::filesystem::path(file).filename()!=file) throw std::runtime_error("unsafe shard path");
            shards.insert(file);
        }
        std::map<std::string,Source> sources;
        for (const auto& shard:shards) {
            std::ifstream f(dir/shard,std::ios::binary);
            auto raw=read(f,8); std::uint64_t len=0;
            for (unsigned i=0;i<8;++i) len|=std::uint64_t(static_cast<unsigned char>(raw[i]))<<(8*i);
            auto file_bytes=std::filesystem::file_size(dir/shard);
            if (len>64*1024*1024 || add(8,len)>file_bytes) throw std::runtime_error("invalid safetensors header size");
            auto header=detail::JsonParser(read(f,len)).parse();
            std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
            for (const auto& [name,v]:header.object) {
                if (name=="__metadata__") continue;
                const auto& offsets=v.at("data_offsets");
                if (offsets.kind!=detail::Json::Array || offsets.array.size()!=2) throw std::runtime_error("invalid offsets");
                auto begin=offsets.array[0].uint(),end=offsets.array[1].uint();
                if (end<begin || end>file_bytes-8-len) throw std::runtime_error("invalid tensor range");
                ranges.emplace_back(begin,end);
                auto it=expected.find(name); if (it==expected.end()) continue;
                if (map.at(name).string()!=shard) throw std::runtime_error("shard/index disagreement");
                std::vector<std::uint64_t> shape;
                if (v.at("shape").kind!=detail::Json::Array) throw std::runtime_error("invalid shape");
                for (const auto& d:v.at("shape").array) shape.push_back(d.uint());
                // Accept both serialized conv variants; the physical layout is identical.
                auto want=it->second.second;
                if (name.ends_with("conv1d.weight") && shape==std::vector<std::uint64_t>{8192,4}) want=shape;
                if (shape!=want || v.at("dtype").string()!=it->second.first) throw std::runtime_error("tensor contract mismatch: "+name);
                std::uint64_t bytes=it->second.first=="BF16" ? 2 : it->second.first=="F32" ? 4 : 1;
                for (auto d:shape) { if (d && bytes>std::numeric_limits<std::uint64_t>::max()/d) throw std::runtime_error("shape overflow"); bytes*=d; }
                if (bytes!=end-begin) throw std::runtime_error("tensor size mismatch");
                auto dest=abi::align_up_u64(allocation_bytes_);
                if (allocation_bytes_ && !dest) throw std::runtime_error("alignment overflow");
                allocation_bytes_=add(dest,bytes); payload_bytes_=add(payload_bytes_,bytes);
                if (!sources.emplace(name,Source{dir/shard,8+len+begin,bytes,dest}).second) throw std::runtime_error("duplicate tensor");
                tensors_.emplace(name,LoadedTensor{nullptr,it->second.first,std::move(shape),bytes});
            }
            std::sort(ranges.begin(),ranges.end());
            for (std::size_t i=1;i<ranges.size();++i) if (ranges[i].first<ranges[i-1].second) throw std::runtime_error("overlapping safetensors tensors");
        }
        if (sources.size()!=expected.size()) throw std::runtime_error("missing language weights");
        check(cudaMalloc(&storage_,allocation_bytes_));
        Pinned staging;
        // Group by shard and offset to stream in disk order, bounded host memory.
        std::vector<std::pair<std::string,Source>> ordered(sources.begin(),sources.end());
        std::sort(ordered.begin(),ordered.end(),[](const auto& a,const auto& b) { return a.second.path==b.second.path ? a.second.offset<b.second.offset : a.second.path<b.second.path; });
        std::ifstream f; std::filesystem::path opened;
        for (const auto& [name,src]:ordered) {
            if (opened!=src.path) { f.close(); f.open(src.path,std::ios::binary); opened=src.path; }
            f.seekg(src.offset); auto dst=static_cast<char*>(storage_)+src.destination;
            for (std::uint64_t done=0;done<src.bytes;) {
                auto n=std::min<std::uint64_t>(8<<20,src.bytes-done);
                if (!f.read(static_cast<char*>(staging.data),n)) throw std::runtime_error("truncated tensor data");
                check(cudaMemcpy(dst+done,staging.data,n,cudaMemcpyHostToDevice)); done+=n;
            }
            tensors_.at(name).data=dst;
        }
        auto bf=[&](const std::string& name) { return static_cast<const __nv_bfloat16*>(tensors_.at(prefix+name).data); };
        auto nv=[&](const std::string& name,int n,int k) -> ops::Nvfp4Weight {
            return {static_cast<const std::uint8_t*>(tensors_.at(prefix+name+".weight").data),
                    static_cast<const std::uint8_t*>(tensors_.at(prefix+name+".weight_scale").data),
                    static_cast<const float*>(tensors_.at(prefix+name+".weight_scale_2").data),n,k};
        };
        weights_.embedding=bf("embed_tokens.weight"); weights_.final_norm=bf("norm.weight");
        for (int l=0;l<32;++l) {
            auto& w=weights_.layers[l]; auto p="layers."+std::to_string(l)+".";
            w.input_norm=bf(p+"input_layernorm.weight"); w.post_norm=bf(p+"post_attention_layernorm.weight");
            w.gate=nv(p+"mlp.gate_proj",12288,4096); w.up=nv(p+"mlp.up_proj",12288,4096); w.down=nv(p+"mlp.down_proj",4096,12288);
            if (l%4==3) {
                p+="self_attn."; w.q_proj=bf(p+"q_proj.weight"); w.k_proj=bf(p+"k_proj.weight");
                w.v_proj=bf(p+"v_proj.weight"); w.o_proj=bf(p+"o_proj.weight");
                w.q_norm=bf(p+"q_norm.weight"); w.k_norm=bf(p+"k_norm.weight");
            } else {
                p+="linear_attn."; w.qkv=nv(p+"in_proj_qkv",8192,4096); w.z=nv(p+"in_proj_z",4096,4096); w.out=nv(p+"out_proj",4096,4096);
                w.a=bf(p+"in_proj_a.weight"); w.b=bf(p+"in_proj_b.weight"); w.conv=bf(p+"conv1d.weight");
                w.A_log=bf(p+"A_log"); w.dt_bias=bf(p+"dt_bias"); w.gated_norm=bf(p+"norm.weight");
            }
        }
    } catch (...) { free(); throw; }
}
}
