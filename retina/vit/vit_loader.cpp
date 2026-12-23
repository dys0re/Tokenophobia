#include "retina/vit/vit_loader.hpp"
#include "core/abi/scalar.hpp"
#include "cortex/trunk/json.hpp"
#include <algorithm>
#include <fstream>
#include <limits>
#include <set>

namespace tp::retina {
namespace json = tp::cortex::trunk::detail;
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
VitLoader::~VitLoader() { free(); }
void VitLoader::free() noexcept {
    if (storage_) cudaFree(storage_);
    storage_=nullptr; tensors_.clear(); weights_={}; payload_bytes_=allocation_bytes_=0;
}
void VitLoader::load(const std::filesystem::path& dir) {
    if (storage_) throw std::runtime_error("checkpoint already loaded");
    try {
        std::ifstream index_file(dir/"model.safetensors.index.json",std::ios::binary);
        if (!index_file) throw std::runtime_error("missing checkpoint index");
        auto index=json::JsonParser(read(index_file,std::filesystem::file_size(dir/"model.safetensors.index.json"))).parse();
        const auto& map=index.at("weight_map");
        if (map.kind!=json::Json::Object) throw std::runtime_error("invalid weight map");
        std::map<std::string,std::pair<std::string,std::vector<std::uint64_t>>> expected;
        const std::string prefix="model.visual.";
        auto expect_linear=[&](std::string n,std::vector<std::uint64_t> shape) {
            expected.emplace(prefix+n+".weight",std::make_pair("BF16",shape));
            expected.emplace(prefix+n+".bias",std::make_pair("BF16",std::vector<std::uint64_t>{shape[0]}));
        };
        expect_linear("patch_embed.proj",{1152,3,2,16,16});
        expect_linear("merger.norm",{1152}); expect_linear("merger.linear_fc1",{4608,4608});
        expect_linear("merger.linear_fc2",{4096,4608});
        expected.emplace(prefix+"pos_embed.weight",std::make_pair("BF16",std::vector<std::uint64_t>{2304,1152}));
        for (int i=0;i<27;++i) {
            auto p="blocks."+std::to_string(i)+".";
            expect_linear(p+"norm1",{1152}); expect_linear(p+"norm2",{1152});
            expect_linear(p+"attn.qkv",{3456,1152}); expect_linear(p+"attn.proj",{1152,1152});
            expect_linear(p+"mlp.linear_fc1",{4304,1152}); expect_linear(p+"mlp.linear_fc2",{1152,4304});
        }
        std::set<std::string> shards;
        for (const auto& [name,j]:map.object) if (name.starts_with(prefix)) {
            if (!expected.contains(name)) throw std::runtime_error("unexpected visual tensor: "+name);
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
            auto header=json::JsonParser(read(f,len)).parse();
            std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
            for (const auto& [name,v]:header.object) {
                if (name=="__metadata__") continue;
                const auto& offsets=v.at("data_offsets");
                if (offsets.kind!=json::Json::Array || offsets.array.size()!=2) throw std::runtime_error("invalid offsets");
                auto begin=offsets.array[0].uint(),end=offsets.array[1].uint();
                if (end<begin || end>file_bytes-8-len) throw std::runtime_error("invalid tensor range");
                ranges.emplace_back(begin,end);
                auto it=expected.find(name); if (it==expected.end()) continue;
                if (map.at(name).string()!=shard) throw std::runtime_error("shard/index disagreement");
                std::vector<std::uint64_t> shape;
                if (v.at("shape").kind!=json::Json::Array) throw std::runtime_error("invalid shape");
                for (const auto& d:v.at("shape").array) shape.push_back(d.uint());
                auto want=it->second.second;
                if (shape!=want || v.at("dtype").string()!=it->second.first) throw std::runtime_error("tensor contract mismatch: "+name);
                std::uint64_t bytes=it->second.first=="BF16" ? 2 : it->second.first=="F32" ? 4 : 1;
                for (auto d:shape) { if (d && bytes>std::numeric_limits<std::uint64_t>::max()/d) throw std::runtime_error("shape overflow"); bytes*=d; }
                if (bytes!=end-begin) throw std::runtime_error("tensor size mismatch");
                auto dest=abi::align_up_u64(allocation_bytes_);
                if (allocation_bytes_ && !dest) throw std::runtime_error("alignment overflow");
                allocation_bytes_=add(dest,bytes); payload_bytes_=add(payload_bytes_,bytes);
                if (!sources.emplace(name,Source{dir/shard,8+len+begin,bytes,dest}).second) throw std::runtime_error("duplicate tensor");
                tensors_.emplace(name,VitTensor{nullptr,it->second.first,std::move(shape),bytes});
            }
            std::sort(ranges.begin(),ranges.end());
            for (std::size_t i=1;i<ranges.size();++i) if (ranges[i].first<ranges[i-1].second) throw std::runtime_error("overlapping safetensors tensors");
        }
        if (sources.size()!=expected.size()) throw std::runtime_error("missing visual weights");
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
        auto linear=[&](const std::string& n) -> VitLinear { return {bf(n+".weight"),bf(n+".bias")}; };
        weights_.patch=linear("patch_embed.proj"); weights_.pos_embed=bf("pos_embed.weight");
        weights_.merger_norm=linear("merger.norm"); weights_.merger_fc1=linear("merger.linear_fc1");
        weights_.merger_fc2=linear("merger.linear_fc2");
        for (int i=0;i<27;++i) {
            auto p="blocks."+std::to_string(i)+"."; auto& w=weights_.blocks[i];
            w.norm1=linear(p+"norm1"); w.norm2=linear(p+"norm2");
            w.qkv=linear(p+"attn.qkv"); w.proj=linear(p+"attn.proj");
            w.fc1=linear(p+"mlp.linear_fc1"); w.fc2=linear(p+"mlp.linear_fc2");
        }
    } catch (...) { free(); throw; }
}
}
