#include "arena/image/image.hpp"
#include <bit>
#include <cstring>
#include <fstream>
#include <limits>
#include <algorithm>
namespace tp::arena {
namespace {
using host::Status; using host::StatusCode;
Status corrupt(const char* message) { return {StatusCode::kCorruptImage,message}; }
static_assert(std::endian::native == std::endian::little, "v1 binary images require little endian");
// FNV-1a detects accidental damage, including header changes; checksum slot is zeroed.
std::uint64_t checksum(std::span<const std::byte> data) {
    std::uint64_t hash=14695981039346656037ull;
    for (std::size_t i=0;i<data.size();++i) {
        auto value=(i>=16 && i<24) ? 0 : std::to_integer<unsigned char>(data[i]);
        hash=(hash^value)*1099511628211ull;
    }
    return hash;
}
template<class Header,class Record>
Status encode(Header header, const std::vector<Record>& records, BinaryImage& out) {
    if (records.size()>std::numeric_limits<std::uint32_t>::max() ||
        records.size()>(std::numeric_limits<std::size_t>::max()-sizeof(Header))/sizeof(Record))
        return corrupt("record count overflow");
    header.version=abi::kImageVersion; header.header_bytes=sizeof(Header);
    header.record_count=static_cast<std::uint32_t>(records.size()); header.record_bytes=sizeof(Record);
    header.total_bytes=sizeof(Header)+records.size()*sizeof(Record); header.checksum=0;
    BinaryImage result(static_cast<std::size_t>(header.total_bytes));
    std::memcpy(result.data(),&header,sizeof(Header));
    if (!records.empty()) std::memcpy(result.data()+sizeof(Header),records.data(),records.size()*sizeof(Record));
    header.checksum=checksum(result); std::memcpy(result.data(),&header,sizeof(Header));
    out=std::move(result); return {};
}
template<class Header,class Record>
Status decode(std::span<const std::byte> data, std::uint64_t magic, Header& header, std::vector<Record>& records) {
    if (data.size()<sizeof(Header)) return corrupt("truncated header");
    std::memcpy(&header,data.data(),sizeof(Header));
    if (header.magic!=magic || header.version!=abi::kImageVersion || header.header_bytes!=sizeof(Header) ||
        header.record_bytes!=sizeof(Record)) return corrupt("bad image magic, version or record/header size");
    // Check division before multiplication, before allocating any host memory.
    if (header.record_count>(data.size()-sizeof(Header))/sizeof(Record) ||
        header.total_bytes!=data.size() ||
        sizeof(Header)+std::uint64_t{header.record_count}*sizeof(Record)!=header.total_bytes)
        return corrupt("record count or image length mismatch");
    if (header.checksum!=checksum(data)) return corrupt("image checksum mismatch");
    records.resize(header.record_count);
    if (!records.empty()) std::memcpy(records.data(),data.data()+sizeof(Header),records.size()*sizeof(Record));
    return {};
}
}
host::Status serialize_memory_plan(const MemoryPlan& plan, BinaryImage& out) {
    auto status=validate_memory_plan(plan); if (!status) return status;
    abi::MemoryPlanHeader header{}; header.magic=abi::kMemoryMagic;
    header.profile=plan.profile; header.arena_bytes=plan.arena_bytes;
    return encode(header,plan.allocations,out);
}
host::Status deserialize_forge_memory(std::span<const std::byte>, MemoryPlan&);
host::Status deserialize_memory_plan(std::span<const std::byte> bytes, MemoryPlan& out) {
    if (bytes.size()>=8 && std::memcmp(bytes.data(),"TPMEMRY\0",8)==0)
        return deserialize_forge_memory(bytes,out);
    abi::MemoryPlanHeader header{}; MemoryPlan plan;
    auto status=decode(bytes,abi::kMemoryMagic,header,plan.allocations); if (!status) return status;
    plan.profile=header.profile; plan.arena_bytes=header.arena_bytes;
    status=validate_memory_plan(plan); if (!status) return corrupt(status.message().c_str());
    out=std::move(plan); return {};
}
host::Status validate_manifest(const Manifest& manifest) {
    std::vector<std::pair<std::uint64_t,std::uint64_t>> spans;
    std::vector<std::string> names;
    for (const auto& r:manifest.tensors) {
        auto terminator=static_cast<const char*>(std::memchr(r.name,0,sizeof(r.name)));
        if (!terminator || terminator==r.name || !r.bytes || (r.offset&255) ||
            r.offset>manifest.weights_bytes || r.bytes>manifest.weights_bytes-r.offset ||
            r.rank==0 || r.rank>4 || static_cast<unsigned>(r.dtype)>static_cast<unsigned>(abi::DType::U8) || r.reserved)
            return corrupt("invalid manifest tensor bounds, name, rank or dtype");
        unsigned bits=r.dtype==abi::DType::NVFP4 ? 4 :
            (r.dtype==abi::DType::U8 || r.dtype==abi::DType::FP8_E4M3 ? 8 :
            (r.dtype==abi::DType::FP32 || r.dtype==abi::DType::I32 ? 32 : 16));
        std::uint64_t elements=1;
        for (unsigned i=0;i<r.rank;++i) {
            if (!r.extent[i] || elements>std::numeric_limits<std::uint64_t>::max()/r.extent[i])
                return corrupt("manifest extent overflow");
            elements*=r.extent[i];
        }
        if (elements>std::numeric_limits<std::uint64_t>::max()/bits ||
            (elements*bits)/8+((elements*bits)%8!=0)>r.bytes)
            return corrupt("manifest payload too small");
        // Nonzero strides must also describe a span contained in the payload.
        std::uint64_t last=0;
        for (unsigned i=0;i<r.rank;++i) {
            auto delta=std::uint64_t{r.extent[i]-1}*r.stride_bytes[i];
            if (delta>std::numeric_limits<std::uint64_t>::max()-last) return corrupt("manifest stride overflow");
            last+=delta;
        }
        if (last>r.bytes || (bits+7)/8>r.bytes-last) return corrupt("manifest strided bounds");
        names.emplace_back(r.name,terminator);
        spans.emplace_back(r.offset,r.offset+r.bytes);
    }
    std::sort(names.begin(),names.end());
    if (std::adjacent_find(names.begin(),names.end())!=names.end()) return corrupt("duplicate tensor names");
    std::sort(spans.begin(),spans.end());
    for (std::size_t i=1;i<spans.size();++i) if (spans[i-1].second>spans[i].first) return corrupt("overlapping tensors");
    return {};
}
host::Status serialize_manifest(const Manifest& manifest, BinaryImage& out) {
    auto status=validate_manifest(manifest); if (!status) return status;
    abi::ManifestHeader header{}; header.magic=abi::kManifestMagic; header.weights_bytes=manifest.weights_bytes;
    return encode(header,manifest.tensors,out);
}
host::Status deserialize_manifest(std::span<const std::byte> bytes, Manifest& out) {
    Manifest manifest; abi::ManifestHeader header{};
    auto status=decode(bytes,abi::kManifestMagic,header,manifest.tensors); if (!status) return status;
    manifest.weights_bytes=header.weights_bytes;
    status=validate_manifest(manifest); if (!status) return status;
    out=std::move(manifest); return {};
}
host::Status write_image(const std::string& path, std::span<const std::byte> bytes) {
    if (bytes.size()>static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) return corrupt("file too large");
    std::ofstream file(path,std::ios::binary|std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()),static_cast<std::streamsize>(bytes.size()));
    file.close();
    return file ? host::Status{} : corrupt("image write failed");
}
host::Status read_image(const std::string& path, BinaryImage& out) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    auto end=file.tellg();
    if (!file || end<0 || static_cast<std::uint64_t>(end)>std::numeric_limits<std::size_t>::max() ||
        static_cast<std::uint64_t>(end)>static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        return corrupt("image size unavailable");
    BinaryImage data(static_cast<std::size_t>(end)); file.seekg(0);
    file.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(data.size()));
    if (!file) return corrupt("truncated file read");
    out=std::move(data); return {};
}
}
