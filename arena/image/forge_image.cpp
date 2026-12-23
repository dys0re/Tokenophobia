#include "arena/image/image.hpp"
#include "core/abi/model.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <tuple>

namespace tp::arena {
namespace {
using host::Status;
using namespace abi::offline;
Status bad(const char* why) { return {host::StatusCode::kCorruptImage,why}; }
template<class T> T pod(std::span<const std::byte> bytes, std::size_t offset) {
    T value{}; std::memcpy(&value,bytes.data()+offset,sizeof(T)); return value;
}
bool zero(std::span<const std::byte> bytes) {
    return std::all_of(bytes.begin(),bytes.end(),[](auto v){return v==std::byte{};});
}
template<class T, std::size_t N> bool zero(const T (&value)[N]) {
    return zero(std::span<const std::byte>{std::as_bytes(std::span{value})});
}
template<std::size_t N> std::string_view name(const char (&value)[N]) {
    const auto end=static_cast<const char*>(std::memchr(value,0,N));
    if (!end || end==value || !zero(std::as_bytes(std::span{end, N-static_cast<std::size_t>(end-value)}))) return {};
    return {value,static_cast<std::size_t>(end-value)};
}
Status envelope(std::span<const std::byte> bytes, const char* magic, ImageHeader& out) {
    static_assert(std::endian::native==std::endian::little);
    if (bytes.size()<sizeof(ImageHeader)) return bad("truncated Forge header");
    auto h=pod<ImageHeader>(bytes,0);
    if (std::memcmp(h.magic,magic,8) || h.version!=1 || h.header_size!=64 || h.flags || !zero(h.reserved) ||
        h.file_size!=bytes.size() || h.payload_size!=bytes.size()-64) return bad("invalid Forge envelope");
    std::uint32_t crc=0xffffffffu;
    for (std::size_t i=0;i<bytes.size();++i) {
        crc^=(i>=20 && i<24) ? 0 : std::to_integer<std::uint8_t>(bytes[i]);
        for (unsigned bit=0;bit<8;++bit) crc=(crc>>1)^(0xedb88320u & (0u-(crc&1u)));
    }
    if (~crc!=h.crc32) return bad("Forge CRC32 mismatch");
    out=h; return {};
}
}

// Called by the common loader when the canonical Forge magic is present.
Status deserialize_forge_memory(std::span<const std::byte> bytes, MemoryPlan& out) {
    ImageHeader envelope_header{};
    auto status=envelope(bytes,"TPMEMRY\0",envelope_header); if (!status) return status;
    if (bytes.size()<192) return bad("truncated Forge memory header");
    const auto h=pod<PlanHeader>(bytes,64);
    if (h.region_count!=12 || h.workspace_count!=9 || h.alignment!=256 || h.flags || !zero(h.reserved) ||
        bytes.size()!=192+12*64+9*64) return bad("invalid Forge memory descriptor counts");
    MemoryPlan plan; plan.profile=pod<abi::TargetProfile>(bytes,128); plan.arena_bytes=h.arena_bytes;
    const auto& p=plan.profile;
    if (p.reserved || !zero(bytes.subspan(184,8)) ||
        p.vram_budget_bytes<h.total_bytes || p.external_reserve>h.total_bytes ||
        h.arena_bytes!=h.total_bytes-p.external_reserve || h.free_bytes!=p.vram_budget_bytes-h.total_bytes ||
        h.required_headroom>h.free_bytes) return bad("invalid Forge budget or TargetProfile");
    constexpr const char* names[]={"W_BASE","W_LEXICON","KV_DATA","KV_SCALE","FRONTIER_BANKS",
        "DELTA_PRIMARY","DELTA_AUX","FRAME_RING","WORKSPACE_COLORED","WEIGHT_LAYOUT_META","CONTROL","GRAPH_RUNTIME"};
    std::uint64_t end=0;
    for (unsigned i=0;i<12;++i) {
        const auto r=pod<RegionRecord>(bytes,192+i*64);
        const bool external=i==11;
        if (name(r.name)!=names[i] || r.kind!=static_cast<unsigned>(external) || r.alignment!=256 ||
            !zero(r.reserved) || end>std::numeric_limits<std::uint64_t>::max()-256 ||
            r.offset!=end+(external ? 0 : 256) || r.offset>h.total_bytes ||
            !r.bytes || r.bytes>h.total_bytes-r.offset) return bad("invalid Forge region bounds/order");
        end=r.offset+r.bytes;
        if (external) {
            if (r.offset!=h.arena_bytes || r.bytes!=p.external_reserve || end!=h.total_bytes)
                return bad("invalid external reserve");
        } else {
            if (end>h.total_bytes || h.total_bytes-end<256) return bad("missing region guard");
            end+=256;
            const auto lifecycle=i==8 ? abi::PartitionLifecycle::Aliased :
                (i==5 || i==6 ? abi::PartitionLifecycle::Reserved : abi::PartitionLifecycle::Permanent);
            plan.allocations.push_back({static_cast<abi::PartitionId>(i),lifecycle,r.offset,r.bytes,256});
        }
    }
    // Validate coloring without relying on JSON or assuming cross-stream ordering.
    constexpr const char* ws_names[]={"WS_ATTN","WS_CONTROL","WS_DEQUANT","WS_GDN","WS_GEMM","WS_GUARD","WS_HIDDEN","WS_MLP","WS_VISION"};
    constexpr unsigned shares[]={8,1,8,8,8,3,4,8,16}, begins[]={3,0,1,4,0,0,0,2,0}, ends[]={4,5,2,5,5,5,5,3,1};
    std::vector<WorkspaceRecord> workspace;
    for (unsigned i=0;i<9;++i) {
        auto r=pod<WorkspaceRecord>(bytes,192+12*64+i*64);
        if (name(r.name)!=ws_names[i] || r.reserved || r.color>=9 || (r.offset&255) ||
            r.offset>p.workspace_bytes || r.bytes>p.workspace_bytes-r.offset ||
            r.bytes!=abi::align_up_u64((p.workspace_bytes/64)*shares[i]+(p.workspace_bytes%64)*shares[i]/64) ||
            r.first_use!=begins[i] || r.last_use!=ends[i]) return bad("invalid Forge workspace lifetime/size");
        for (const auto& other:workspace) {
            const bool overlap=r.offset<other.offset+other.bytes && other.offset<r.offset+r.bytes;
            if (overlap && r.first_use<other.last_use && other.first_use<r.last_use)
                return bad("simultaneous Forge workspace alias");
            if (r.color==other.color && r.offset!=other.offset) return bad("inconsistent workspace color");
        }
        workspace.push_back(r);
    }
    status=validate_memory_plan(plan); if (!status) return bad(status.message().c_str());
    out=std::move(plan); return {};
}

Status deserialize_manifest(std::span<const std::byte> bytes, CheckpointManifest& out) {
    ImageHeader ih{}; auto status=envelope(bytes,"TPMANIF\0",ih); if (!status) return status;
    if (bytes.size()<256) return bad("truncated Forge manifest");
    CheckpointManifest manifest; manifest.header=pod<ObjectHeader>(bytes,64);
    const auto& h=manifest.header;
    if (!h.tensor_count || h.tensor_bytes!=sizeof(SourceTensorRecord) || h.artifact_bytes!=sizeof(ArtifactRecord) ||
        (h.artifact_count!=2 && h.artifact_count!=3) || h.tensor_offset!=256 ||
        h.tensor_count>(bytes.size()-256)/sizeof(SourceTensorRecord)) return bad("invalid Forge manifest counts");
    const auto tensor_end=256+std::uint64_t{h.tensor_count}*sizeof(SourceTensorRecord);
    const auto artifact_start=abi::align_up_u64(tensor_end);
    const auto artifact_end=artifact_start+std::uint64_t{h.artifact_count}*sizeof(ArtifactRecord);
    if (artifact_start>bytes.size() || artifact_end>bytes.size() || h.json_offset!=abi::align_up_u64(artifact_end) ||
        h.json_offset>=bytes.size() || !zero(bytes.subspan(128,128)) ||
        !zero(bytes.subspan(tensor_end,artifact_start-tensor_end)) ||
        !zero(bytes.subspan(artifact_end,h.json_offset-artifact_end))) return bad("invalid Forge manifest offsets/padding");
    std::set<std::string> names;
    std::map<std::uint32_t,std::uint64_t> shard_sizes;
    std::vector<std::tuple<std::uint32_t,std::uint64_t,std::uint64_t>> spans;
    for (unsigned i=0;i<h.tensor_count;++i) {
        auto r=pod<SourceTensorRecord>(bytes,256+i*sizeof(SourceTensorRecord));
        if (name(r.name).empty() || !names.emplace(name(r.name)).second || !r.rank || r.rank>8 ||
            r.reserved || !zero(r.padding) || !r.source_bytes || r.offset>r.source_bytes ||
            r.bytes>r.source_bytes-r.offset || r.shard_index>=h.tensor_count)
            return bad("invalid source tensor name/bounds/rank");
        const auto width=r.dtype==0 ? 2u : r.dtype==2 ? 4u : (r.dtype==3 || r.dtype==6) ? 1u : 0u;
        if (!width) return bad("invalid source tensor dtype");
        std::uint64_t size=width;
        for (unsigned j=0;j<8;++j) {
            if (j>=r.rank) { if (r.extent[j]) return bad("nonzero unused tensor extent"); }
            else {
                if (!r.extent[j] || size>std::numeric_limits<std::uint64_t>::max()/r.extent[j])
                    return bad("source tensor shape overflow");
                size*=r.extent[j];
            }
        }
        if (size!=r.bytes) return bad("source tensor shape/size mismatch");
        auto [it,inserted]=shard_sizes.emplace(r.shard_index,r.source_bytes);
        if (!inserted && it->second!=r.source_bytes) return bad("inconsistent source shard size");
        spans.emplace_back(r.shard_index,r.offset,r.offset+r.bytes);
        manifest.tensors.push_back(r);
    }
    std::sort(spans.begin(),spans.end());
    for (std::size_t i=1;i<spans.size();++i)
        if (std::get<0>(spans[i-1])==std::get<0>(spans[i]) && std::get<2>(spans[i-1])>std::get<1>(spans[i]))
            return bad("overlapping source tensors");
    std::uint32_t expected_shard=0;
    for (const auto& [index,size]:shard_sizes) { (void)size; if (index!=expected_shard++) return bad("noncontiguous source shards"); }
    std::set<unsigned> kinds;
    names.clear();
    for (unsigned i=0;i<h.artifact_count;++i) {
        auto r=pod<ArtifactRecord>(bytes,artifact_start+i*sizeof(ArtifactRecord));
        const auto n=name(r.name);
        if (n.empty() || n.find_first_of("/\\")!=n.npos || n=="." || n==".." ||
            !names.emplace(n).second || !zero(r.reserved) || r.kind<1 || r.kind>h.artifact_count ||
            !kinds.emplace(r.kind).second || r.bytes<64 || r.payload_bytes!=r.bytes-64)
            return bad("invalid Forge companion descriptor");
        manifest.artifacts.push_back(r);
    }
    manifest.metadata.assign(reinterpret_cast<const char*>(bytes.data()+h.json_offset),bytes.size()-h.json_offset);
    // Metadata is not interpreted by the runtime: all trusted bounds are POD.
    if (manifest.metadata.front()!='{' || manifest.metadata.back()!='}') return bad("missing Forge metadata object");
    out=std::move(manifest); return {};
}

Status validate_forge_bundle(std::span<const std::byte> memory, std::span<const std::byte> manifest,
                            MemoryPlan& out_plan, CheckpointManifest& out_manifest) {
    MemoryPlan plan; CheckpointManifest catalog;
    auto status=deserialize_forge_memory(memory,plan); if (!status) return status;
    status=deserialize_manifest(manifest,catalog); if (!status) return status;
    const auto ih=pod<ImageHeader>(memory,0);
    for (const auto& artifact:catalog.artifacts) if (artifact.kind==1) {
        if (artifact.bytes!=memory.size() || artifact.payload_bytes!=ih.payload_size || artifact.crc32!=ih.crc32)
            return bad("manifest/memory linkage mismatch");
    }
    std::uint64_t total=0,head=0;
    for (const auto& tensor:catalog.tensors) {
        if (tensor.bytes>std::numeric_limits<std::uint64_t>::max()-total) return bad("catalog byte overflow");
        total+=tensor.bytes;
        if (name(tensor.name)=="lm_head.weight") head=tensor.bytes;
    }
    if (catalog.tensors.size()!=1096 || total!=abi::kCheckpointWeightBytes || head!=abi::kLmHeadWeightBytes)
        return bad("checkpoint does not match M0 model contract");
    out_plan=std::move(plan); out_manifest=std::move(catalog); return {};
}
}
