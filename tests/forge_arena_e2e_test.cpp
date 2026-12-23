#include "arena/image/image.hpp"
#include "core/abi/model.hpp"
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace tp;
namespace {
void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }
void require(host::Status status) { if (!status) throw std::runtime_error(status.message()); }
void crc(arena::BinaryImage& b) {
    std::uint32_t value=0xffffffffu;
    for (std::size_t i=0;i<b.size();++i) {
        value^=(i>=20 && i<24) ? 0 : std::to_integer<std::uint8_t>(b[i]);
        for (unsigned j=0;j<8;++j) value=(value>>1)^(0xedb88320u & (0u-(value&1u)));
    }
    value=~value; std::memcpy(b.data()+20,&value,4);
}
template<class T> void put(arena::BinaryImage& bytes,std::size_t offset,T value) {
    std::memcpy(bytes.data()+offset,&value,sizeof(value)); crc(bytes);
}
}
int main(int argc,char** argv) try {
    check(argc==2,"usage: tp_forge_arena_e2e BUNDLE_DIRECTORY");
    const std::filesystem::path root=argv[1];
    arena::BinaryImage memory,manifest,other;
    require(arena::read_image((root/"model.tpmemory").string(),memory));
    require(arena::read_image((root/"model.tpmanifest").string(),manifest));
    require(arena::read_image((root/"other.tpmemory").string(),other));
    arena::MemoryPlan plan; arena::CheckpointManifest catalog;
    require(arena::validate_forge_bundle(memory,manifest,plan,catalog));
    check(catalog.tensors.size()==1096,"full real-checkpoint tensor catalog required");
    require(arena::validate_memory_plan(plan));
    arena::MemoryPlan direct;
    require(arena::deserialize_memory_plan(memory,direct));
    check(direct.arena_bytes==plan.arena_bytes && direct.allocations.size()==11,"common arena loader");
    // Every Forge allocation must agree byte-for-byte with the runtime builder.
    arena::MemoryPlan rebuilt; require(arena::build_memory_plan(plan.profile,rebuilt));
    check(rebuilt.arena_bytes==plan.arena_bytes && rebuilt.allocations.size()==plan.allocations.size(),"arena sizes differ");
    check(std::memcmp(rebuilt.allocations.data(),plan.allocations.data(),plan.allocations.size()*sizeof(abi::AllocationRecord))==0,
          "Forge/C++ allocation disagreement");
    arena::BinaryImage snapshot; require(arena::serialize_memory_plan(plan,snapshot));
    require(arena::deserialize_memory_plan(snapshot,direct));
    require(arena::deserialize_memory_plan(other,direct));
    check(!arena::validate_forge_bundle(other,manifest,direct,catalog),"mismatched valid memory/manifest accepted");
    arena::Manifest packed;
    check(!arena::deserialize_manifest(manifest,packed),"source offsets mistaken for packed-device offsets");
    for (const auto offset:{std::size_t{0},std::size_t{16},std::size_t{80},memory.size()-1}) {
        auto bad=memory; bad[offset]^=std::byte{1};
        check(!arena::deserialize_memory_plan(bad,direct),"corrupt memory accepted");
    }
    for (const auto offset:{std::size_t{0},std::size_t{16},std::size_t{80},manifest.size()-1}) {
        auto bad=manifest; bad[offset]^=std::byte{1};
        check(!arena::deserialize_manifest(bad,catalog),"corrupt manifest accepted");
    }
    for (const auto length:{std::size_t{0},std::size_t{63},memory.size()-1})
        check(!arena::deserialize_memory_plan(std::span(memory).first(length),direct),"truncated memory accepted");
    for (const auto length:{std::size_t{0},std::size_t{63},manifest.size()-1})
        check(!arena::deserialize_manifest(std::span(manifest).first(length),catalog),"truncated manifest accepted");
    auto bad=memory; bad.push_back(std::byte{});
    check(!arena::deserialize_memory_plan(bad,direct),"appended memory accepted");
    bad=manifest; bad.push_back(std::byte{});
    check(!arena::deserialize_manifest(bad,catalog),"appended manifest accepted");
    // Recompute CRC to test semantic validation, rather than just the checksum.
    bad=memory; put(bad,192+32,std::uint64_t{0});
    check(!arena::deserialize_memory_plan(bad,direct),"missing leading guard accepted");
    bad=memory; put(bad,64+32,std::uint32_t{0xffffffff});
    check(!arena::deserialize_memory_plan(bad,direct),"region count overflow accepted");
    bad=memory; put(bad,192+40,std::numeric_limits<std::uint64_t>::max());
    check(!arena::deserialize_memory_plan(bad,direct),"region size overflow accepted");
    bad=memory; put(bad,192+12*64+48,std::uint32_t{0});
    check(!arena::deserialize_memory_plan(bad,direct),"invalid workspace lifetime accepted");
    bad=manifest; put(bad,64+32,std::uint32_t{0xffffffff});
    check(!arena::deserialize_manifest(bad,catalog),"tensor count overflow accepted");
    bad=manifest; put(bad,256+104,std::numeric_limits<std::uint64_t>::max());
    check(!arena::deserialize_manifest(bad,catalog),"source tensor overflow accepted");
    bad=manifest; put(bad,256+160,std::uint64_t{1});
    check(!arena::deserialize_manifest(bad,catalog),"source shard bounds ignored");
    bad=manifest; put(bad,256+96,std::uint32_t{99});
    check(!arena::deserialize_manifest(bad,catalog),"invalid source dtype accepted");
    bad=manifest; put(bad,256+120,std::uint32_t{0});
    check(!arena::deserialize_manifest(bad,catalog),"invalid source shape accepted");
    std::cout << "PASS: Forge real-checkpoint 1096 tensors, 11 guarded partitions, C++ rebuild, linkage and corruption gates\n";
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
