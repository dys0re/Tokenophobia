#pragma once
#include "core/abi/scalar.hpp"
#include "core/abi/device_spec.hpp"
#include "core/abi/tensor.hpp"
namespace tp::abi {
enum class PartitionId : std::uint32_t {
    Weights, Lexicon, KvData, KvScale, FrontierBanks, DeltaPrimary, DeltaAux,
    FrameRing, Workspace, WeightLayoutMeta, Control, Count
};
enum class PartitionLifecycle : std::uint32_t { Permanent, Reserved, Aliased };
struct alignas(16) AllocationRecord {
    PartitionId partition;
    PartitionLifecycle lifecycle;
    ByteOffset offset;
    std::uint64_t bytes, guard_bytes;
};
inline constexpr std::uint64_t kMemoryMagic = 0x31594d454d5054ull;
inline constexpr std::uint64_t kManifestMagic = 0x31464e414d5054ull;
inline constexpr std::uint32_t kImageVersion = 1;
struct alignas(16) MemoryPlanHeader {
    std::uint64_t magic;
    std::uint32_t version, header_bytes;
    std::uint64_t checksum, total_bytes;
    std::uint32_t record_count, record_bytes;
    std::uint64_t arena_bytes;
    TargetProfile profile;
};
struct alignas(16) ManifestHeader {
    std::uint64_t magic;
    std::uint32_t version, header_bytes;
    std::uint64_t checksum, total_bytes;
    std::uint32_t record_count, record_bytes;
    std::uint64_t weights_bytes;
};
// Names use a fixed UTF-8 byte slot; tensor offsets refer to a separate .tpweights image.
struct alignas(16) ManifestTensorRecord {
    char name[128];
    ByteOffset offset;
    std::uint64_t bytes;
    std::uint32_t extent[4], stride_bytes[4];
    DType dtype;
    std::uint16_t rank;
    std::uint32_t layout;
    std::uint64_t reserved;
};
struct alignas(16) WorkspaceRequirement {
    std::uint32_t resource_id, alignment;
    std::uint64_t bytes;
    std::uint32_t first_use, last_use, stream_id, flags;
};
static_assert(sizeof(AllocationRecord) == 32 && std::is_trivially_copyable_v<AllocationRecord>);
static_assert(sizeof(MemoryPlanHeader) == 112 && std::is_trivially_copyable_v<MemoryPlanHeader>);
static_assert(sizeof(ManifestHeader) == 48 && std::is_trivially_copyable_v<ManifestHeader>);
static_assert(sizeof(ManifestTensorRecord) == 192 && std::is_trivially_copyable_v<ManifestTensorRecord>);
static_assert(sizeof(WorkspaceRequirement) == 32 && std::is_trivially_copyable_v<WorkspaceRequirement>);
}
