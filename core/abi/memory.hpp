#pragma once
#include <cstddef>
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

// Canonical Forge artifact wire records. Runtime allocation snapshots above use
// different magic: packed device offsets must never be mistaken for source-shard
// offsets. All padding here is explicit and zero; see forge/ABI.md.
namespace tp::abi::offline {
struct ImageHeader {
    char magic[8];
    std::uint32_t version, header_size, flags, crc32;
    std::uint64_t payload_size, file_size;
    std::uint8_t reserved[24];
};
struct PlanHeader {
    std::uint64_t arena_bytes, total_bytes, required_headroom, free_bytes;
    std::uint32_t region_count, workspace_count, alignment, flags;
    std::uint8_t reserved[16];
};
struct RegionRecord {
    char name[32];
    std::uint64_t offset, bytes;
    std::uint32_t kind, alignment;
    std::uint8_t reserved[8];
};
struct WorkspaceRecord {
    char name[32];
    std::uint64_t offset, bytes;
    std::uint32_t first_use, last_use, color, reserved;
};
struct ObjectHeader {
    std::uint8_t fingerprint[32];
    std::uint32_t tensor_count, artifact_count, tensor_bytes, artifact_bytes;
    std::uint64_t tensor_offset, json_offset;
};
struct SourceTensorRecord {
    char name[96];
    std::uint32_t dtype, rank;
    std::uint64_t offset, bytes;
    std::uint32_t extent[8], shard_index, reserved;
    std::uint64_t source_bytes;
    std::uint8_t padding[8];
};
struct ArtifactRecord {
    char name[32];
    std::uint8_t sha256[32];
    std::uint64_t bytes, payload_bytes;
    std::uint32_t crc32, kind;
    std::uint8_t reserved[40];
};
static_assert(sizeof(ImageHeader)==64 && offsetof(ImageHeader,crc32)==20);
static_assert(sizeof(PlanHeader)==64 && sizeof(RegionRecord)==64 && sizeof(WorkspaceRecord)==64);
static_assert(sizeof(ObjectHeader)==64 && sizeof(SourceTensorRecord)==176 && sizeof(ArtifactRecord)==128);
static_assert(offsetof(SourceTensorRecord,source_bytes)==160);
static_assert(std::is_trivially_copyable_v<SourceTensorRecord> && std::is_standard_layout_v<ImageHeader>);
}
