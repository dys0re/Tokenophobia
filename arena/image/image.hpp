#pragma once
#include "arena/layout/memory_plan.hpp"
#include <span>
#include <cstddef>
namespace tp::arena {
using BinaryImage = std::vector<std::byte>;
struct Manifest {
    std::uint64_t weights_bytes = 0;
    std::vector<abi::ManifestTensorRecord> tensors;
};
// Version 1 images are little-endian native ABI records; no pointers or CUDA types.
host::Status serialize_memory_plan(const MemoryPlan&, BinaryImage&);
host::Status deserialize_memory_plan(std::span<const std::byte>, MemoryPlan&);
host::Status validate_manifest(const Manifest&);
host::Status serialize_manifest(const Manifest&, BinaryImage&);
host::Status deserialize_manifest(std::span<const std::byte>, Manifest&);
host::Status write_image(const std::string& path, std::span<const std::byte>);
host::Status read_image(const std::string& path, BinaryImage&);
}

namespace tp::arena {
// Source checkpoint catalog, intentionally distinct from a packed-device Manifest.
struct CheckpointManifest {
    abi::offline::ObjectHeader header{};
    std::vector<abi::offline::SourceTensorRecord> tensors;
    std::vector<abi::offline::ArtifactRecord> artifacts;
    std::string metadata; // Opaque offline metadata; never used for runtime bounds.
};
host::Status deserialize_manifest(std::span<const std::byte>, CheckpointManifest&);
// Checks both images and their manifest linkage. SHA256 companion verification
// remains the offline compiler's validate_bundle responsibility.
host::Status validate_forge_bundle(std::span<const std::byte> memory,
                                 std::span<const std::byte> manifest,
                                 MemoryPlan&, CheckpointManifest&);
}
