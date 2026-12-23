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
