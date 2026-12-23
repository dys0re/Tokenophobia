#pragma once
#include <array>
#include <cuda_bf16.h>
#include <filesystem>
#include <map>
#include <string>
#include <vector>
namespace tp::retina {
using Bf16 = __nv_bfloat16;
struct VitLinear { const Bf16* weight{}; const Bf16* bias{}; };
struct VitBlockWeights { VitLinear norm1, norm2, qkv, proj, fc1, fc2; };
// Typed, non-owning views; the loader must outlive every consumer.
struct VitWeights {
    VitLinear patch, merger_norm, merger_fc1, merger_fc2;
    const Bf16* pos_embed{};
    std::array<VitBlockWeights,27> blocks{};
};
struct VitTensor { void* data{}; std::string dtype; std::vector<std::uint64_t> shape; std::uint64_t bytes{}; };
class VitLoader {
public:
    VitLoader() = default;
    ~VitLoader();
    VitLoader(const VitLoader&) = delete;
    VitLoader& operator=(const VitLoader&) = delete;
    void load(const std::filesystem::path& directory);
    const VitWeights& weights() const { return weights_; }
    const auto& tensors() const { return tensors_; }
    std::uint64_t weight_bytes() const { return payload_bytes_; }
    std::uint64_t allocation_bytes() const { return allocation_bytes_; }
private:
    void free() noexcept;
    void* storage_{};
    VitWeights weights_{};
    std::map<std::string,VitTensor> tensors_;
    std::uint64_t payload_bytes_{}, allocation_bytes_{};
};
}
