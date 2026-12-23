#pragma once
#include "core/abi/device_spec.hpp"
#include "cortex/ops/nvfp4/nvfp4_ops.hpp"
#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace tp::cortex::trunk {
struct LayerWeights {
    const __nv_bfloat16 *input_norm{}, *post_norm{};
    ops::Nvfp4Weight gate, up, down, qkv, z, out;
    const __nv_bfloat16 *a{}, *b{}, *conv{}, *A_log{}, *dt_bias{}, *gated_norm{};
    const __nv_bfloat16 *q_proj{}, *k_proj{}, *v_proj{}, *o_proj{}, *q_norm{}, *k_norm{};
};
struct TrunkWeights {
    const __nv_bfloat16 *embedding{}, *final_norm{};
    std::array<LayerWeights,32> layers{};
};
struct LoadedTensor {
    void* data{};
    std::string dtype;
    std::vector<std::uint64_t> shape;
    std::uint64_t bytes{};
};
// Startup-only owner; forwards consume the non-owning TrunkWeights view.
// Only CompactOnly is supported: no output-head, visual or MTP allocation.
class CheckpointLoader {
public:
    CheckpointLoader() = default;
    ~CheckpointLoader();
    CheckpointLoader(const CheckpointLoader&) = delete;
    CheckpointLoader& operator=(const CheckpointLoader&) = delete;
    void load(const std::filesystem::path& directory,
              abi::ResidencyPolicy policy = abi::ResidencyPolicy::CompactOnly);
    void free() noexcept;
    const TrunkWeights& weights() const { return weights_; }
    std::uint64_t weight_bytes() const { return payload_bytes_; }
    std::uint64_t allocation_bytes() const { return allocation_bytes_; }
    const std::map<std::string,LoadedTensor>& tensors() const { return tensors_; }
private:
    void* storage_{};
    std::uint64_t payload_bytes_{}, allocation_bytes_{};
    TrunkWeights weights_{};
    std::map<std::string,LoadedTensor> tensors_;
};
}
