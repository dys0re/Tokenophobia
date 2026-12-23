#pragma once
#include "core/abi/scalar.hpp"

namespace tp::abi {
enum class LayerKind : std::uint32_t { GDN, FullAttn };
enum class NormKind : std::uint32_t { RMSNorm, GatedRMSNorm };
struct alignas(16) NormContract {
    NormKind kind;
    float epsilon, weight_offset;
    std::uint32_t flags;
};
struct alignas(16) LayerSpec { std::uint32_t index; LayerKind kind; NormContract norm; };
struct alignas(16) ModelDescriptor {
    std::uint32_t layer_count, vocab_size, hidden_size, compact_lexicon_size;
    std::uint32_t q_heads, kv_heads, head_dim, gdn_layers;
    std::uint32_t gdn_k_heads, gdn_v_heads, gdn_head_dim, conv_kernel;
    std::uint32_t vit_layers, vit_hidden, dense_visual_tokens, max_supported_tape_len;
    std::uint32_t nvfp4_group_size, mrope_sections[3], partial_rotary_num, partial_rotary_den;
    std::uint32_t reserved[2];
};
// Exact checkpoint payload sizes, not device capacity assumptions.
inline constexpr std::uint64_t kCheckpointWeightBytes = 9558604928ull;
inline constexpr std::uint64_t kLmHeadWeightBytes = 2034237440ull;
inline constexpr ModelDescriptor kOpenSkydive9B = {
    32, 248320, 4096, 512, 16, 4, 256, 24, 16, 32, 128, 4,
    27, 1152, 880, 262144, 16, {11,11,10}, 1, 4, {0,0}};
inline constexpr std::uint32_t kFullAttentionIndices[8] = {3,7,11,15,19,23,27,31};
constexpr LayerKind layer_kind(std::uint32_t index) { return index % 4 == 3 ? LayerKind::FullAttn : LayerKind::GDN; }
inline constexpr LayerSpec kLayerSpecs[32] = {
    {0, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {1, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {2, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {3, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {4, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {5, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {6, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {7, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {8, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {9, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {10, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {11, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {12, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {13, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {14, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {15, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {16, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {17, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {18, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {19, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {20, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {21, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {22, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {23, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {24, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {25, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {26, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {27, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {28, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {29, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {30, LayerKind::GDN, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
    {31, LayerKind::FullAttn, {NormKind::RMSNorm, 1e-6f, 1.0f, 0}},
};
static_assert(sizeof(NormContract) == 16 && std::is_trivially_copyable_v<NormContract>);
static_assert(sizeof(LayerSpec) == 32 && std::is_trivially_copyable_v<LayerSpec>);
static_assert(sizeof(ModelDescriptor) == 96 && std::is_trivially_copyable_v<ModelDescriptor>);
}
