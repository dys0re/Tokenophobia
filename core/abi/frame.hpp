#pragma once
#include "core/abi/scalar.hpp"
#include "core/abi/state.hpp"
namespace tp::abi {
enum class FrameFormat : std::uint32_t { RGBX8888, BGRX8888, NV12 };
enum class FrameTransport : std::uint32_t { SharedMemory, ImportedExternalMemory };
struct alignas(16) FrameView {
    DeviceAddr planes[2];
    std::uint32_t pitches[2], width, height, format, transport;
    std::uint64_t frame_id, timestamp_ns;
    std::uint32_t color_space, flags;
};
struct alignas(16) VisualTokenPlan {
    DeviceAddr embeddings, position_plan;
    std::uint64_t frame_id;
    std::uint32_t global_tokens, fovea_tokens, total_tokens, hidden_dim, layout, flags;
};
static_assert(sizeof(FrameView) == 64 && std::is_trivially_copyable_v<FrameView>);
static_assert(sizeof(VisualTokenPlan) == 48 && std::is_trivially_copyable_v<VisualTokenPlan>);
}
