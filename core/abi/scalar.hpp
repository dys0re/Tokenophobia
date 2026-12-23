#pragma once
#include <cstdint>
#include <type_traits>
#include <limits>

namespace tp::abi {
using DeviceAddr = std::uint64_t;
using ByteOffset = std::uint64_t;
using TokenId = std::uint32_t;
using NodeId = std::uint32_t;
using Epoch = std::uint64_t;
inline constexpr NodeId kRootNode = 0xFFFFFFFFu;
inline constexpr TokenId kInvalidToken = 0xFFFFFFFFu;
enum class DType : std::uint16_t { BF16, FP16, FP32, FP8_E4M3, NVFP4, I32, U8 };
enum class ScaleConvention : std::uint32_t { Multiply, Divide };
// Returns zero for invalid alignment or overflow (zero itself aligns to zero).
constexpr std::uint64_t align_up_u64(std::uint64_t value, std::uint64_t alignment = 256) {
    if (!alignment || (alignment & (alignment - 1)) ||
        value > std::numeric_limits<std::uint64_t>::max() - (alignment - 1)) return 0;
    return (value + alignment - 1) & ~(alignment - 1);
}
struct SpecialTokenIds {
    TokenId im_start = 248045, im_end = 248046;
    TokenId vision_start = 248053, vision_end = 248054, vision_pad = 248055, image_pad = 248056;
    TokenId action_start = 248077, action_end = 248078, action_sep = 248079;
    TokenId thought_start = 248080, thought_end = 248081;
};
static_assert(sizeof(SpecialTokenIds) == 44 && std::is_trivially_copyable_v<SpecialTokenIds>);
}
