#pragma once
#include "core/abi/frame.hpp"
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
namespace tp::retina {
struct VitGrid {
    std::uint32_t width = 0, height = 0, grid_h = 0, grid_w = 0;
    std::uint32_t merged_tokens = 0, num_patches = 0;
    [[nodiscard]] std::size_t elements() const { return std::size_t(num_patches) * 1536; }
};
// Qwen smart_resize: factor 32, ties-to-even rounding, pixel area [65536,16777216].
tp::host::Status compute_vit_grid(std::uint32_t width, std::uint32_t height, VitGrid& grid);
struct CursorOverlay {
    const unsigned char* rgba = nullptr; // Caller-owned device RGBA8888, straight alpha.
    std::size_t pitch = 0;
    int x = 0, y = 0, width = 0, height = 0, hotspot_x = 0, hotspot_y = 0;
};
enum class ResizeMode : std::uint8_t { BicubicQ15 = 0, Bilinear = 1 };
struct PreprocessInput {
    const unsigned char* pixels = nullptr; // Device buffer, never the SHM host pointer.
    std::uint32_t width = 0, height = 0;
    std::size_t pitch = 0;
    tp::abi::FrameFormat format = tp::abi::FrameFormat::BGRX8888;
    CursorOverlay cursor {};
    ResizeMode resize_mode = ResizeMode::BicubicQ15;
};
// Cursor origin is (x-hotspot_x,y-hotspot_y) in source pixels. Composite before
// resizing and round the composite to uint8 for the Q15 path.
// BicubicQ15 handles 1280x720 -> 1280x704; other geometries use bilinear.
// Normalization is (v/255-.5)/.5.
// Output: merge-block-major patches, then [C,T,Py,Px], with duplicated T=0,1.
// No allocations. Capacity is in elements; grid is validated against smart_resize.
tp::host::Status preprocess_fp32(const PreprocessInput&, const VitGrid&, float* output,
                                 std::size_t capacity, cudaStream_t stream);
tp::host::Status preprocess_bf16(const PreprocessInput&, const VitGrid&, __nv_bfloat16* output,
                                 std::size_t capacity, cudaStream_t stream);
}
