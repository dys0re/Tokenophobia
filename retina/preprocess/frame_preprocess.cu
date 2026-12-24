#include "retina/preprocess/frame_preprocess.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
namespace tp::retina {
using tp::host::Status;
using tp::host::StatusCode;
namespace {
double round_even(double x) {
    double lo = std::floor(x), fraction = x - lo;
    return fraction < .5 || (fraction == .5 && std::fmod(lo, 2.) == 0.) ? lo : lo + 1.;
}
}
Status compute_vit_grid(std::uint32_t w, std::uint32_t h, VitGrid& g) {
    g = {};
    if (!w || !h || double(std::max(w, h)) / std::min(w, h) > 200.)
        return {StatusCode::kInvalidArgument, "invalid image dimensions/aspect ratio"};
    double rw = std::max(32., round_even(double(w) / 32.) * 32.);
    double rh = std::max(32., round_even(double(h) / 32.) * 32.);
    if (rw * rh > 16777216.) {
        double beta = std::sqrt(double(w) * h / 16777216.);
        rw = std::floor(w / beta / 32.) * 32.; rh = std::floor(h / beta / 32.) * 32.;
    } else if (rw * rh < 65536.) {
        double beta = std::sqrt(65536. / (double(w) * h));
        rw = std::ceil(w * beta / 32.) * 32.; rh = std::ceil(h * beta / 32.) * 32.;
    }
    g.width = static_cast<std::uint32_t>(rw); g.height = static_cast<std::uint32_t>(rh);
    g.grid_w = g.width / 16; g.grid_h = g.height / 16;
    g.num_patches = g.grid_w * g.grid_h; g.merged_tokens = g.num_patches / 4;
    return {};
}
namespace {
constexpr int kDesktopWidth = 1280;
constexpr int kSourceHeight = 720;
constexpr int kOutputHeight = 704;
constexpr int kTaps = 6;
constexpr int kQ15 = 1 << 15;

struct alignas(16) VerticalFilter {
    std::int16_t first_row;
    std::int16_t pad;
    std::int16_t coeff[kTaps];
};
struct VerticalFilters {
    VerticalFilter rows[kOutputHeight];
};
static_assert(sizeof(VerticalFilters) == 11264);

constexpr std::int16_t quantize_q15(double weight) {
    // Round each signed coefficient independently, with ties to even.
    const double scaled = weight * kQ15;
    const int truncated = static_cast<int>(scaled);
    const double fraction = scaled - truncated;
    if (fraction > .5 || (fraction == .5 && truncated % 2 != 0)) return truncated + 1;
    if (fraction < -.5 || (fraction == -.5 && truncated % 2 != 0)) return truncated - 1;
    return truncated;
}

constexpr VerticalFilters make_vertical_filters() {
    VerticalFilters filters {};
    for (int y = 0; y < kOutputHeight; ++y) {
        const double center = (90 * y + 1) / 88.0;
        const int first_row = static_cast<int>(center) - 2;
        auto& filter = filters.rows[y];
        filter.first_row = first_row;
        double weights[kTaps] {};
        double sum = 0.;
        for (int k = 0; k < kTaps; ++k) {
            const int row = first_row + k;
            if (row < 0 || row >= kSourceHeight) continue;
            const double delta = center - row;
            const double t = (delta < 0. ? -delta : delta) * (44.0 / 45.0);
            if (t < 1.) weights[k] = 1. + t * t * (1.5 * t - 2.5);
            else if (t < 2.) weights[k] = 2. + t * (-4. + t * (2.5 - .5 * t));
            sum += weights[k];
        }
        for (int k = 0; k < kTaps; ++k) filter.coeff[k] = quantize_q15(weights[k] / sum);
    }
    return filters;
}

// Statically initialized in each CUDA module/context. Launches need no table upload.
__constant__ const VerticalFilters vertical_filters = make_vertical_filters();

template<class T> __device__ T normalize_q15(int acc) {
    const float value = float(min(max(acc >> 15, 0), 255));
    const float normalized = (__fdiv_rn(value, 255.f) - .5f) / .5f;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) return __float2bfloat16_rn(normalized);
    else return normalized;
}

template<class T, bool OverlayCursor>
__global__ void vertical_bicubic_q15(PreprocessInput in, T* out) {
    // Each block writes one patch; each thread owns a pixel and both temporal copies.
    const int patch = blockIdx.x;
    const int pixel = threadIdx.x;
    constexpr int blocks_per_row = kDesktopWidth / 32;
    const int y = (patch / 4 / blocks_per_row) * 32 + (patch % 4 / 2) * 16 + pixel / 16;
    const int x = (patch / 4 % blocks_per_row) * 32 + (patch % 2) * 16 + pixel % 16;
    const auto& filter = vertical_filters.rows[y];
    const bool bgr = in.format == tp::abi::FrameFormat::BGRX8888;
    const auto* column = in.pixels + x * 4;
    int acc_r = kQ15 / 2, acc_g = kQ15 / 2, acc_b = kQ15 / 2;
    #pragma unroll
    for (int k = 0; k < kTaps; ++k) {
        const int q = filter.coeff[k];
        if (q == 0) continue;
        const int row = min(max(filter.first_row + k, 0), kSourceHeight - 1);
        const auto* p = column + row * in.pitch;
        int r = p[bgr ? 2 : 0], g = p[1], b = p[bgr ? 0 : 2];
        if constexpr (OverlayCursor) {
            const auto cur = in.cursor;
            const auto cx = static_cast<long long>(x) - cur.x + cur.hotspot_x;
            const auto cy = static_cast<long long>(row) - cur.y + cur.hotspot_y;
            if (cx >= 0 && cx < cur.width && cy >= 0 && cy < cur.height) {
                const auto* rgba = cur.rgba + std::size_t(cy) * cur.pitch + std::size_t(cx) * 4;
                const int alpha = rgba[3], background = 255 - alpha;
                r = (rgba[0] * alpha + r * background + 127) / 255;
                g = (rgba[1] * alpha + g * background + 127) / 255;
                b = (rgba[2] * alpha + b * background + 127) / 255;
            }
        }
        acc_r += q * r;
        acc_g += q * g;
        acc_b += q * b;
    }
    const T r = normalize_q15<T>(acc_r), g = normalize_q15<T>(acc_g), b = normalize_q15<T>(acc_b);
    auto* dst = out + patch * 1536 + pixel;
    dst[0] = r;    dst[256] = r;
    dst[512] = g;  dst[768] = g;
    dst[1024] = b; dst[1280] = b;
}

__device__ float sample(PreprocessInput in, int x, int y, int c) {
    int channel = in.format == tp::abi::FrameFormat::BGRX8888 ? 2 - c : c;
    float v = in.pixels[std::size_t(y) * in.pitch + std::size_t(x) * 4 + channel];
    const auto cur = in.cursor;
    long long cx = static_cast<long long>(x) - (static_cast<long long>(cur.x) - cur.hotspot_x);
    long long cy = static_cast<long long>(y) - (static_cast<long long>(cur.y) - cur.hotspot_y);
    if (cur.rgba && cx >= 0 && cy >= 0 && cx < cur.width && cy < cur.height) {
        const auto* p = cur.rgba + std::size_t(cy) * cur.pitch + std::size_t(cx) * 4;
        v = __fadd_rn(__fmul_rn(float(p[c]), float(p[3])), __fmul_rn(v, float(255 - p[3]))) / 255.f;
    }
    return v;
}
__device__ float lerp(float a, float b, float t) {
    return __fadd_rn(__fmul_rn(a, 1.f - t), __fmul_rn(b, t));
}
template<class T> __global__ void fused(PreprocessInput in, VitGrid g, T* out) {
    const std::size_t n = std::size_t(g.width) * g.height * 3;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += std::size_t(blockDim.x) * gridDim.x) {
        // One thread per channel/pixel, writing both temporal copies.
        std::size_t patch = i / 768, rem = i % 768;
        int c = rem / 256, py = (rem % 256) / 16, px = rem % 16;
        std::size_t block = patch / 4;
        int y = int(block / (g.grid_w / 2)) * 32 + int((patch % 4) / 2) * 16 + py;
        int x = int(block % (g.grid_w / 2)) * 32 + int(patch % 2) * 16 + px;
        float sy = fminf(float(in.height - 1), fmaxf(0.f,
            __fmul_rn(float(y) + .5f, float(in.height) / g.height) - .5f));
        float sx = fminf(float(in.width - 1), fmaxf(0.f,
            __fmul_rn(float(x) + .5f, float(in.width) / g.width) - .5f));
        int x0 = int(sx), y0 = int(sy);
        int x1 = min(x0 + 1, int(in.width - 1)), y1 = min(y0 + 1, int(in.height - 1));
        float v = lerp(lerp(sample(in, x0, y0, c), sample(in, x1, y0, c), sx - x0),
                       lerp(sample(in, x0, y1, c), sample(in, x1, y1, c), sx - x0), sy - y0);
        float normalized = (v / 255.f - .5f) / .5f;
        std::size_t offset = patch * 1536 + c * 512 + py * 16 + px;
        out[offset] = T(normalized); out[offset + 256] = T(normalized);
    }
}
template<class T> Status launch(const PreprocessInput& in, const VitGrid& g, T* out,
                                std::size_t capacity, cudaStream_t stream) {
    VitGrid expected;
    auto status = compute_vit_grid(in.width, in.height, expected);
    if (!status) return status;
    if (!in.pixels || !out || in.width > std::uint32_t(std::numeric_limits<int>::max()) ||
        in.height > std::uint32_t(std::numeric_limits<int>::max()) ||
        in.pitch < std::size_t(in.width) * 4 || in.pitch > std::numeric_limits<std::size_t>::max() / in.height ||
        (in.format != tp::abi::FrameFormat::BGRX8888 && in.format != tp::abi::FrameFormat::RGBX8888) ||
        g.width != expected.width || g.height != expected.height || g.grid_w != expected.grid_w ||
        g.grid_h != expected.grid_h || g.num_patches != expected.num_patches ||
        g.merged_tokens != expected.merged_tokens || capacity < expected.elements())
        return {StatusCode::kInvalidArgument, "invalid preprocess buffers/grid/format"};
    if (in.cursor.rgba && (in.cursor.width <= 0 || in.cursor.height <= 0 ||
        in.cursor.pitch < std::size_t(in.cursor.width) * 4 ||
        in.cursor.pitch > std::numeric_limits<std::size_t>::max() / std::size_t(in.cursor.height)))
        return {StatusCode::kInvalidArgument, "invalid cursor geometry"};
    if (in.resize_mode == ResizeMode::BicubicQ15 && in.width == kDesktopWidth && in.width == g.width &&
        in.height == kSourceHeight && g.height == kOutputHeight) {
        if (in.cursor.rgba)
            vertical_bicubic_q15<T, true><<<g.num_patches, 256, 0, stream>>>(in, out);
        else
            vertical_bicubic_q15<T, false><<<g.num_patches, 256, 0, stream>>>(in, out);
    } else {
        unsigned blocks = static_cast<unsigned>((std::size_t(g.width) * g.height * 3 + 255) / 256);
        fused<<<blocks, 256, 0, stream>>>(in, g, out);
    }
    return Status::cuda(cudaGetLastError(), "fused frame preprocess");
}
}
Status preprocess_fp32(const PreprocessInput& in, const VitGrid& g, float* out,
                       std::size_t capacity, cudaStream_t stream) { return launch(in, g, out, capacity, stream); }
Status preprocess_bf16(const PreprocessInput& in, const VitGrid& g, __nv_bfloat16* out,
                       std::size_t capacity, cudaStream_t stream) { return launch(in, g, out, capacity, stream); }
}
