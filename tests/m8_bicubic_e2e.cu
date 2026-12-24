#include "retina/preprocess/frame_preprocess.hpp"

#ifdef TP_PREPROCESS_AUDIT
#include "tests/m1_test_utils.hpp"
#endif
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using tp::abi::FrameFormat;
using namespace tp::retina;

constexpr int kWidth = 1280;
constexpr int kSourceHeight = 720;
constexpr int kOutputHeight = 704;
constexpr std::size_t kTightPitch = kWidth * 4;
constexpr std::size_t kPaddedPitch = kTightPitch + 256;
constexpr std::size_t kElements = 5'406'720;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
void check(cudaError_t error) { require(error == cudaSuccess, cudaGetErrorString(error)); }
void check(const tp::host::Status& status) {
    if (!status) throw std::runtime_error(status.message());
}

template<class T> struct Device {
    T* ptr = nullptr;
    explicit Device(std::size_t count) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};
struct Stream {
    cudaStream_t value {};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Event {
    cudaEvent_t value {};
    Event() { check(cudaEventCreate(&value)); }
    ~Event() { cudaEventDestroy(value); }
};

struct Fixture {
    Stream stream;
    VitGrid grid;
    Device<unsigned char> raw {kPaddedPitch * kSourceHeight};
    Device<float> fp32 {kElements};
    Device<__nv_bfloat16> bf16 {kElements};

    Fixture() {
        check(compute_vit_grid(kWidth, kSourceHeight, grid));
        require(grid.width == kWidth && grid.height == kOutputHeight &&
                grid.elements() == kElements, "unexpected desktop grid");
    }

    PreprocessInput upload(const std::vector<unsigned char>& src, std::size_t pitch,
                           FrameFormat format) {
        require(src.size() == pitch * kSourceHeight && pitch <= kPaddedPitch,
                "invalid test frame size");
        check(cudaMemcpyAsync(raw.ptr, src.data(), src.size(), cudaMemcpyHostToDevice, stream.value));
        return {raw.ptr, kWidth, kSourceHeight, pitch, format, {}};
    }

    std::vector<std::uint16_t> read_bf16(const PreprocessInput& in) {
        std::vector<std::uint16_t> actual(kElements);
        check(preprocess_bf16(in, grid, bf16.ptr, grid.elements(), stream.value));
        check(cudaMemcpyAsync(actual.data(), bf16.ptr, actual.size() * sizeof(actual[0]),
                              cudaMemcpyDeviceToHost, stream.value));
        check(cudaStreamSynchronize(stream.value));
        return actual;
    }

    std::vector<float> read_fp32(const PreprocessInput& in) {
        std::vector<float> actual(kElements);
        check(preprocess_fp32(in, grid, fp32.ptr, grid.elements(), stream.value));
        check(cudaMemcpyAsync(actual.data(), fp32.ptr, actual.size() * sizeof(actual[0]),
                              cudaMemcpyDeviceToHost, stream.value));
        check(cudaStreamSynchronize(stream.value));
        return actual;
    }
};

unsigned channel_index(FrameFormat format, int c) {
    return format == FrameFormat::BGRX8888 ? 2 - c : c;
}

std::size_t patch_offset(int x, int y, int c) {
    const auto merge_block = (y / 32) * (kWidth / 32) + x / 32;
    const auto patch = merge_block * 4 + ((y / 16) % 2) * 2 + (x / 16) % 2;
    return std::size_t(patch) * 1536 + (c * 2 * 16 + y % 16) * 16 + x % 16;
}

std::vector<float> cpu_q15(const std::vector<unsigned char>& src, std::size_t pitch,
                           FrameFormat format) {
    std::vector<float> expected(kElements);
    for (int y = 0; y < kOutputHeight; ++y) {
        const double center = (y + .5) * (45.0 / 44.0) - .5;
        const int base = static_cast<int>(std::floor(center)) - 2;
        std::array<double, 6> weights {};
        double sum = 0.;
        for (int k = 0; k < 6; ++k) {
            if (base + k < 0 || base + k >= kSourceHeight) continue;
            const double t = std::abs(center - (base + k)) * (44.0 / 45.0);
            if (t < 1.) weights[k] = 1. + t * t * (1.5 * t - 2.5);
            else if (t < 2.) weights[k] = 2. + t * (-4. + t * (2.5 - .5 * t));
            sum += weights[k];
        }
        std::array<int, 6> coeff {};
        for (int k = 0; k < 6; ++k) coeff[k] = std::llrint(weights[k] / sum * 32768.);

        for (int x = 0; x < kWidth; ++x) {
            for (int c = 0; c < 3; ++c) {
                std::int32_t acc = 16384;
                for (int k = 0; k < 6; ++k) {
                    if (!coeff[k]) continue;
                    const auto row = std::clamp(base + k, 0, kSourceHeight - 1);
                    acc += coeff[k] * src[row * pitch + x * 4 + channel_index(format, c)];
                }
                const auto u8 = std::clamp(acc >> 15, 0, 255);
                const float normalized = (float(u8) / 255.f - .5f) / .5f;
                const auto offset = patch_offset(x, y, c);
                expected[offset] = expected[offset + 256] = normalized;
            }
        }
    }
    return expected;
}

std::uint16_t bf16_bits(float value) {
    return std::bit_cast<std::uint16_t>(__float2bfloat16_rn(value));
}

void verify_q15(Fixture& fixture, const PreprocessInput& in, const std::vector<float>& expected,
                const char* label, bool check_fp32, bool check_edges = false) {
    auto bf16 = fixture.read_bf16(in);
    std::size_t diffs = 0;
    for (std::size_t i = 0; i < bf16.size(); ++i) diffs += bf16[i] != bf16_bits(expected[i]);
    std::cout << label << " BF16 bit diffs = " << diffs << " / " << bf16.size() << '\n';
    if (check_fp32) {
        const auto fp32 = fixture.read_fp32(in);
        const auto fp_diffs = std::inner_product(
            fp32.begin(), fp32.end(), expected.begin(), std::size_t{0}, std::plus<>(),
            [](float a, float b) { return std::bit_cast<std::uint32_t>(a) != std::bit_cast<std::uint32_t>(b); });
        std::cout << label << " FP32 bit diffs = " << fp_diffs << " / " << fp32.size() << '\n';
        if (check_edges) {
            for (int y : {0, 1, 702, 703}) {
                for (int x = 0; x < kWidth; ++x) for (int c = 0; c < 3; ++c) {
                    const auto i = patch_offset(x, y, c);
                    for (auto offset : {i, i + 256}) {
                        require(fp32[offset] == expected[offset] &&
                                bf16[offset] == bf16_bits(expected[offset]), "edge row mismatch");
                    }
                }
            }
        }
        require(fp_diffs == 0, "FP32 Q15 reference mismatch");
    }
    require(diffs == 0, "BF16 Q15 reference mismatch");
}

template<class T> void read_fixture(const char* path, std::vector<T>& data) {
    std::ifstream file(path, std::ios::binary);
    require(bool(file.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(T))) &&
            file.peek() == std::ifstream::traits_type::eof(), "invalid frozen fixture size");
}

void test_frozen(Fixture& fixture) {
    constexpr auto frame_path = "/tmp/frozen_frame_q78.bgrx";
    constexpr auto reference_path = "/tmp/frozen_patches_bicubic_bf16.bin";
    if (!std::filesystem::exists(frame_path)) {
        std::cout << "Frozen desktop frame absent; deterministic CPU parity runs below\n";
        return;
    }
    std::vector<unsigned char> frame(kTightPitch * kSourceHeight);
    read_fixture(frame_path, frame);
    const auto in = fixture.upload(frame, kTightPitch, FrameFormat::BGRX8888);
    if (!std::filesystem::exists(reference_path)) {
        verify_q15(fixture, in, cpu_q15(frame, kTightPitch, in.format), "Frozen desktop (CPU Q15)", false);
        return;
    }
    std::vector<std::uint16_t> expected(kElements);
    read_fixture(reference_path, expected);
    const auto actual = fixture.read_bf16(in);
    const auto diffs = std::inner_product(actual.begin(), actual.end(), expected.begin(),
                                         std::size_t{0}, std::plus<>(), std::not_equal_to<>());
    std::cout << "Frozen desktop (PyTorch) BF16 bit diffs = " << diffs << " / " << actual.size() << '\n';
    require(diffs == 0, "frozen desktop PyTorch reference mismatch");
}

void test_impulses(Fixture& fixture) {
    for (const auto format : {FrameFormat::BGRX8888, FrameFormat::RGBX8888}) {
        const auto pitch = format == FrameFormat::BGRX8888 ? kPaddedPitch : kPaddedPitch - 1;
        std::vector<unsigned char> frame(pitch * kSourceHeight, 0xd7);
        constexpr int impulse_rows[] = {0, 1, 2, 3, 350, 351, 352, 716, 717, 718, 719};
        for (int y = 0; y < kSourceHeight; ++y) for (int x = 0; x < kWidth; ++x) {
            auto* pixel = frame.data() + y * pitch + x * 4;
            for (int c = 0; c < 3; ++c) {
                // Vary the impulse row by column and channel to exercise each tap.
                const int row = impulse_rows[(x + c * 3) % std::size(impulse_rows)];
                pixel[channel_index(format, c)] = y == row ? 255 - 17 * c : 0;
            }
        }
        auto in = fixture.upload(frame, pitch, format);
        verify_q15(fixture, in, cpu_q15(frame, pitch, format),
                   format == FrameFormat::BGRX8888 ? "BGRX impulses" : "RGBX impulses", true, true);

        constexpr int cursor_width = 37, cursor_height = 8, cursor_pitch = cursor_width * 4 + 5;
        constexpr int origin_x = -7, origin_y = 714;
        std::vector<unsigned char> cursor(cursor_pitch * cursor_height, 0xb9);
        for (int cy = 0; cy < cursor_height; ++cy) for (int cx = 0; cx < cursor_width; ++cx) {
            auto* rgba = cursor.data() + cy * cursor_pitch + cx * 4;
            rgba[0] = 249;
            rgba[1] = 19 * cy;
            rgba[2] = 7 * cx;
            rgba[3] = cx % 3 == 0 ? 0 : (cx % 3 == 1 ? 255 : 13 * cy + 78);
            const int x = origin_x + cx, y = origin_y + cy;
            if (x < 0 || y >= kSourceHeight) continue;
            auto* pixel = frame.data() + y * pitch + x * 4;
            for (int c = 0; c < 3; ++c) {
                auto& bg = pixel[channel_index(format, c)];
                bg = static_cast<unsigned char>(std::lround(
                    (rgba[c] * rgba[3] + bg * (255 - rgba[3])) / 255.0));
            }
        }
        Device<unsigned char> cursor_device(cursor.size());
        check(cudaMemcpyAsync(cursor_device.ptr, cursor.data(), cursor.size(),
                              cudaMemcpyHostToDevice, fixture.stream.value));
        in.cursor = {cursor_device.ptr, cursor_pitch, origin_x + 11, origin_y + 3,
                     cursor_width, cursor_height, 11, 3};
        verify_q15(fixture, in, cpu_q15(frame, pitch, format),
                   format == FrameFormat::BGRX8888 ? "BGRX cursor" : "RGBX cursor", true, true);
    }
}

void test_bilinear(Fixture& fixture, PreprocessInput in, const std::vector<unsigned char>& src) {
    in.resize_mode = ResizeMode::Bilinear;
    const auto fp32 = fixture.read_fp32(in);
    const auto bf16 = fixture.read_bf16(in);
    double max_error = 0.;
    for (int y = 0; y < kOutputHeight; ++y) {
        const float sy = std::clamp((float(y) + .5f) * (float(kSourceHeight) / kOutputHeight) - .5f,
                                    0.f, float(kSourceHeight - 1));
        const int y0 = static_cast<int>(sy), y1 = std::min(y0 + 1, kSourceHeight - 1);
        const float t = sy - y0;
        for (int x = 0; x < kWidth; ++x) for (int c = 0; c < 3; ++c) {
            const auto column = x * 4 + channel_index(in.format, c);
            const float value = src[y0 * in.pitch + column] * (1.f - t) + src[y1 * in.pitch + column] * t;
            const float expected = (value / 255.f - .5f) / .5f;
            const auto i = patch_offset(x, y, c);
            max_error = std::max(max_error, std::abs(double(fp32[i]) - expected));
            require(fp32[i] == fp32[i + 256] && bf16[i] == bf16[i + 256] &&
                    bf16[i] == bf16_bits(fp32[i]), "bilinear temporal or BF16 mismatch");
        }
    }
    std::cout << "Explicit bilinear FP32 max absolute error = " << max_error << '\n';
    require(max_error <= 2e-7, "explicit bilinear CPU reference mismatch");

    // A width of 1279 still produces the same grid but requires horizontal resizing.
    --in.width;
    const auto explicit_bilinear = fixture.read_bf16(in);
    in.resize_mode = ResizeMode::BicubicQ15;
    require(fixture.read_bf16(in) == explicit_bilinear, "default mode generic fallback mismatch");
}

void benchmark(Fixture& fixture, PreprocessInput in, ResizeMode mode, const char* label) {
    constexpr int warmup = 20, iterations = 500;
    in.resize_mode = mode;
    auto stream = fixture.stream.value;
    std::array<Event, iterations + 1> markers;
    for (int i = 0; i < warmup; ++i)
        check(preprocess_bf16(in, fixture.grid, fixture.bf16.ptr, kElements, stream));
#ifdef TP_PREPROCESS_AUDIT
    m1::audit_self_test();
    m1::AllocationGuard guard;
#endif
    check(cudaEventRecord(markers.front().value, stream));
    for (int i = 0; i < iterations; ++i) {
        check(preprocess_bf16(in, fixture.grid, fixture.bf16.ptr, kElements, stream));
        check(cudaEventRecord(markers[i + 1].value, stream));
    }
    check(cudaEventSynchronize(markers.back().value));
#ifdef TP_PREPROCESS_AUDIT
    guard.finish();
    std::cout << "Post-warmup GPU allocations=0 VRAM delta bytes=0\n";
#endif
    std::array<float, iterations> times;
    for (int i = 0; i < iterations; ++i)
        check(cudaEventElapsedTime(&times[i], markers[i].value, markers[i + 1].value));
    std::sort(times.begin(), times.end());
    const float p50 = times[iterations * 50 / 100 - 1], p95 = times[iterations * 95 / 100 - 1];
    std::cout << label << " BF16 (" << warmup << " warmup, " << iterations << " timed)"
              << " P50 = " << p50 << " ms, P95 = " << p95 << " ms\n";
    require(p95 < 1.f, "preprocess BF16 P95 latency exceeded 1 ms");
}
}

int main() {
    try {
        std::cout << std::fixed << std::setprecision(6);
        Fixture fixture;
        test_frozen(fixture);
        test_impulses(fixture);
        std::vector<unsigned char> frame(kPaddedPitch * kSourceHeight, 0xd7);
        std::mt19937 random(0x716704u);
        for (int y = 0; y < kSourceHeight; ++y) for (int x = 0; x < kWidth; ++x) {
            auto* pixel = frame.data() + y * kPaddedPitch + x * 4;
            for (int c = 0; c < 3; ++c) pixel[c] = static_cast<unsigned char>(random() >> 24);
        }
        const auto in = fixture.upload(frame, kPaddedPitch, FrameFormat::BGRX8888);
        verify_q15(fixture, in, cpu_q15(frame, kPaddedPitch, in.format), "Deterministic random", true);
        test_bilinear(fixture, in, frame);
        benchmark(fixture, in, ResizeMode::BicubicQ15, "BicubicQ15");
        benchmark(fixture, in, ResizeMode::Bilinear, "Bilinear");
        std::cout << "M8 bicubic PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
