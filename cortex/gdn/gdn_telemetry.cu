#include "cortex/gdn/gdn_telemetry.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <cuda_runtime.h>

namespace tp::cortex::gdn {
namespace {
constexpr unsigned threads = 256;
unsigned blocks_for(std::size_t count) {
    return static_cast<unsigned>(std::min<std::size_t>(512, 1 + (count - 1) / threads));
}

template<class T>
struct Reduction {
    T curr_sq{}, prev_sq{}, delta_sq{}, dot{};
    unsigned max_abs{};

    template<bool has_prev>
    __device__ void add(float curr, float prev) {
        const T c = curr;
        curr_sq += c * c;
        max_abs = max(max_abs, __float_as_uint(fabsf(curr)));
        if constexpr (has_prev) {
            const T p = prev, d = c - p;
            prev_sq += p * p;
            delta_sq += d * d;
            dot += c * p;
        }
    }

    template<bool has_prev>
    __device__ void reduce_warp() {
        for (int offset = 16; offset > 0; offset /= 2) {
            curr_sq += __shfl_down_sync(~0u, curr_sq, offset);
            max_abs = max(max_abs, __shfl_down_sync(~0u, max_abs, offset));
            if constexpr (has_prev) {
                prev_sq += __shfl_down_sync(~0u, prev_sq, offset);
                delta_sq += __shfl_down_sync(~0u, delta_sq, offset);
                dot += __shfl_down_sync(~0u, dot, offset);
            }
        }
    }
};

template<bool has_prev>
__global__ void reduce_state(const float* curr, const float* prev, std::size_t count,
    GdnTelemetryAccumulator* acc) {
    const auto start = blockIdx.x * blockDim.x + threadIdx.x;
    const auto stride = gridDim.x * blockDim.x;
    Reduction<float> local;
    bool needs_wide = false, has_tiny = false;
    for (std::size_t i = start; i < count; i += stride) {
        const float c = curr[i], p = has_prev ? prev[i] : 0.0f;
        local.add<has_prev>(c, p);
        needs_wide |= !isfinite(c);
        has_tiny |= c != 0.0f && fabsf(c) < 1e-15f;
        if constexpr (has_prev) {
            needs_wide |= !isfinite(p);
            has_tiny |= (p != 0.0f && fabsf(p) < 1e-15f) ||
                (c != p && fabsf(c - p) < 1e-15f);
        }
    }

    // FP32 partial sums are fast on client GPUs. Use FP64 for a block whose
    // input magnitudes could underflow products or overflow its partial sums.
    const bool extreme = needs_wide || has_tiny || !isfinite(local.curr_sq) || !isfinite(local.prev_sq) ||
        !isfinite(local.delta_sq) || !isfinite(local.dot) ||
        local.curr_sq > 1e36f || local.prev_sq > 1e36f || local.delta_sq > 1e36f;
    // The block-wide vote keeps both reduction paths converged.
    const bool use_double = __syncthreads_or(extreme);
    Reduction<double> sums;
    if (use_double) {
        for (std::size_t i = start; i < count; i += stride)
            sums.add<has_prev>(curr[i], has_prev ? prev[i] : 0.0f);
    } else {
        local.reduce_warp<has_prev>();
        sums = {local.curr_sq, local.prev_sq, local.delta_sq, local.dot, local.max_abs};
    }
    if (use_double) sums.reduce_warp<has_prev>();

    __shared__ double curr_warps[32], prev_warps[32], delta_warps[32], dot_warps[32];
    __shared__ unsigned max_warps[32];
    const auto warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        curr_warps[warp] = sums.curr_sq;
        max_warps[warp] = sums.max_abs;
        if constexpr (has_prev) {
            prev_warps[warp] = sums.prev_sq;
            delta_warps[warp] = sums.delta_sq;
            dot_warps[warp] = sums.dot;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    sums = {};
    if (lane < threads / 32) {
        sums.curr_sq = curr_warps[lane];
        sums.max_abs = max_warps[lane];
        if constexpr (has_prev) {
            sums.prev_sq = prev_warps[lane];
            sums.delta_sq = delta_warps[lane];
            sums.dot = dot_warps[lane];
        }
    }
    sums.reduce_warp<has_prev>();
    if (lane == 0) {
        atomicAdd(&acc->sum_curr_sq, sums.curr_sq);
        atomicMax(&acc->max_abs_bits, sums.max_abs);
        if constexpr (has_prev) {
            atomicAdd(&acc->sum_prev_sq, sums.prev_sq);
            atomicAdd(&acc->sum_delta_sq, sums.delta_sq);
            atomicAdd(&acc->dot_curr_prev, sums.dot);
        }
    }
}

__global__ void scale_state(float* state, std::size_t count, float rho, std::size_t prefix) {
    const auto start = blockIdx.x * blockDim.x + threadIdx.x;
    const auto stride = gridDim.x * blockDim.x;
    const auto vectors = (count - prefix) / 4;
    auto* aligned = reinterpret_cast<float4*>(state + prefix);
    for (std::size_t i = start; i < vectors; i += stride) {
        const auto v = aligned[i];
        aligned[i] = make_float4(v.x * rho, v.y * rho, v.z * rho, v.w * rho);
    }
    if (start < prefix) state[start] *= rho;
    const auto tail = prefix + vectors * 4 + start;
    if (tail < count) state[tail] *= rho;
}
}

host::Status compute_gdn_telemetry_async(const float* curr, const float* prev, std::size_t count,
    GdnTelemetryAccumulator* dev_acc, GdnTelemetryAccumulator* host_acc, cudaStream_t stream) {
    using host::Status;
    if ((count && !curr) || !dev_acc || !host_acc ||
        count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        return {host::StatusCode::kInvalidArgument, "invalid GDN telemetry buffers"};
    auto status = Status::cuda(cudaMemsetAsync(dev_acc, 0, sizeof(*dev_acc), stream), "clear GDN telemetry");
    if (!status) return status;
    if (count) {
        if (prev) reduce_state<true><<<blocks_for(count), threads, 0, stream>>>(curr, prev, count, dev_acc);
        else reduce_state<false><<<blocks_for(count), threads, 0, stream>>>(curr, nullptr, count, dev_acc);
        status = Status::cuda(cudaGetLastError(), "reduce GDN telemetry");
        if (!status) return status;
    }
    return Status::cuda(cudaMemcpyAsync(host_acc, dev_acc, sizeof(*dev_acc), cudaMemcpyDeviceToHost, stream),
        "read GDN telemetry");
}

GdnTelemetryMetrics finalize_gdn_telemetry(const GdnTelemetryAccumulator& acc, std::size_t count, bool has_prev) {
    GdnTelemetryMetrics out;
    if (!count) return out;
    out.state_l2 = std::sqrt(acc.sum_curr_sq);
    out.state_rms = out.state_l2 / std::sqrt(static_cast<double>(count));
    out.max_abs = std::bit_cast<float>(acc.max_abs_bits);
    if (has_prev) {
        const auto prev_l2 = std::sqrt(acc.sum_prev_sq);
        out.delta_l2 = std::sqrt(acc.sum_delta_sq);
        if (prev_l2 != 0.0) {
            out.rel_delta = out.delta_l2 / (prev_l2 + 1e-6);
            if (out.state_l2 != 0.0) out.cosine = acc.dot_curr_prev / (out.state_l2 * prev_l2 + 1e-6);
        }
    }
    return out;
}

host::Status scale_gdn_state_async(float* state, std::size_t count, float rho, cudaStream_t stream) {
    if (!std::isfinite(rho) || rho < 0.0f || rho > 1.0f)
        return {host::StatusCode::kInvalidArgument, "rho must be finite and in [0, 1]"};
    if ((count && !state) || count > std::numeric_limits<std::size_t>::max() / sizeof(float))
        return {host::StatusCode::kInvalidArgument, "invalid GDN state buffer"};
    if (!count) return {};
    if (rho == 0.0f)
        return host::Status::cuda(cudaMemsetAsync(state, 0, count * sizeof(float), stream), "zero GDN state");
    const auto misalignment = reinterpret_cast<std::uintptr_t>(state) % alignof(float4);
    const auto prefix = std::min(count, (alignof(float4) - misalignment) % alignof(float4) / sizeof(float));
    scale_state<<<blocks_for(1 + count / 4), threads, 0, stream>>>(state, count, rho, prefix);
    return host::Status::cuda(cudaGetLastError(), "scale GDN state");
}
}
