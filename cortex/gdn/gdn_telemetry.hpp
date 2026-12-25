#pragma once

#include "core/host/status.hpp"
#include <cstddef>
#include <cstdint>

namespace tp::cortex::gdn {
struct GdnTelemetryMetrics {
    double state_l2 = 0.0;
    double state_rms = 0.0;
    double delta_l2 = 0.0;
    double rel_delta = 0.0;
    double cosine = 0.0;
    double max_abs = 0.0;
};

struct alignas(64) GdnTelemetryAccumulator {
    double sum_curr_sq, sum_prev_sq, sum_delta_sq, dot_curr_prev;
    std::uint32_t max_abs_bits;
};
static_assert(sizeof(GdnTelemetryAccumulator) == 64);

// Both scratch buffers must remain live until stream completion. The host
// buffer must be pinned. A null previous state requests current statistics only.
host::Status compute_gdn_telemetry_async(const float* curr_state, const float* prev_state,
    std::size_t num_floats, GdnTelemetryAccumulator* dev_acc,
    GdnTelemetryAccumulator* host_pinned_acc, cudaStream_t stream);
GdnTelemetryMetrics finalize_gdn_telemetry(const GdnTelemetryAccumulator& acc,
    std::size_t num_floats, bool has_prev);
host::Status scale_gdn_state_async(float* state, std::size_t num_floats, float rho, cudaStream_t stream);
}
