#pragma once
#include "core/abi/frame.hpp"
#include "core/host/status.hpp"
#include <cuda_bf16.h>
#include <memory>
#include <string>

namespace tp::retina {
// Fixed 22x40 merged grid. Cursor coordinates are continuous grid coordinates;
// floor then clamp to [0,38]x[0,20], append TL/TR/BL/BR inclusively (duplicates
// with global selection intentionally retained). Positions use original indices.
// Implements the explicit state-only M5 grid-selection reference in
// tests/prepare_m5_ext.py. Original v62 module equivalence is NOT certified;
// its temporal-surprise forward is not supplied by the checkpoint.
// Single stream owner, initialize before capture; returned workspace views remain
// valid until the next route. Persistent state belongs exclusively to Frontier.
class HybridRetinaVisualRouter {
public:
    HybridRetinaVisualRouter();
    ~HybridRetinaVisualRouter();
    HybridRetinaVisualRouter(const HybridRetinaVisualRouter&) = delete;
    HybridRetinaVisualRouter& operator=(const HybridRetinaVisualRouter&) = delete;
    host::Status initialize(const std::string& binary_weights);
    host::Status route(const __nv_bfloat16* visual, const __nv_bfloat16* goal,
        const __nv_bfloat16* action, abi::FrontierView&, int global_k,
        float cursor_x, float cursor_y, std::uint64_t frame_id,
        int temporal_position, abi::VisualTokenPlan&, cudaStream_t);
    const float* salience_scores() const;
    const int* selected_indices() const;
    abi::PositionPlan positions() const;
    std::size_t tensor_count() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
