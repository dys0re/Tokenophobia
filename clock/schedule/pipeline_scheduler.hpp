#pragma once
#include "core/host/handles.hpp"
#include <cstdint>
#include <vector>

namespace tp::clock {
// Host-thread confined. Submit each slot's stages in order, and enqueue its
// reuse wait before recording its next FrameReady. Different slots may overlap.
class PipelineScheduler {
public:
    PipelineScheduler() = default;
    ~PipelineScheduler();
    PipelineScheduler(const PipelineScheduler&) = delete;
    PipelineScheduler& operator=(const PipelineScheduler&) = delete;
    tp::host::Status initialize(std::size_t ring_depth = 4);
    cudaStream_t ingress_stream() const { return ingress_.get(); }
    cudaStream_t compute_stream() const { return compute_.get(); }
    cudaStream_t egress_stream() const { return egress_.get(); }
    cudaEvent_t frame_ready_event(std::size_t slot = 0) const;
    cudaEvent_t committed_event(std::size_t slot = 0) const;
    cudaEvent_t egress_done_event(std::size_t slot = 0) const;
    tp::host::Status record_frame_ready(std::size_t slot = 0);
    tp::host::Status wait_frame_ready_on_compute(std::size_t slot = 0);
    tp::host::Status record_committed(std::size_t slot = 0);
    tp::host::Status wait_committed_on_egress(std::size_t slot = 0);
    tp::host::Status record_egress_done(std::size_t slot = 0);
    tp::host::Status wait_egress_done_on_ingress(std::size_t slot = 0);
    tp::host::Status synchronize_egress(std::size_t slot = 0);
    tp::host::Status synchronize_all();
    std::size_t ring_depth() const { return slots_.size(); }
    // Returns 0 before initialization; operations still reject that state.
    std::size_t slot_for_frame(std::uint64_t id) const { return slots_.empty() ? 0 : id % slots_.size(); }
private:
    enum class Stage { Fresh, Ready, ComputeWait, Committed, EgressWait, Done, ReuseWait };
    struct Slot {
        tp::host::CudaEvent ready, committed, done;
        Stage stage = Stage::Fresh;
        bool done_recorded = false;
    };
    tp::host::Status validate(std::size_t slot) const;
    tp::host::Status advance(std::size_t slot, Stage expected, Stage next,
                              cudaStream_t stream, cudaEvent_t event, bool record);
    tp::host::CudaStream ingress_, compute_, egress_;
    std::vector<Slot> slots_;
};
} // namespace tp::clock
