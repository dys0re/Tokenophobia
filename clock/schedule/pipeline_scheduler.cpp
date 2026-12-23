#include "clock/schedule/pipeline_scheduler.hpp"
#include <new>

namespace tp::clock {
using tp::host::Status;
using tp::host::StatusCode;
PipelineScheduler::~PipelineScheduler() { if (!slots_.empty()) synchronize_all(); }
Status PipelineScheduler::initialize(std::size_t depth) {
    if (!slots_.empty()) return {StatusCode::kInvalidState, "already initialized"};
    if (!depth) return {StatusCode::kInvalidArgument, "zero ring depth"};
    tp::host::CudaStream ingress, compute, egress;
    Status status;
    if (!(status = ingress.create()).ok()) return status;
    if (!(status = compute.create()).ok()) return status;
    if (!(status = egress.create()).ok()) return status;
    std::vector<Slot> slots;
    if (depth > slots.max_size()) return {StatusCode::kInvalidArgument, "ring too large"};
    try { slots.resize(depth); }
    catch (const std::bad_alloc&) { return {StatusCode::kInsufficientMemory, "event ring"}; }
    for (auto& slot : slots) {
        if (!(status = slot.ready.create()).ok()) return status;
        if (!(status = slot.committed.create()).ok()) return status;
        if (!(status = slot.done.create()).ok()) return status;
    }
    ingress_ = std::move(ingress);
    compute_ = std::move(compute);
    egress_ = std::move(egress);
    slots_ = std::move(slots);
    return {};
}
Status PipelineScheduler::validate(std::size_t slot) const {
    if (slots_.empty()) return {StatusCode::kInvalidState, "uninitialized"};
    if (slot >= slots_.size()) return {StatusCode::kInvalidArgument, "slot out of range"};
    return {};
}
cudaEvent_t PipelineScheduler::frame_ready_event(std::size_t s) const { return s < slots_.size() ? slots_[s].ready.get() : nullptr; }
cudaEvent_t PipelineScheduler::committed_event(std::size_t s) const { return s < slots_.size() ? slots_[s].committed.get() : nullptr; }
cudaEvent_t PipelineScheduler::egress_done_event(std::size_t s) const { return s < slots_.size() ? slots_[s].done.get() : nullptr; }
Status PipelineScheduler::advance(std::size_t s, Stage expected, Stage next,
                                   cudaStream_t stream, cudaEvent_t event, bool record) {
    auto status = validate(s);
    if (!status.ok()) return status;
    if (slots_[s].stage != expected) return {StatusCode::kInvalidState, "stage out of order"};
    status = Status::cuda(record ? cudaEventRecord(event, stream) : cudaStreamWaitEvent(stream, event, 0),
                          record ? "record pipeline event" : "wait pipeline event");
    if (status.ok()) slots_[s].stage = next;
    return status;
}
Status PipelineScheduler::record_frame_ready(std::size_t s) {
    auto status = validate(s);
    if (!status.ok()) return status;
    const auto stage = slots_[s].stage;
    if (stage != Stage::Fresh && stage != Stage::ReuseWait)
        return {StatusCode::kInvalidState, "slot requires reuse wait"};
    return advance(s, stage, Stage::Ready, ingress_.get(), frame_ready_event(s), true);
}
Status PipelineScheduler::wait_frame_ready_on_compute(std::size_t s) {
    return advance(s, Stage::Ready, Stage::ComputeWait, compute_.get(), frame_ready_event(s), false);
}
Status PipelineScheduler::record_committed(std::size_t s) {
    return advance(s, Stage::ComputeWait, Stage::Committed, compute_.get(), committed_event(s), true);
}
Status PipelineScheduler::wait_committed_on_egress(std::size_t s) {
    return advance(s, Stage::Committed, Stage::EgressWait, egress_.get(), committed_event(s), false);
}
Status PipelineScheduler::record_egress_done(std::size_t s) {
    auto status = advance(s, Stage::EgressWait, Stage::Done, egress_.get(), egress_done_event(s), true);
    if (status.ok()) slots_[s].done_recorded = true;
    return status;
}
Status PipelineScheduler::wait_egress_done_on_ingress(std::size_t s) {
    return advance(s, Stage::Done, Stage::ReuseWait, ingress_.get(), egress_done_event(s), false);
}
Status PipelineScheduler::synchronize_egress(std::size_t s) {
    auto status = validate(s);
    if (!status.ok()) return status;
    if (!slots_[s].done_recorded) return {StatusCode::kInvalidState, "egress not recorded"};
    return Status::cuda(cudaEventSynchronize(egress_done_event(s)), "synchronize egress");
}
Status PipelineScheduler::synchronize_all() {
    if (slots_.empty()) return {StatusCode::kInvalidState, "uninitialized"};
    // Drain every stream even when an earlier synchronization reports an error.
    auto a = Status::cuda(cudaStreamSynchronize(ingress_.get()), "sync ingress");
    auto b = Status::cuda(cudaStreamSynchronize(compute_.get()), "sync compute");
    auto c = Status::cuda(cudaStreamSynchronize(egress_.get()), "sync egress");
    return !a.ok() ? a : !b.ok() ? b : c;
}
} // namespace tp::clock
