#pragma once
#include "core/abi/frame.hpp"
#include "retina/transport/shm_transport.hpp"
#include <atomic>
#include <memory>
namespace tp::retina {
enum class SlotState : std::uint64_t { FREE, PRODUCING, READY, ACQUIRED, GPU_IN_FLIGHT, RETIRED };
struct FrameLease {
    std::uint32_t slot_idx = 0;
    tp::abi::FrameView frame {};
};
struct RingTelemetry {
    std::atomic<std::uint64_t> produced{0}, reclaimed_stale_ready{0}, dropped_no_slot{0}, acquired{0}, retired{0};
};
// Single producer / single consumer, on separate host threads. Consumer owns all
// event operations (including polling). Control words tag state with frame_id to
// prevent READY ABA during scans. Leases are exclusive and invalid after release.
// Transport and ring destruction require joined host threads; destruction waits for DMA.
class FrameRing {
public:
    FrameRing() = default;
    ~FrameRing();
    FrameRing(const FrameRing&) = delete;
    FrameRing& operator=(const FrameRing&) = delete;
    tp::host::Status init(ShmTransport& transport);
    bool begin_produce(FrameLease& lease);
    tp::host::Status publish(const FrameLease& lease, std::uint32_t width, std::uint32_t height,
                             std::uint32_t pitch, tp::abi::FrameFormat format, std::uint64_t timestamp_ns);
    bool acquire_latest(FrameLease& lease, bool discard_older = true);
    tp::host::Status mark_gpu_in_flight(std::uint32_t slot, cudaStream_t stream);
    tp::host::Status poll_retirements();
    // ACQUIRED may be discarded; GPU_IN_FLIGHT is released only once its event completes.
    tp::host::Status retire_slot(std::uint32_t slot);
    [[nodiscard]] SlotState state(std::uint32_t slot) const;
    [[nodiscard]] const RingTelemetry& telemetry() const { return telemetry_; }
private:
    struct Slot {
        std::atomic<std::uint64_t> control{0};
        tp::abi::FrameView frame {};
        cudaEvent_t event = nullptr;
    };
    void release(std::uint32_t slot, std::uint64_t control);
    ShmTransport* transport_ = nullptr;
    std::unique_ptr<Slot[]> slots_;
    std::uint32_t count_ = 0;
    std::uint64_t next_id_ = 1;
    RingTelemetry telemetry_;
};
}
