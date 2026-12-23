#include "retina/ring/frame_ring.hpp"
#include <limits>
namespace tp::retina {
using tp::host::Status;
using tp::host::StatusCode;
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
namespace {
SlotState decode(std::uint64_t word) { return static_cast<SlotState>(word & 7); }
std::uint64_t with_state(std::uint64_t word, SlotState s) { return (word & ~std::uint64_t(7)) | static_cast<std::uint64_t>(s); }
}
FrameRing::~FrameRing() {
    for (std::uint32_t i = 0; i < count_; ++i) if (slots_[i].event) {
        if (state(i) == SlotState::GPU_IN_FLIGHT) cudaEventSynchronize(slots_[i].event);
        cudaEventDestroy(slots_[i].event);
    }
}
Status FrameRing::init(ShmTransport& t) {
    if (transport_ || !t.slot_count()) return {StatusCode::kInvalidArgument, "invalid ring init"};
    auto slots = std::make_unique<Slot[]>(t.slot_count());
    for (std::uint32_t i = 0; i < t.slot_count(); ++i) {
        auto e = cudaEventCreateWithFlags(&slots[i].event, cudaEventDisableTiming);
        if (e != cudaSuccess) {
            for (std::uint32_t j = 0; j < i; ++j) cudaEventDestroy(slots[j].event);
            return Status::cuda(e, "ring event creation");
        }
    }
    slots_ = std::move(slots); count_ = t.slot_count(); transport_ = &t;
    return {};
}
bool FrameRing::begin_produce(FrameLease& lease) {
    if (!transport_ || next_id_ > (std::numeric_limits<std::uint64_t>::max() >> 3)) return false;
    for (int pass = 0; pass < 2; ++pass) {
        std::uint32_t best = count_;
        std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();
        for (std::uint32_t i = 0; i < count_; ++i) {
            auto word = slots_[i].control.load(std::memory_order_acquire);
            if (decode(word) == (pass == 0 ? SlotState::FREE : SlotState::READY) && word < oldest) {
                best = i; oldest = word;
            }
        }
        if (best == count_) continue;
        if (slots_[best].control.compare_exchange_strong(oldest, (next_id_ << 3) | 1,
                                                       std::memory_order_acq_rel)) {
            lease = {}; lease.slot_idx = best;
            lease.frame.frame_id = next_id_++;
            lease.frame.planes[0] = reinterpret_cast<tp::abi::DeviceAddr>(transport_->slot_ptr(best));
            if (pass) ++telemetry_.reclaimed_stale_ready;
            return true;
        }
        // A consumer race can make this attempt fail; callers may retry.
    }
    ++telemetry_.dropped_no_slot;
    return false;
}
Status FrameRing::publish(const FrameLease& l, std::uint32_t w, std::uint32_t h,
                          std::uint32_t pitch, tp::abi::FrameFormat format, std::uint64_t ns) {
    if (l.slot_idx >= count_ || !w || !h || std::uint64_t(w) * 4 > pitch ||
        std::uint64_t(pitch) * h > transport_->slot_bytes() ||
        (format != tp::abi::FrameFormat::BGRX8888 && format != tp::abi::FrameFormat::RGBX8888))
        return {StatusCode::kInvalidArgument, "invalid frame geometry/format"};
    auto& s = slots_[l.slot_idx];
    if (s.control.load(std::memory_order_acquire) != ((l.frame.frame_id << 3) | 1))
        return {StatusCode::kInvalidState, "invalid producer lease"};
    s.frame = {}; s.frame.frame_id = l.frame.frame_id; s.frame.timestamp_ns = ns;
    s.frame.planes[0] = reinterpret_cast<tp::abi::DeviceAddr>(transport_->slot_ptr(l.slot_idx));
    s.frame.width = w; s.frame.height = h; s.frame.pitches[0] = pitch;
    s.frame.format = static_cast<std::uint32_t>(format);
    s.frame.transport = static_cast<std::uint32_t>(tp::abi::FrameTransport::SharedMemory);
    s.control.store((l.frame.frame_id << 3) | 2, std::memory_order_release);
    ++telemetry_.produced;
    return {};
}
bool FrameRing::acquire_latest(FrameLease& l, bool discard) {
    for (;;) {
        std::uint32_t best = count_; std::uint64_t newest = 0;
        for (std::uint32_t i = 0; i < count_; ++i) {
            auto word = slots_[i].control.load(std::memory_order_acquire);
            if (decode(word) == SlotState::READY && word > newest) { newest = word; best = i; }
        }
        if (best == count_) return false;
        if (!slots_[best].control.compare_exchange_strong(newest, with_state(newest, SlotState::ACQUIRED),
                                                        std::memory_order_acq_rel)) continue;
        l.slot_idx = best; l.frame = slots_[best].frame; ++telemetry_.acquired;
        if (discard) for (std::uint32_t i = 0; i < count_; ++i) {
            auto word = slots_[i].control.load(std::memory_order_acquire);
            if (decode(word) == SlotState::READY && (word >> 3) < l.frame.frame_id &&
                slots_[i].control.compare_exchange_strong(word, with_state(word, SlotState::RETIRED),
                                                         std::memory_order_acq_rel)) {
                slots_[i].control.store(with_state(word, SlotState::FREE), std::memory_order_release);
                ++telemetry_.retired;
            }
        }
        return true;
    }
}
SlotState FrameRing::state(std::uint32_t i) const {
    return i < count_ ? decode(slots_[i].control.load(std::memory_order_acquire)) : SlotState::RETIRED;
}
Status FrameRing::mark_gpu_in_flight(std::uint32_t i, cudaStream_t stream) {
    if (i >= count_ || state(i) != SlotState::ACQUIRED)
        return {StatusCode::kInvalidState, "slot not ACQUIRED"};
    auto e = cudaEventRecord(slots_[i].event, stream);
    // On failure the lease remains ACQUIRED: caller must synchronize its stream
    // before discarding it, because earlier submitted work may still reference SHM.
    if (e != cudaSuccess) return Status::cuda(e, "record frame retirement");
    auto word = slots_[i].control.load(std::memory_order_relaxed);
    slots_[i].control.store(with_state(word, SlotState::GPU_IN_FLIGHT), std::memory_order_release);
    return {};
}
void FrameRing::release(std::uint32_t i, std::uint64_t word) {
    slots_[i].control.store(with_state(word, SlotState::RETIRED), std::memory_order_release);
    slots_[i].control.store(with_state(word, SlotState::FREE), std::memory_order_release);
    ++telemetry_.retired;
}
Status FrameRing::retire_slot(std::uint32_t i) {
    if (i >= count_) return {StatusCode::kInvalidArgument, "invalid slot"};
    auto word = slots_[i].control.load(std::memory_order_acquire);
    if (decode(word) == SlotState::GPU_IN_FLIGHT) {
        auto e = cudaEventQuery(slots_[i].event);
        if (e != cudaSuccess) return Status::cuda(e, "retire frame event");
    } else if (decode(word) != SlotState::ACQUIRED) return {StatusCode::kInvalidState, "slot not leased"};
    release(i, word); return {};
}
Status FrameRing::poll_retirements() {
    for (std::uint32_t i = 0; i < count_; ++i) if (state(i) == SlotState::GPU_IN_FLIGHT) {
        auto e = cudaEventQuery(slots_[i].event);
        if (e == cudaErrorNotReady) continue;
        if (e != cudaSuccess) return Status::cuda(e, "query frame retirement");
        release(i, slots_[i].control.load(std::memory_order_relaxed));
    }
    return {};
}
}
