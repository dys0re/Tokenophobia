#pragma once
#include "core/host/status.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
namespace tp::retina {
struct ShmConfig {
    std::string name;
    std::uint32_t slot_count = 4, max_pitch = 1280 * 4, max_height = 720;
    std::size_t slot_bytes = 0; // Overrides max_pitch * max_height when nonzero.
    bool create = true; // Exclusive creation; creator owns unlink, attachers never unlink.
};
// Payload transport only: FrameRing control is process-local. The transport must outlive
// its ring and all DMA using it. Creation/attachment and moves require quiescence.
class ShmTransport {
public:
    ShmTransport() = default;
    ~ShmTransport();
    ShmTransport(const ShmTransport&) = delete;
    ShmTransport& operator=(const ShmTransport&) = delete;
    ShmTransport(ShmTransport&& other) noexcept;
    ShmTransport& operator=(ShmTransport&& other) noexcept;
    tp::host::Status init(const ShmConfig& config);
    void reset() noexcept;
    [[nodiscard]] void* slot_ptr(std::uint32_t index) const;
    [[nodiscard]] std::size_t slot_bytes() const { return slot_bytes_; }
    [[nodiscard]] std::size_t slot_stride() const { return stride_; }
    [[nodiscard]] std::uint32_t slot_count() const { return count_; }
private:
    void* base_ = nullptr;
    std::size_t bytes_ = 0, slot_bytes_ = 0, stride_ = 0;
    std::uint32_t count_ = 0;
    std::string name_;
    bool owner_ = false, pinned_ = false;
};
}
