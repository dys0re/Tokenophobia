#pragma once
#include "core/abi/control.hpp"
#include "core/host/handles.hpp"
#include <array>
namespace tp::arena {
// Two input/output slots with events protecting pinned memory from in-flight reuse.
// Allocate during bootstrap; upload/download do not allocate host or device memory.
class Staging {
public:
    host::Status initialize(std::size_t fallback_bytes_per_slot = 1024*1024);
    host::Status acquire(unsigned slot, abi::DeviceStepControlBlock*& input);
    host::Status upload(unsigned slot, abi::DeviceAddr control, cudaStream_t stream);
    host::Status download(unsigned slot, abi::DeviceAddr control, cudaStream_t stream);
    host::Status result(unsigned slot, const abi::DeviceStepControlBlock*& output);
    host::Status acquire_fallback(unsigned slot, void*& data, std::size_t& bytes);
    host::Status upload_fallback(unsigned slot, abi::DeviceAddr destination, std::size_t bytes, cudaStream_t stream);
    ~Staging();
private:
    host::PinnedHostBuffer controls_, fallback_;
    std::array<host::CudaEvent,2> events_;
    std::array<bool,2> pending_{}, acquired_{};
    std::size_t fallback_slot_bytes_ = 0;
    bool initialized_ = false;
    host::Status wait(unsigned slot);
};
}
