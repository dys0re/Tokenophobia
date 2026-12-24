#pragma once
#include "core/host/status.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <utility>
namespace tp::host {
// Destructors release only live handles; moved-from owners are empty.
class CudaStream {
public:
    CudaStream() = default;
    ~CudaStream() { if (value_) cudaStreamDestroy(value_); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
    CudaStream(CudaStream&& other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
    CudaStream& operator=(CudaStream&& other) noexcept { if (this != &other) { CudaStream tmp(std::move(other)); std::swap(value_, tmp.value_); } return *this; }
    Status create() { if (value_) return {StatusCode::kInvalidState, "stream already created"}; return Status::cuda(cudaStreamCreateWithFlags(&value_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags"); }
    cudaStream_t get() const { return value_; }
private:
    cudaStream_t value_ = nullptr;
};
class CudaEvent {
public:
    CudaEvent() = default;
    ~CudaEvent() { if (value_) cudaEventDestroy(value_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& other) noexcept : value_(std::exchange(other.value_, nullptr)) {}
    CudaEvent& operator=(CudaEvent&& other) noexcept { if (this != &other) { CudaEvent tmp(std::move(other)); std::swap(value_, tmp.value_); } return *this; }
    Status create(unsigned flags=cudaEventDisableTiming) { if (value_) return {StatusCode::kInvalidState, "event already created"}; return Status::cuda(cudaEventCreateWithFlags(&value_, flags), "cudaEventCreateWithFlags"); }
    cudaEvent_t get() const { return value_; }
private:
    cudaEvent_t value_ = nullptr;
};
template<bool Pinned> class BasicBuffer {
public:
    BasicBuffer() = default;
    ~BasicBuffer() { if (data_) { if constexpr (Pinned) cudaFreeHost(data_); else cudaFree(data_); } }
    BasicBuffer(const BasicBuffer&) = delete;
    BasicBuffer& operator=(const BasicBuffer&) = delete;
    BasicBuffer(BasicBuffer&& other) noexcept : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)) {}
    BasicBuffer& operator=(BasicBuffer&& other) noexcept { if (this != &other) { BasicBuffer tmp(std::move(other)); std::swap(data_, tmp.data_); std::swap(bytes_, tmp.bytes_); } return *this; }
    Status allocate(std::size_t bytes) {
        if (data_ || !bytes) return {StatusCode::kInvalidState, "buffer must be empty and size nonzero"};
        cudaError_t error;
        if constexpr (Pinned) error = cudaHostAlloc(&data_, bytes, cudaHostAllocDefault);
        else error = cudaMalloc(&data_, bytes);
        if (error == cudaSuccess) bytes_ = bytes;
        return Status::cuda(error, Pinned ? "cudaHostAlloc" : "cudaMalloc");
    }
    void* data() const { return data_; }
    std::size_t size() const { return bytes_; }
private:
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
};
using DeviceBuffer = BasicBuffer<false>;
using PinnedHostBuffer = BasicBuffer<true>;
}
