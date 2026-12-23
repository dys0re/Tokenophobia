#pragma once
#include <cuda_runtime_api.h>
#include <string>
#include <utility>
namespace tp::host {
enum class StatusCode { kOk, kInvalidArgument, kCudaError, kInsufficientMemory, kInvalidPlan, kCorruptImage, kCanaryCorrupt, kArenaSealed, kInvalidState };
class Status {
public:
    Status() = default;
    Status(StatusCode code, std::string message) : code_(code), message_(std::move(message)) {}
    [[nodiscard]] bool ok() const { return code_ == StatusCode::kOk; }
    explicit operator bool() const { return ok(); }
    [[nodiscard]] StatusCode code() const { return code_; }
    [[nodiscard]] const std::string& message() const { return message_; }
    static Status cuda(cudaError_t error, const char* operation) {
        return error == cudaSuccess ? Status{} : Status{StatusCode::kCudaError, std::string(operation) + ": " + cudaGetErrorString(error)};
    }
private:
    StatusCode code_ = StatusCode::kOk;
    std::string message_;
};
}
