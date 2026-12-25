#pragma once
#include "core/abi/control.hpp"
#include "core/host/handles.hpp"
#include <array>
#include <functional>
#include <type_traits>
#include <utility>

namespace tp::clock {
inline constexpr tp::host::StatusCode kSealed = tp::host::StatusCode::kArenaSealed;
enum class GraphBucket : std::uint32_t {
    Decode1, Burst2, Burst4, Burst8, Vision880, Prefill64, Prefill256,
    Prefill1024, CommitPrefix, DeltaVerify16, DeltaVerify64, DeltaCommit,
    Vision200, Vision64, DecisionProbe, Decode1Bank1, Count
};
inline constexpr std::size_t kGraphBucketCount = static_cast<std::size_t>(GraphBucket::Count);
const char* bucket_name(GraphBucket bucket) noexcept;
std::uint32_t bucket_capacity(GraphBucket bucket) noexcept;

// Host-thread confined. Stream dependencies serialize access to the shared control
// block, including launches on different compute streams. Captured resources must
// outlive the pool. Destruction drains outstanding work before releasing storage.
class GraphPool {
public:
    // Decode1 uses reserved[0:2] for token ID and signed RoPE delta.
    enum class ControlInputs { Standard, Decode1 };
    GraphPool() = default;
    ~GraphPool();
    GraphPool(const GraphPool&) = delete;
    GraphPool& operator=(const GraphPool&) = delete;
    tp::host::Status initialize(tp::abi::DeviceStepControlBlock* external_control = nullptr);
    template<class CaptureFn>
    tp::host::Status capture_bucket(GraphBucket bucket, cudaStream_t stream, CaptureFn&& fn,
                                    ControlInputs inputs = ControlInputs::Standard) {
        auto status = validate_capture(bucket, stream);
        if (!status.ok()) return status;
        auto error = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
        if (error != cudaSuccess) return tp::host::Status::cuda(error, "begin capture");
        tp::host::Status callback_status;
        try {
            if constexpr (std::is_void_v<std::invoke_result_t<CaptureFn, cudaStream_t,
                                           tp::abi::DeviceStepControlBlock*>>) {
                std::invoke(std::forward<CaptureFn>(fn), stream, control_);
            } else {
                callback_status = std::invoke(std::forward<CaptureFn>(fn), stream, control_);
            }
        } catch (...) {
            cudaGraph_t abandoned = nullptr;
            cudaStreamEndCapture(stream, &abandoned);
            if (abandoned) cudaGraphDestroy(abandoned);
            throw;
        }
        cudaGraph_t graph = nullptr;
        error = cudaStreamEndCapture(stream, &graph);
        if (!callback_status.ok() || error != cudaSuccess) {
            if (graph) cudaGraphDestroy(graph);
            return !callback_status.ok() ? callback_status :
                tp::host::Status::cuda(error, "end capture");
        }
        return install_graph(bucket, graph, stream, inputs);
    }
    tp::host::Status seal();
    tp::host::Status launch(GraphBucket bucket, const tp::abi::DeviceStepControlBlock& control,
                            cudaStream_t compute_stream);
    // Explicit full reset is stream ordered; callers opt into clearing device outputs.
    tp::host::Status reset_control_block(cudaStream_t stream);
    // Synchronous readback through pinned storage allocated during initialize().
    tp::host::Status readback_control_block(tp::abi::DeviceStepControlBlock& out,
                                            cudaStream_t stream);
    tp::abi::DeviceStepControlBlock* device_control_block() const { return control_; }
    tp::abi::DeviceAddr device_control_addr() const {
        return reinterpret_cast<tp::abi::DeviceAddr>(control_);
    }
    std::size_t device_bytes() const { return owned_control_.size(); }
    bool sealed() const { return sealed_; }
    bool is_captured(GraphBucket bucket) const;
    std::uint64_t capture_count() const { return capture_count_; }
    std::uint64_t launch_count() const { return launch_count_; }
    std::uint64_t launch_count(GraphBucket bucket) const;
private:
    tp::host::Status validate_capture(GraphBucket, cudaStream_t) const;
    tp::host::Status install_graph(GraphBucket, cudaGraph_t, cudaStream_t, ControlInputs);
    tp::host::Status order_control(cudaStream_t stream);
    tp::host::Status finish_control(cudaStream_t stream);
    std::array<cudaGraphExec_t, kGraphBucketCount> graphs_{};
    std::array<std::uint64_t, kGraphBucketCount> launches_{};
    std::array<ControlInputs, kGraphBucketCount> inputs_{};
    tp::host::DeviceBuffer owned_control_;
    tp::host::PinnedHostBuffer staging_, readback_;
    std::array<tp::host::CudaEvent, 2> staging_done_;
    tp::host::CudaEvent control_done_;
    std::array<bool, 2> staging_pending_{};
    tp::abi::DeviceStepControlBlock* control_ = nullptr;
    std::size_t next_slot_ = 0;
    std::uint64_t capture_count_ = 0, launch_count_ = 0;
    bool initialized_ = false, sealed_ = false, control_pending_ = false;
};
} // namespace tp::clock
