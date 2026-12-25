#include "clock/graph/graph_pool.hpp"
#include <cstring>

namespace tp::clock {
namespace {
using tp::host::Status;
using tp::host::StatusCode;
bool valid(GraphBucket b) { return static_cast<std::size_t>(b) < kGraphBucketCount; }
constexpr std::array<const char*, kGraphBucketCount> names{
    "Decode1", "Burst2", "Burst4", "Burst8", "Vision880", "Prefill64", "Prefill256",
    "Prefill1024", "CommitPrefix", "DeltaVerify16", "DeltaVerify64", "DeltaCommit",
    "Vision200", "Vision64", "DecisionProbe", "Decode1Bank1"};
constexpr std::array<std::uint32_t, kGraphBucketCount> capacities{
    1, 2, 4, 8, 880, 64, 256, 1024, 8, 16, 64, 8, 200, 64, 1, 1};
}
const char* bucket_name(GraphBucket b) noexcept { return valid(b) ? names[static_cast<std::size_t>(b)] : "Invalid"; }
std::uint32_t bucket_capacity(GraphBucket b) noexcept { return valid(b) ? capacities[static_cast<std::size_t>(b)] : 0; }
GraphPool::~GraphPool() {
    if (control_pending_) cudaEventSynchronize(control_done_.get());
    for (std::size_t i = 0; i < 2; ++i)
        if (staging_pending_[i]) cudaEventSynchronize(staging_done_[i].get());
    for (auto graph : graphs_) if (graph) cudaGraphExecDestroy(graph);
}
Status GraphPool::initialize(tp::abi::DeviceStepControlBlock* external) {
    if (sealed_) return {kSealed, "pool sealed"};
    if (initialized_ || control_) return {StatusCode::kInvalidState, "already initialized"};
    if (external && reinterpret_cast<std::uintptr_t>(external) % 256)
        return {StatusCode::kInvalidArgument, "control alignment"};
    // Local owners make partial initialization failures safely retryable.
    tp::host::DeviceBuffer device;
    tp::host::PinnedHostBuffer staging, readback;
    std::array<tp::host::CudaEvent, 2> events;
    tp::host::CudaEvent done;
    Status status;
    if (!external) {
        status = device.allocate(256);
        if (!status.ok()) return status;
    }
    if (!(status = staging.allocate(512)).ok()) return status;
    if (!(status = readback.allocate(256)).ok()) return status;
    for (auto& event : events) if (!(status = event.create()).ok()) return status;
    if (!(status = done.create()).ok()) return status;
    auto* pointer = external ? external : static_cast<tp::abi::DeviceStepControlBlock*>(device.data());
    if (!(status = Status::cuda(cudaMemset(pointer, 0, 256), "initialize control")).ok()) return status;
    owned_control_ = std::move(device);
    staging_ = std::move(staging);
    readback_ = std::move(readback);
    staging_done_ = std::move(events);
    control_done_ = std::move(done);
    control_ = pointer;
    initialized_ = true;
    return {};
}
Status GraphPool::validate_capture(GraphBucket b, cudaStream_t stream) const {
    if (sealed_) return {kSealed, "pool sealed"};
    if (!initialized_) return {StatusCode::kInvalidState, "pool uninitialized"};
    if (!valid(b) || !stream) return {StatusCode::kInvalidArgument, "bucket or stream"};
    return {};
}
Status GraphPool::install_graph(GraphBucket b, cudaGraph_t graph, cudaStream_t stream, ControlInputs inputs) {
    cudaGraphExec_t exec = nullptr;
    auto error = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (error != cudaSuccess) return Status::cuda(error, "instantiate graph");
    error = cudaGraphUpload(exec, stream);
    if (error != cudaSuccess) {
        cudaGraphExecDestroy(exec);
        return Status::cuda(error, "upload graph");
    }
    error = cudaStreamSynchronize(stream);
    if (error != cudaSuccess) {
        cudaGraphExecDestroy(exec);
        return Status::cuda(error, "wait for graph upload");
    }
    const auto index = static_cast<std::size_t>(b);
    auto& previous = graphs_[index];
    if (previous) cudaGraphExecDestroy(previous);
    previous = exec;
    inputs_[index] = inputs;
    ++capture_count_;
    return {};
}
Status GraphPool::seal() {
    if (!initialized_) return {StatusCode::kInvalidState, "pool uninitialized"};
    sealed_ = true;
    return {};
}
bool GraphPool::is_captured(GraphBucket b) const { return valid(b) && graphs_[static_cast<std::size_t>(b)]; }
std::uint64_t GraphPool::launch_count(GraphBucket b) const { return valid(b) ? launches_[static_cast<std::size_t>(b)] : 0; }
Status GraphPool::order_control(cudaStream_t stream) {
    if (!initialized_) return {StatusCode::kInvalidState, "pool uninitialized"};
    if (!stream) return {StatusCode::kInvalidArgument, "null stream"};
    return control_pending_ ? Status::cuda(cudaStreamWaitEvent(stream, control_done_.get(), 0), "wait control") : Status{};
}
Status GraphPool::finish_control(cudaStream_t stream) {
    auto status = Status::cuda(cudaEventRecord(control_done_.get(), stream), "record control");
    if (status.ok()) control_pending_ = true;
    return status;
}
Status GraphPool::launch(GraphBucket b, const tp::abi::DeviceStepControlBlock& host, cudaStream_t stream) {
    if (!sealed_) return {StatusCode::kInvalidState, "pool unsealed"};
    if (!valid(b) || !stream) return {StatusCode::kInvalidArgument, "bucket or stream"};
    if (!is_captured(b)) return {StatusCode::kInvalidState, "bucket uncaptured"};
    const auto index = static_cast<std::size_t>(b);
    const auto slot = next_slot_;
    Status status;
    if (staging_pending_[slot] &&
        !(status = Status::cuda(cudaEventSynchronize(staging_done_[slot].get()), "wait staging")).ok()) return status;
    if (!(status = order_control(stream)).ok()) return status;
    auto* source = static_cast<unsigned char*>(staging_.data()) + slot * 256;
    auto* destination = reinterpret_cast<unsigned char*>(control_);
    std::memcpy(source, &host, 256);
    constexpr int reserved = offsetof(tp::abi::DeviceStepControlBlock, reserved);
    const int end = inputs_[index] == ControlInputs::Decode1 ? reserved + 2 * sizeof(std::uint64_t) : reserved;
    for (const auto range : {std::pair{0, 68}, std::pair{72, 32}, std::pair{112, end - 112}}) {
        auto error = cudaMemcpyAsync(destination + range.first, source + range.first,
                                     range.second, cudaMemcpyHostToDevice, stream);
        if (error != cudaSuccess) {
            // Drain partial copies before allowing staging reuse on an error path.
            cudaStreamSynchronize(stream);
            return Status::cuda(error, "stage control");
        }
    }
    status = Status::cuda(cudaEventRecord(staging_done_[slot].get(), stream), "record staging");
    if (!status.ok()) { cudaStreamSynchronize(stream); return status; }
    staging_pending_[slot] = true;
    next_slot_ = (slot + 1) % 2;
    auto error = cudaGraphLaunch(graphs_[index], stream);
    if (error != cudaSuccess) { cudaStreamSynchronize(stream); return Status::cuda(error, "launch graph"); }
    if (!(status = finish_control(stream)).ok()) { cudaStreamSynchronize(stream); return status; }
    ++launch_count_;
    ++launches_[index];
    return {};
}
Status GraphPool::reset_control_block(cudaStream_t stream) {
    auto status = order_control(stream);
    if (!status.ok()) return status;
    if (!(status = Status::cuda(cudaMemsetAsync(control_, 0, 256, stream), "reset control")).ok()) return status;
    status = finish_control(stream);
    if (!status.ok()) cudaStreamSynchronize(stream);
    return status;
}
Status GraphPool::readback_control_block(tp::abi::DeviceStepControlBlock& out, cudaStream_t stream) {
    auto status = order_control(stream);
    if (!status.ok()) return status;
    status = Status::cuda(cudaMemcpyAsync(readback_.data(), control_, 256, cudaMemcpyDeviceToHost, stream), "read control");
    if (!status.ok()) return status;
    if (!(status = Status::cuda(cudaStreamSynchronize(stream), "wait readback")).ok()) return status;
    std::memcpy(&out, readback_.data(), 256);
    return {};
}
} // namespace tp::clock
