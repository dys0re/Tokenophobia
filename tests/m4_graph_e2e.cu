// Standalone build: see the compile/run commands in the M4-B implementation report.
// Use --cudart shared + LD_PRELOAD=libm1_audit.so for dynamic interposition;
// --wrap remains enabled in both variants and does not conflict with the DSO.
#include "clock/graph/graph_pool.hpp"
#include "clock/schedule/pipeline_scheduler.hpp"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>

namespace {
std::atomic<bool> auditing{false};
std::atomic<std::uint64_t> wrapped{0};
void note() { if (auditing.load(std::memory_order_relaxed)) ++wrapped; }
void require(bool value, const char* message) {
    if (!value) { std::fprintf(stderr, "FAIL: %s\n", message); std::exit(1); }
}
void check(tp::host::Status status) { require(status.ok(), status.message().c_str()); }
void cu(cudaError_t error) { require(error == cudaSuccess, cudaGetErrorString(error)); }
void lt(cublasStatus_t status) { require(status == CUBLAS_STATUS_SUCCESS, "cuBLASLt failure"); }
using Control = tp::abi::DeviceStepControlBlock;
using Bucket = tp::clock::GraphBucket;
constexpr std::array buckets{Bucket::Decode1, Bucket::Burst2, Bucket::Burst4,
                            Bucket::Burst8, Bucket::Prefill64, Bucket::CommitPrefix};
constexpr int dim = 16, elements = dim * dim;
struct Output {
    float matrix[elements];
    std::uint64_t dynamic[6];
    std::uint64_t previous[13]; // accepted, status, error, all ten reserved words
};
static_assert(sizeof(Output) == elements * 4 + 19 * 8);
__device__ void delay(unsigned long long ticks) {
    auto start = clock64();
    while (clock64() - start < ticks) {}
}
__global__ void prepare(const Control* c, __nv_bfloat16* a) {
    const auto seed = c->step_id + c->tape_pos + c->token_count + c->context_len +
                      c->frontier_bank + c->proposed_len;
    const int i = threadIdx.x;
    a[i] = __float2bfloat16(static_cast<float>((seed + i) % 8 + 1));
}
__global__ void finish(Control* c, const float* matrix) {
    auto* out = reinterpret_cast<Output*>(c->readout_output);
    const int i = threadIdx.x;
    out->matrix[i] = matrix[i];
    if (i != 0) return;
    if (c->flags) delay(2000000);
    out->dynamic[0] = c->step_id;
    out->dynamic[1] = c->tape_pos;
    out->dynamic[2] = c->token_count;
    out->dynamic[3] = c->context_len;
    out->dynamic[4] = c->frontier_bank;
    out->dynamic[5] = c->proposed_len;
    out->previous[0] = c->accepted_len;
    out->previous[1] = c->status;
    out->previous[2] = c->error_code;
    for (int j = 0; j < 10; ++j) out->previous[j + 3] = c->reserved[j];
    auto payload = *reinterpret_cast<const std::uint32_t*>(c->input_tokens);
    c->accepted_len = c->proposed_len < c->token_count ? c->proposed_len : c->token_count;
    c->status = static_cast<std::uint32_t>(c->step_id) ^ c->context_len ^ payload;
    c->error_code = c->frontier_bank;
    c->reserved[0] = c->step_id * 1009 + c->tape_pos + payload;
}
__global__ void preprocess(std::uint32_t* payload) {
    delay(1000000);
    *payload = *payload * 3 + 7;
}

struct Gemm {
    tp::host::DeviceBuffer a, b, d, workspace;
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t ab = nullptr, output = nullptr;
    cublasLtMatmulPreference_t preference = nullptr;
    cublasLtMatmulAlgo_t algorithm{};
    ~Gemm() {
        if (preference) cublasLtMatmulPreferenceDestroy(preference);
        if (output) cublasLtMatrixLayoutDestroy(output);
        if (ab) cublasLtMatrixLayoutDestroy(ab);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (handle) cublasLtDestroy(handle);
    }
    void initialize() {
        check(a.allocate(elements * sizeof(__nv_bfloat16)));
        check(b.allocate(elements * sizeof(__nv_bfloat16)));
        check(d.allocate(elements * sizeof(float)));
        check(workspace.allocate(4 * 1024 * 1024));
        std::array<__nv_bfloat16, elements> weights{};
        for (int i = 0; i < elements; ++i) weights[i] = __float2bfloat16(static_cast<float>(i % 3 - 1));
        cu(cudaMemcpy(b.data(), weights.data(), sizeof(weights), cudaMemcpyHostToDevice));
        lt(cublasLtCreate(&handle));
        lt(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        lt(cublasLtMatrixLayoutCreate(&ab, CUDA_R_16BF, dim, dim, dim));
        lt(cublasLtMatrixLayoutCreate(&output, CUDA_R_32F, dim, dim, dim));
        lt(cublasLtMatmulPreferenceCreate(&preference));
        const std::size_t bytes = workspace.size();
        lt(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &bytes, sizeof(bytes)));
        cublasLtMatmulHeuristicResult_t result{};
        int count = 0;
        lt(cublasLtMatmulAlgoGetHeuristic(handle, operation, ab, ab, output, output, preference, 1, &result, &count));
        require(count == 1 && result.state == CUBLAS_STATUS_SUCCESS, "BF16 heuristic");
        algorithm = result.algo;
    }
    tp::host::Status enqueue(cudaStream_t stream, Control* control) {
        prepare<<<1, elements, 0, stream>>>(control, static_cast<__nv_bfloat16*>(a.data()));
        auto error = cudaGetLastError();
        if (error != cudaSuccess) return tp::host::Status::cuda(error, "prepare");
        const float alpha = 1, beta = 0;
        auto status = cublasLtMatmul(handle, operation, &alpha, a.data(), ab, b.data(), ab,
                                    &beta, d.data(), output, d.data(), output,
                                    &algorithm, workspace.data(), workspace.size(), stream);
        if (status != CUBLAS_STATUS_SUCCESS)
            return {tp::host::StatusCode::kInvalidState, "matmul"};
        finish<<<1, elements, 0, stream>>>(control, static_cast<const float*>(d.data()));
        return tp::host::Status::cuda(cudaGetLastError(), "finish");
    }
};
struct Timings {
    std::array<cudaEvent_t, 80> events{};
    void initialize() { for (auto& event : events) cu(cudaEventCreate(&event)); }
    ~Timings() { for (auto event : events) if (event) cudaEventDestroy(event); }
    cudaEvent_t at(int frame, int phase) const { return events[frame * 4 + phase]; }
};
Control make_control(int step, Bucket bucket, void* result, void* payload) {
    Control c{};
    c.step_id = 100 + step * 17;
    c.tape_pos = step * 31;
    c.bucket_capacity = tp::clock::bucket_capacity(bucket);
    c.token_count = 1 + step % c.bucket_capacity;
    c.context_len = 5 + step * 43;
    c.frontier_bank = step % 2;
    c.proposed_len = step % 9;
    c.frame_slot = step % 4;
    c.readout_output = reinterpret_cast<tp::abi::DeviceAddr>(result);
    c.input_tokens = reinterpret_cast<tp::abi::DeviceAddr>(payload);
    // Poison all device-output fields: staging MUST NOT propagate these values.
    c.accepted_len = 0xdeadbeef;
    c.status = 0xabcd1234;
    c.error_code = 0xfefefefe;
    for (auto& word : c.reserved) word = 0xaaaaaaaaaaaaaaaaULL;
    return c;
}
void update_expected(Control& previous, const Control& c, std::uint32_t payload, Output& expected) {
    const auto seed = c.step_id + c.tape_pos + c.token_count + c.context_len + c.frontier_bank + c.proposed_len;
    for (int col = 0; col < dim; ++col) for (int row = 0; row < dim; ++row) {
        float sum = 0;
        for (int k = 0; k < dim; ++k)
            sum += static_cast<float>((seed + row + k * dim) % 8 + 1) * ((k + col * dim) % 3 - 1);
        expected.matrix[row + col * dim] = sum;
    }
    const std::uint64_t dynamic[]{c.step_id, c.tape_pos, c.token_count, c.context_len, c.frontier_bank, c.proposed_len};
    std::memcpy(expected.dynamic, dynamic, sizeof(dynamic));
    expected.previous[0] = previous.accepted_len;
    expected.previous[1] = previous.status;
    expected.previous[2] = previous.error_code;
    std::memcpy(expected.previous + 3, previous.reserved, sizeof(previous.reserved));
    previous.accepted_len = c.proposed_len < c.token_count ? c.proposed_len : c.token_count;
    previous.status = static_cast<std::uint32_t>(c.step_id) ^ c.context_len ^ payload;
    previous.error_code = c.frontier_bank;
    previous.reserved[0] = c.step_id * 1009 + c.tape_pos + payload;
}
void equal_outputs(const Control& a, const Control& b) {
    require(a.accepted_len == b.accepted_len && a.status == b.status && a.error_code == b.error_code &&
            std::memcmp(a.reserved, b.reserved, sizeof(a.reserved)) == 0, "control outputs bit-exact");
}
void stage_eager(Control* target, void* pinned, const Control& c, cudaStream_t stream) {
    std::memcpy(pinned, &c, 256);
    for (auto range : {std::pair{0, 68}, std::pair{72, 32}, std::pair{112, 64}})
        cu(cudaMemcpyAsync(reinterpret_cast<char*>(target) + range.first,
                           static_cast<char*>(pinned) + range.first, range.second, cudaMemcpyHostToDevice, stream));
}
} // namespace
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** pointer, std::size_t bytes) {
    note(); return __real_cudaMalloc(pointer, bytes);
}
extern "C" cudaError_t __wrap_cudaFree(void* pointer) { note(); return __real_cudaFree(pointer); }

int main() {
    tp::clock::GraphPool pool;
    tp::clock::PipelineScheduler scheduler;
    using Code = tp::host::StatusCode;
    require(pool.seal().code() == Code::kInvalidState, "uninitialized seal");
    require(scheduler.record_frame_ready().code() == Code::kInvalidState, "uninitialized scheduler");
    require(scheduler.initialize(0).code() == Code::kInvalidArgument, "zero ring");
    check(scheduler.initialize());
    check(pool.initialize());
    const auto stream = scheduler.compute_stream();
    require(scheduler.wait_frame_ready_on_compute().code() == Code::kInvalidState, "unrecorded event wait");
    require(scheduler.record_frame_ready(4).code() == Code::kInvalidArgument, "invalid slot");
    require(pool.capture_bucket(Bucket::Count, stream, [](auto, auto*) {}).code() == Code::kInvalidArgument, "invalid bucket");
    require(pool.capture_bucket(Bucket::Decode1, nullptr, [](auto, auto*) {}).code() == Code::kInvalidArgument, "default capture stream");
    // Both returned errors and exceptions must leave the capture stream reusable.
    auto failure = pool.capture_bucket(Bucket::Decode1, stream, [](auto, auto*) -> tp::host::Status {
        return {Code::kInvalidArgument, "intentional"};
    });
    require(!failure.ok() && pool.capture_count() == 0, "capture callback failure");
    try {
        pool.capture_bucket(Bucket::Decode1, stream, [](auto, auto*) { throw std::runtime_error("intentional"); });
        require(false, "capture callback exception");
    } catch (const std::runtime_error&) {}
    cudaStreamCaptureStatus capture_state;
    cu(cudaStreamIsCapturing(stream, &capture_state));
    require(capture_state == cudaStreamCaptureStatusNone, "capture cleanup");

    Gemm gemm;
    gemm.initialize();
    tp::host::DeviceBuffer eager_control, eager_output, graph_output, payloads, frame_outputs;
    tp::host::PinnedHostBuffer eager_stage, results, controls, frame_inputs, frame_results;
    check(eager_control.allocate(256));
    check(eager_output.allocate(sizeof(Output)));
    check(graph_output.allocate(sizeof(Output)));
    check(payloads.allocate(4 * sizeof(std::uint32_t)));
    check(frame_outputs.allocate(4 * sizeof(Output)));
    check(eager_stage.allocate(256));
    check(results.allocate(2 * sizeof(Output)));
    check(controls.allocate(512));
    check(frame_inputs.allocate(20 * sizeof(std::uint32_t)));
    check(frame_results.allocate(20 * sizeof(Output)));
    cu(cudaMemset(payloads.data(), 0, payloads.size()));
    Timings timings;
    timings.initialize();
    auto* eager = static_cast<Control*>(eager_control.data());
    auto* host_controls = static_cast<Control*>(controls.data());
    auto warmup = make_control(0, Bucket::Decode1, graph_output.data(), payloads.data());
    // Exact captured addresses: control, A/B/D, workspace, and output targets.
    stage_eager(pool.device_control_block(), eager_stage.data(), warmup, stream);
    for (auto bucket : buckets) {
        (void)bucket;
        check(gemm.enqueue(stream, pool.device_control_block()));
    }
    cu(cudaStreamSynchronize(stream));
    for (auto bucket : buckets)
        check(pool.capture_bucket(bucket, stream, [&](auto s, auto* c) { return gemm.enqueue(s, c); }));
    require(pool.capture_count() == buckets.size(), "capture count");
    // Warm eager path too; no library first-use work may occur inside audit.
    cu(cudaMemsetAsync(eager, 0, 256, stream));
    auto eager_warm = make_control(0, Bucket::Decode1, eager_output.data(), payloads.data());
    stage_eager(eager, eager_stage.data(), eager_warm, stream);
    check(gemm.enqueue(stream, eager));
    cu(cudaStreamSynchronize(stream));
    check(pool.reset_control_block(stream));
    cu(cudaMemsetAsync(eager, 0, 256, stream));
    // Sentinel outputs in every reserved word catch range and boundary mistakes.
    Control initial{};
    initial.accepted_len = 19; initial.status = 23; initial.error_code = 29;
    for (int i = 0; i < 10; ++i) initial.reserved[i] = 10000 + i;
    std::memcpy(eager_stage.data(), &initial, 256);
    cu(cudaMemcpyAsync(pool.device_control_block(), eager_stage.data(), 256, cudaMemcpyHostToDevice, stream));
    cu(cudaMemcpyAsync(eager, eager_stage.data(), 256, cudaMemcpyHostToDevice, stream));
    cu(cudaStreamSynchronize(stream));

    using Begin = void (*)();
    using End = std::uint64_t (*)();
    auto audit_begin = reinterpret_cast<Begin>(dlsym(RTLD_DEFAULT, "tp_m1_audit_begin"));
    auto audit_end = reinterpret_cast<End>(dlsym(RTLD_DEFAULT, "tp_m1_audit_end"));
    require((audit_begin != nullptr) == (audit_end != nullptr), "audit symbols paired");
    if (std::getenv("TP_REQUIRE_M1_AUDIT")) require(audit_begin, "M1 audit loaded");
    // Resolve and exercise the audit's CUDA allocator interposition before SEAL.
    if (audit_begin) {
        void* probe = nullptr;
        cu(cudaMalloc(&probe, 4)); cu(cudaFree(probe));
        wrapped.store(0); auditing.store(true); audit_begin();
        cu(cudaMalloc(&probe, 4)); cu(cudaFree(probe));
        const auto probe_calls = audit_end(); auditing.store(false);
        require(probe_calls >= 2 && wrapped.load() == 2, "both allocation audits detect canary");
    }
    check(pool.seal());
    const auto captures = pool.capture_count();
    wrapped.store(0); auditing.store(true);
    if (audit_begin) audit_begin();
    bool invoked = false;
    auto rejected = pool.capture_bucket(Bucket::Decode1, stream, [&](auto, auto*) { invoked = true; });
    require(!rejected.ok() && rejected.code() == tp::clock::kSealed && !invoked &&
            pool.capture_count() == captures, "post-SEAL capture rejection");
    require(pool.initialize().code() == tp::clock::kSealed, "post-SEAL initialize rejection");
    require(pool.launch(Bucket::Vision880, warmup, stream).code() == Code::kInvalidState, "uncaptured launch");
    require(pool.launch(Bucket::Count, warmup, stream).code() == Code::kInvalidArgument, "invalid launch");
    require(pool.launch(Bucket::Decode1, warmup, nullptr).code() == Code::kInvalidArgument, "null launch stream");
    std::puts("PASS post-SEAL capture rejection: kSealed, callback not invoked, capture_count unchanged");

    Control previous = initial;
    std::array<std::uint64_t, tp::clock::kGraphBucketCount> counts{};
    for (int step = 0; step < 50; ++step) {
        auto bucket = buckets[step % buckets.size()];
        auto c = make_control(step, bucket, graph_output.data(), payloads.data());
        check(pool.launch(bucket, c, stream));
        auto ec = c;
        ec.readout_output = reinterpret_cast<tp::abi::DeviceAddr>(eager_output.data());
        stage_eager(eager, eager_stage.data(), ec, stream);
        check(gemm.enqueue(stream, eager));
        cu(cudaMemcpyAsync(results.data(), graph_output.data(), sizeof(Output), cudaMemcpyDeviceToHost, stream));
        cu(cudaMemcpyAsync(static_cast<char*>(results.data()) + sizeof(Output), eager_output.data(), sizeof(Output), cudaMemcpyDeviceToHost, stream));
        cu(cudaMemcpyAsync(host_controls + 1, eager, 256, cudaMemcpyDeviceToHost, stream));
        check(pool.readback_control_block(host_controls[0], stream));
        auto* output = static_cast<Output*>(results.data());
        require(std::memcmp(output, output + 1, sizeof(Output)) == 0, "O6 eager vs replay every byte");
        Output expected{};
        update_expected(previous, c, 0, expected);
        require(std::memcmp(output, &expected, sizeof(Output)) == 0, "independent CPU ground truth + preserved outputs");
        equal_outputs(host_controls[0], host_controls[1]);
        equal_outputs(host_controls[0], previous);
        ++counts[static_cast<std::size_t>(bucket)];
    }
    std::puts("PASS O6: 50 steps, 6 buckets, memcmp=0 (0-bit difference), all output tensors/control outputs");
    std::puts("PASS control partition: previous accepted/status/error and all reserved words survive poisoned host staging");

    auto* inputs = static_cast<std::uint32_t*>(frame_inputs.data());
    auto* device_payloads = static_cast<std::uint32_t*>(payloads.data());
    auto* device_outputs = static_cast<Output*>(frame_outputs.data());
    auto* frame_host_outputs = static_cast<Output*>(frame_results.data());
    for (int frame = 0; frame < 20; ++frame) inputs[frame] = frame * 11 + 1;
    for (int frame = 0; frame < 20; ++frame) {
        const auto slot = scheduler.slot_for_frame(frame);
        if (frame >= 4) check(scheduler.wait_egress_done_on_ingress(slot));
        auto ingress = scheduler.ingress_stream();
        auto egress = scheduler.egress_stream();
        cu(cudaEventRecord(timings.at(frame, 0), ingress));
        cu(cudaMemcpyAsync(device_payloads + slot, inputs + frame, sizeof(std::uint32_t), cudaMemcpyHostToDevice, ingress));
        preprocess<<<1, 1, 0, ingress>>>(device_payloads + slot);
        cu(cudaGetLastError());
        cu(cudaEventRecord(timings.at(frame, 1), ingress));
        check(scheduler.record_frame_ready(slot));
        check(scheduler.wait_frame_ready_on_compute(slot));
        cu(cudaEventRecord(timings.at(frame, 2), stream));
        auto bucket = buckets[frame % buckets.size()];
        auto c = make_control(50 + frame, bucket, device_outputs + slot, device_payloads + slot);
        c.flags = 1;
        check(pool.launch(bucket, c, stream));
        cu(cudaEventRecord(timings.at(frame, 3), stream));
        check(scheduler.record_committed(slot));
        check(scheduler.wait_committed_on_egress(slot));
        // Immutable pinned per-frame destinations retain all 20 receipts without
        // host synchronization when the four device frame slots are reused.
        cu(cudaMemcpyAsync(frame_host_outputs + frame, device_outputs + slot, sizeof(Output), cudaMemcpyDeviceToHost, egress));
        check(scheduler.record_egress_done(slot));
        ++counts[static_cast<std::size_t>(bucket)];
    }
    check(scheduler.synchronize_all());
    for (std::size_t slot = 0; slot < 4; ++slot) check(scheduler.synchronize_egress(slot));
    for (int frame = 0; frame < 20; ++frame) {
        auto bucket = buckets[frame % buckets.size()];
        auto c = make_control(50 + frame, bucket, nullptr, nullptr);
        Output expected{};
        update_expected(previous, c, inputs[frame] * 3 + 7, expected);
        require(std::memcmp(frame_host_outputs + frame, &expected, sizeof(Output)) == 0, "pipeline frame ground truth");
    }
    Control final_control{};
    check(pool.readback_control_block(final_control, stream));
    equal_outputs(final_control, previous);
    int overlaps = 0;
    for (int frame = 0; frame < 19; ++frame) {
        float ingress_start, ingress_end, compute_start, compute_end;
        cu(cudaEventElapsedTime(&ingress_start, timings.at(0, 0), timings.at(frame + 1, 0)));
        cu(cudaEventElapsedTime(&ingress_end, timings.at(0, 0), timings.at(frame + 1, 1)));
        cu(cudaEventElapsedTime(&compute_start, timings.at(0, 0), timings.at(frame, 2)));
        cu(cudaEventElapsedTime(&compute_end, timings.at(0, 0), timings.at(frame, 3)));
        if (ingress_start < compute_end && compute_start < ingress_end) ++overlaps;
    }
    require(overlaps > 0, "measured ingress(n+1)/compute(n) overlap");
    require(pool.capture_count() == captures && pool.launch_count() == 70, "zero recaptures + 70 launches");
    for (auto bucket : buckets)
        require(pool.launch_count(bucket) == counts[static_cast<std::size_t>(bucket)], "per-bucket launch count");
    const auto audit_calls = audit_end ? audit_end() : 0;
    auditing.store(false);
    require(wrapped.load() == 0 && audit_calls == 0, "zero post-SEAL allocation/free calls");
    std::printf("PASS 3-stream pipeline: 20/20 frames bit-exact, 4 slots, %d measured adjacent-frame overlaps\n", overlaps);
    std::printf("PASS post-SEAL: wrap_alloc_calls=%llu, m1_audit_calls=%llu (%s), captures=%llu unchanged, launches=70\n",
                static_cast<unsigned long long>(wrapped.load()), static_cast<unsigned long long>(audit_calls),
                audit_begin ? "active" : "not loaded; run shared-runtime/preload variant", static_cast<unsigned long long>(captures));
    std::puts("ALL M4-B TESTS PASS");
}
