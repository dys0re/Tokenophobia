#include "cortex/gdn/gdn_telemetry.hpp"
#include "engine/bootstrap/runtime_internal.hpp"
#include "engine/session/serve_ipc.hpp"
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <thread>
#include <csignal>
#include <iomanip>
#include <sstream>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace tp::engine {
struct AsyncTailTestAccess {
    static const ActionHistory& committed(const Session& s) { return s.committed_action_; }
    static const ActionHistory& pending(const Session& s) { return s.pending_action_; }
    static const ActionHistory& anchor(const Session& s) { return s.anchor_action_; }
    static void invalidate_shadow_length(EngineRuntime& runtime) {
        ++runtime.impl_->tx.shadow_frontier().tape_pos;
    }
};
}

namespace {
using namespace tp;
using namespace tp::engine;
using detail::check;
using detail::require;
using ipc::Json;
using ipc::JsonParser;
using Phase = abi::TransactionPhase;
constexpr auto persistent = SessionMode::PersistentTape;
constexpr std::uint32_t tape_capacity = 32768;

class AllocationAudit {
public:
    AllocationAudit() {
        check(cudaMemGetInfo(&before_, &total_));
        tp_m1_audit_begin();
    }
    ~AllocationAudit() { if (active_) (void)tp_m1_audit_end(); }
    void finish(const char* label) {
        const auto calls = tp_m1_audit_end();
        active_ = false;
        std::size_t after{};
        check(cudaMemGetInfo(&after, &total_));
        std::cout << label << " post-SEAL allocations=" << calls
            << " VRAM delta bytes=" << std::int64_t(before_) - std::int64_t(after)
            << " free before=" << before_ << " free after=" << after << '\n';
        require(!calls && before_ == after, "post-SEAL allocation or VRAM drift");
    }
private:
    std::size_t before_{}, total_{};
    bool active_ = true;
};

double relative_error(double actual, double expected) {
    require(std::isfinite(actual), "nonfinite GDN telemetry");
    if (expected == 0.0) return actual == 0.0 ? 0.0 : 1.0;
    return std::abs((actual - expected) / expected);
}

void test_gpu_primitives() {
    // One full recurrent bank plus an unaligned slice and a scalar tail.
    const auto n = clock::FrontierBankGeometry{}.recurrent_bytes / sizeof(float) + 2;
    std::vector<float> curr(n), prev(n), scaled(n);
    double curr_sq{}, prev_sq{}, delta_sq{}, dot{}, max_abs{};
    for (std::size_t i = 0; i < n; ++i) {
        const auto c = double(int((i * 13) % 173) - 86) / 73.0;
        curr[i] = float(c);
        prev[i] = float(c * 0.7 + double(int((i * 17) % 31) - 15) / 19.0);
        const double a = curr[i], b = prev[i];
        curr_sq += a * a;
        prev_sq += b * b;
        delta_sq += (a - b) * (a - b);
        dot += a * b;
        max_abs = std::max(max_abs, std::abs(a));
    }
    detail::Buffer<float> device_curr, device_prev;
    detail::Buffer<cortex::gdn::GdnTelemetryAccumulator> acc;
    host::PinnedHostBuffer pinned;
    host::CudaStream stream;
    host::CudaEvent start, finish;
    device_curr.allocate(n);
    device_prev.allocate(n);
    device_curr.upload(curr.data(), n);
    device_prev.upload(prev.data(), n);
    check(cudaStreamSynchronize(nullptr));
    acc.allocate(1);
    check(pinned.allocate(sizeof(cortex::gdn::GdnTelemetryAccumulator)));
    check(stream.create());
    check(start.create(cudaEventDefault));
    check(finish.create(cudaEventDefault));
    auto* result = static_cast<cortex::gdn::GdnTelemetryAccumulator*>(pinned.data());
    auto queue = [&](const float* previous) {
        check(cortex::gdn::compute_gdn_telemetry_async(device_curr.p, previous, n, acc.p, result, stream.get()));
    };
    auto scale = [&](float* state, std::size_t count, float rho) {
        check(cortex::gdn::scale_gdn_state_async(state, count, rho, stream.get()));
    };
    queue(device_prev.p);
    queue(nullptr);
    scale(device_curr.p, n, 1.0f);
    check(cudaStreamSynchronize(stream.get()));

    AllocationAudit audit;
    constexpr int repeats = 30;
    check(cudaEventRecord(start.get(), stream.get()));
    for (int i = 0; i < repeats; ++i) queue(device_prev.p);
    check(cudaEventRecord(finish.get(), stream.get()));
    check(cudaEventSynchronize(finish.get()));
    float milliseconds{};
    check(cudaEventElapsedTime(&milliseconds, start.get(), finish.get()));
    const auto metrics = cortex::gdn::finalize_gdn_telemetry(*result, n, true);
    const auto norm = std::sqrt(curr_sq), prev_norm = std::sqrt(prev_sq), delta = std::sqrt(delta_sq);
    const auto max_error = std::max({
        relative_error(metrics.state_l2, norm), relative_error(metrics.state_rms, norm / std::sqrt(double(n))),
        relative_error(metrics.delta_l2, delta), relative_error(metrics.rel_delta, delta / (prev_norm + 1e-6)),
        relative_error(metrics.cosine, dot / (norm * prev_norm + 1e-6)), relative_error(metrics.max_abs, max_abs)});
    require(max_error < 1e-5, "GPU telemetry differs from CPU reference");
    require(!cortex::gdn::scale_gdn_state_async(device_curr.p, n, -0.1f, stream.get()) &&
        !cortex::gdn::scale_gdn_state_async(device_curr.p, n, 1.01f, stream.get()) &&
        !cortex::gdn::scale_gdn_state_async(device_curr.p, n, std::numeric_limits<float>::quiet_NaN(), stream.get()),
        "accepted out-of-range rho");
    scale(device_curr.p + 1, n - 2, 0.5f);
    queue(nullptr);
    check(cudaStreamSynchronize(stream.get()));
    const auto one_state = cortex::gdn::finalize_gdn_telemetry(*result, n, false);
    require(one_state.delta_l2 == 0 && one_state.rel_delta == 0 && one_state.cosine == 0,
        "single-state telemetry reported comparison metrics");
    check(cudaMemcpy(scaled.data(), device_curr.p, n * sizeof(float), cudaMemcpyDeviceToHost));
    for (std::size_t i = 0; i < n; ++i)
        require(relative_error(scaled[i], curr[i] * (i == 0 || i == n - 1 ? 1.0f : 0.5f)) < 1e-5,
            "scaled GDN element differs from CPU reference");
    scale(device_curr.p, n, 0.0f);
    queue(nullptr);
    check(cudaStreamSynchronize(stream.get()));
    require(cortex::gdn::finalize_gdn_telemetry(*result, n, false).state_l2 == 0.0, "GDN zeroing failed");
    auto measure_edge = [&](const float* c, const float* p, std::size_t count, bool has_prev) {
        check(cortex::gdn::compute_gdn_telemetry_async(c,p,count,acc.p,result,stream.get()));
        check(cudaStreamSynchronize(stream.get()));
        return cortex::gdn::finalize_gdn_telemetry(*result,count,has_prev);
    };
    const float one=1.0f, tiny=1e-30f;
    device_curr.upload(&one,1);
    device_prev.upload(&tiny,1);
    check(cudaStreamSynchronize(nullptr));
    const auto tiny_prev=measure_edge(device_curr.p,device_prev.p,1,true);
    require(tiny_prev.rel_delta>0 && tiny_prev.cosine>0 &&
        relative_error(tiny_prev.rel_delta,1.0/(double(tiny)+1e-6))<1e-5 &&
        relative_error(tiny_prev.cosine,double(tiny)/(double(tiny)+1e-6))<1e-5,
        "tiny previous GDN state underflowed");
    const std::array mixed_curr{one,tiny}, mixed_prev{one,0.0f};
    device_curr.upload(mixed_curr.data(),mixed_curr.size());
    device_prev.upload(mixed_prev.data(),mixed_prev.size());
    check(cudaStreamSynchronize(nullptr));
    const auto mixed=measure_edge(device_curr.p,device_prev.p,mixed_curr.size(),true);
    require(relative_error(mixed.delta_l2,1e-30)<1e-5,"mixed-magnitude GDN delta underflowed");

    // The last element shares a grid-stride lane with many unit entries.
    std::fill(curr.begin(),curr.end(),one);
    std::fill(prev.begin(),prev.end(),one);
    curr.back()=tiny;
    prev.back()=0.0f;
    device_curr.upload(curr.data(),n);
    device_prev.upload(prev.data(),n);
    check(cudaStreamSynchronize(nullptr));
    const auto mixed_stride=measure_edge(device_curr.p,device_prev.p,n,true);
    require(relative_error(mixed_stride.delta_l2,1e-30)<1e-5,"grid-stride GDN delta underflowed");

    const float nan=std::numeric_limits<float>::quiet_NaN();
    device_curr.upload(&nan,1);
    check(cudaStreamSynchronize(nullptr));
    require(!std::isfinite(measure_edge(device_curr.p,nullptr,1,false).state_l2),
        "nonfinite input produced a finite state norm");
    const auto empty=measure_edge(nullptr,nullptr,0,false);
    require(empty.state_l2==0 && empty.state_rms==0 && empty.delta_l2==0 && empty.rel_delta==0 &&
        empty.cosine==0 && empty.max_abs==0,"empty GDN telemetry did not clear scratch");
    audit.finish("GPU primitives");
    std::cout << "GPU reduction count=" << n << " mean_ms=" << milliseconds / repeats
        << " max_relative_error=" << max_error << '\n';
}

void test_anchor_storage() {
    const clock::FrontierBankGeometry geometry{16,16,16,16};
    std::array<unsigned char,192> memory{};
    const auto base=detail::addr(memory.data());
    const clock::FrontierBankStorage bank0{base,base+16,base+32,base+48};
    const clock::FrontierBankStorage bank1{base+64,base+80,base+96,base+112};
    clock::FrontierBankStorage anchor{base+128,base+144,base+160,base+176};
    clock::ShadowTransactionManager tx;
    check(tx.initialize(geometry,bank0,bank1,{}));
    require(tx.initialize_anchor(bank0).code()==host::StatusCode::kInvalidArgument,
        "anchor can overlap bank zero");
    auto overlapping=anchor;
    overlapping.router_state=bank1.last_hidden+8;
    require(tx.initialize_anchor(overlapping).code()==host::StatusCode::kInvalidArgument,
        "anchor can overlap part of bank one");
    check(tx.initialize_anchor(anchor));
}

void print_gdn(const char* label, const StepTelemetry& step) {
    std::cout << label << " state_l2=" << step.gdn_state_l2 << " state_rms=" << step.gdn_state_rms
        << " delta_l2=" << step.gdn_delta_l2 << " rel_delta=" << step.gdn_rel_delta
        << " cosine=" << step.gdn_cosine << " max_abs=" << step.gdn_max_abs << '\n';
}

void check_gdn(const StepTelemetry& step) {
    for (const auto value : {step.gdn_state_l2, step.gdn_state_rms, step.gdn_delta_l2,
            step.gdn_rel_delta, step.gdn_cosine, step.gdn_max_abs})
        require(std::isfinite(value), "nonfinite step GDN telemetry");
    require(step.gdn_state_l2 > 0.0 && step.gdn_state_rms > 0.0 &&
        step.gdn_delta_l2 > 0.0 && step.gdn_max_abs > 0.0, "missing step GDN telemetry");
}

bool same_bits(double a, double b) {
    return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b);
}

constexpr std::array<abi::TokenId, 8> delta_prompt{248046,198,248045,846,198,248046,248045,74455};

void test_session(const std::filesystem::path& model, const std::filesystem::path& fixtures,
    const std::filesystem::path& frame_file, std::span<const abi::TokenId> prompt) {
    const auto raw = read_binary<unsigned char>(frame_file);
    const FrameBytes frame(raw);
    const auto image = std::find(prompt.begin(), prompt.end(), 248056u);
    require(image != prompt.end(), "missing fixture image");
    const std::uint32_t begin = image - prompt.begin();
    EngineConfig config;
    config.model_dir = model;
    config.lexicon_path = fixtures / "motor.tplexicon";
    config.tape_capacity = tape_capacity;
    config.enable_thought_escape = true;
    EngineRuntime runtime(config);
    const auto& budget = runtime.telemetry();
    require(budget.sealed && budget.allocated_bytes <= budget.memory_plan_bytes, "invalid SEAL budget");
    std::cout << "Session free_bytes_at_seal=" << budget.free_bytes_at_seal
        << " allocated_bytes=" << budget.allocated_bytes << " memory_plan_bytes=" << budget.memory_plan_bytes << '\n';
    AllocationAudit audit;
    const auto history_matches=[](const ActionHistory& history,const StepTelemetry& step) {
        return history.valid && history.length==step.action_tokens.size() &&
            std::equal(step.action_tokens.begin(),step.action_tokens.end(),history.ids.begin());
    };
    {
        Session session(runtime);
        auto shadow = [&](StepTelemetry& out) {
            return session.step_serve_shadow(persistent, std::span(&frame, 1), prompt, std::span(&begin, 1),
                false, true, 16, out);
        };
        auto advance = [&](StepTelemetry& out) {
            return session.step_serve(persistent, {}, delta_prompt, {}, false, true, 3, out);
        };
        StepTelemetry first, retry, second, replay, scratch;
        abi::Transaction tx{};
        abi::Epoch epoch{};
        std::uint32_t tape{};
        double l2{};
        require(!session.rollback_anchor(epoch, tape) && !session.commit_shadow(tx, epoch, tape),
            "accepted a missing anchor or shadow");
        check(shadow(first));
        require(history_matches(AsyncTailTestAccess::pending(session),first) &&
            !AsyncTailTestAccess::committed(session).valid,"shadow step published action history early");
        check_gdn(first);
        require(first.vision_cache_hits == 0 && first.vision_cache_misses == 1 &&
            std::isfinite(first.capture_preprocess_ms) && first.capture_preprocess_ms > 0 &&
            std::isfinite(first.vision_ms) && first.vision_ms > 0, "missing cold persistent vision telemetry");
        require(first.pending_commit && first.transaction_phase == Phase::Verified &&
            first.epoch == 0 && first.tape_pos == 0, "shadow step changed the canonical cursor");
        require(first.gdn_delta_l2 == first.gdn_state_l2 && first.gdn_rel_delta == 0 && first.gdn_cosine == 0,
            "zero baseline telemetry mismatch");
        require(!advance(scratch) && !shadow(scratch) && !session.checkpoint_anchor(epoch, tape) &&
            !session.attenuate_gdn(0.5f, l2) && session.has_pending_shadow(), "pending shadow guard failed");
        check(session.abort_shadow(tx, epoch, tape));
        require(tx.transaction_id == first.transaction.transaction_id && tx.phase == Phase::Aborted &&
            epoch == 0 && tape == 0 && !session.has_pending_shadow(), "abort changed canonical state");
        require(!AsyncTailTestAccess::committed(session).valid &&
            !AsyncTailTestAccess::pending(session).valid,"aborted first action leaked into history");
        check(session.attenuate_gdn(1.0f, l2));
        require(l2 == 0.0, "abort published speculative recurrent state");
        check(shadow(retry));
        require(retry.vision_cache_hits == 1 && retry.vision_cache_misses == 0 &&
            retry.capture_preprocess_ms == 0 && std::isfinite(retry.vision_ms) && retry.vision_ms >= 0,
            "persistent cache hit after abort reported incorrect vision telemetry");
        require(first.token_ids == retry.token_ids && same_bits(first.action_start_logit, retry.action_start_logit) &&
            same_bits(first.thought_start_logit, retry.thought_start_logit), "abort/retry changed tokens or logits");
        check(session.commit_shadow(tx, epoch, tape));
        require(!session.has_pending_shadow() && tx.transaction_id == retry.transaction.transaction_id &&
            tx.phase == Phase::Committed && epoch == 1 && tape == prompt.size() + retry.token_ids.size(),
            "incorrect shadow commit position");
        require(history_matches(AsyncTailTestAccess::committed(session),retry) &&
            !AsyncTailTestAccess::pending(session).valid,"shadow commit did not publish action history");
        check(session.step_serve_shadow(persistent,{},delta_prompt,{},false,false,1,scratch));
        check(session.abort_shadow(tx,epoch,tape));
        require(history_matches(AsyncTailTestAccess::committed(session),retry),"abort replaced committed action");
        check(session.checkpoint_anchor(epoch, tape));
        require(history_matches(AsyncTailTestAccess::anchor(session),retry),"checkpoint lost action history");
        const auto anchor_epoch = epoch;
        const auto anchor_tape = tape;
        check(advance(second));
        require(!AsyncTailTestAccess::committed(session).valid,"incomplete synchronous action retained stale history");
        check_gdn(second);
        require(!second.pending_commit && second.epoch == anchor_epoch + 1 &&
            second.tape_pos == anchor_tape + delta_prompt.size() + second.token_ids.size() &&
            second.gdn_state_l2 != retry.gdn_state_l2, "second step did not advance state");
        const auto stateless=session.step_serve_shadow(SessionMode::StatelessWindow, {}, delta_prompt, {},
            false, false, 1, scratch);
        require(stateless.code()==host::StatusCode::kInvalidArgument && !session.has_pending_shadow() &&
            session.epoch()==second.epoch, "stateless shadow changed committed epoch");
        check(session.step_serve_shadow(persistent, {}, delta_prompt, {}, false, false, 1, scratch));
        require(scratch.epoch==second.epoch && scratch.tape_pos==second.tape_pos,
            "stateless shadow changed committed tape position");
        check(session.abort_shadow(tx,epoch,tape));
        check(session.rollback_anchor(epoch, tape));
        require(epoch == anchor_epoch && tape == anchor_tape, "anchor did not restore cursor");
        require(history_matches(AsyncTailTestAccess::committed(session),retry) &&
            !AsyncTailTestAccess::pending(session).valid,"rollback did not restore anchor action");
        check(advance(replay));
        require(second.token_ids == replay.token_ids && same_bits(second.gdn_state_l2, replay.gdn_state_l2),
            "anchor replay changed tokens or GDN state L2");
        check(session.attenuate_gdn(0.5f, l2));
        require(relative_error(l2, replay.gdn_state_l2 * 0.5) < 1e-5, "half attenuation changed relative magnitude");
        const auto half_l2 = l2;
        check(session.attenuate_gdn(0.0f, l2));
        require(l2 == 0.0, "zero attenuation left GDN state");
        print_gdn("Shadow step", first);
        print_gdn("Second step and anchor replay", replay);
        std::cout << "Attenuated state_l2 rho=0.5: " << half_l2 << " rho=0: " << l2 << '\n';

        check(session.step_serve_shadow(persistent, {}, delta_prompt, {}, false, false, 1, scratch));
        check(session.reset());
        require(!session.has_pending_shadow() && !session.abort_shadow(tx, epoch, tape) &&
            !session.rollback_anchor(epoch, tape), "reset retained a pending shadow or anchor");
        require(!AsyncTailTestAccess::committed(session).valid && !AsyncTailTestAccess::pending(session).valid &&
            !AsyncTailTestAccess::anchor(session).valid,"reset retained action history");
        check(shadow(scratch));
        require(scratch.vision_cache_hits == 0 && scratch.vision_cache_misses == 1,
            "reset retained the vision cache");
        check(session.abort_shadow(tx, epoch, tape));
        check(advance(scratch));
        require(scratch.tape_pos == delta_prompt.size() + scratch.token_ids.size(), "reset retained the tape cursor");
        check(session.reset());
        // Warm the vision cache for both timed paths without advancing the cursor.
        check(shadow(scratch));
        check(session.abort_shadow(tx,epoch,tape));
        check(session.checkpoint_anchor(epoch,tape));
        StepTelemetry synchronous, overlap;
        using Clock = std::chrono::steady_clock;
        auto elapsed_ms=[](Clock::time_point start) {
            return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        };
        auto start=Clock::now();
        check(session.step_serve_shadow(persistent,std::span(&frame,1),prompt,std::span(&begin,1),
            false,false,32,synchronous));
        check(session.commit_shadow(tx,epoch,tape));
        require(history_matches(AsyncTailTestAccess::committed(session),synchronous),
            "complete synchronous action missing from history");
        const auto sync_ms=elapsed_ms(start);
        check(session.rollback_anchor(epoch,tape));
        start=Clock::now();
        check(session.step_serve(persistent,std::span(&frame,1),prompt,std::span(&begin,1),
            false,false,32,overlap));
        const auto response_ms=elapsed_ms(start);
        require(history_matches(AsyncTailTestAccess::pending(session),overlap) &&
            !AsyncTailTestAccess::committed(session).valid,"async response published the action history early");
        require(synchronous.vision_cache_hits==1 && overlap.vision_cache_hits==1,
            "timing comparison requires identical vision cache hits");
        require(!synchronous.async_tail && overlap.async_tail && session.has_pending_async_tail() &&
            session.epoch()==overlap.epoch &&
            overlap.token_ids.size()>=2 && overlap.token_ids==synchronous.token_ids &&
            overlap.raw_text==synchronous.raw_text && overlap.decode_weight_sweeps==synchronous.decode_weight_sweeps,
            "async action differs from synchronous execution");
        start=Clock::now();
        check(session.launch_async_tail());
        const auto launch_ms=elapsed_ms(start);
        check(session.launch_async_tail());
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        start=Clock::now();
        check(session.checkpoint_anchor(epoch,tape));
        const auto checkpoint_ms=elapsed_ms(start);
        require(!session.has_pending_async_tail() && epoch==overlap.epoch && tape==overlap.tape_pos,
            "checkpoint did not publish async tail");
        require(history_matches(AsyncTailTestAccess::committed(session),overlap) &&
            history_matches(AsyncTailTestAccess::anchor(session),overlap) &&
            !AsyncTailTestAccess::pending(session).valid,"async drain did not publish action history");
        check(session.attenuate_gdn(1.0f,l2));
        require(same_bits(l2,synchronous.gdn_state_l2),"async tail changed committed GDN norm");
        std::cout<<"Async tail sync_ms="<<sync_ms<<" response_ms="<<response_ms
            <<" savings_ms="<<sync_ms-response_ms<<" launch_ms="<<launch_ms
            <<" checkpoint_after_50ms_ms="<<checkpoint_ms<<'\n';
        check(session.reset());
        check(session.step_serve(persistent,std::span(&frame,1),prompt,std::span(&begin,1),
            false,false,32,overlap));
        require(session.has_pending_async_tail(),"missing tail before next step");
        check(session.step_serve_shadow(persistent,{},delta_prompt,{},false,false,1,scratch));
        require(!session.has_pending_async_tail() && scratch.epoch==overlap.epoch &&
            scratch.tape_pos==overlap.tape_pos,"next step did not drain async tail");
        check(session.abort_shadow(tx,epoch,tape));
        check(session.step_serve(SessionMode::StatelessWindow,{},delta_prompt,{},false,false,1,scratch));
        require(history_matches(AsyncTailTestAccess::committed(session),overlap),
            "stateless step modified the persistent action history slot");
        check(session.reset());
        require(!AsyncTailTestAccess::committed(session).valid,"reset retained the completed action");
    }
    for (bool launch : {false,true}) {
        StepTelemetry acknowledged;
        {
            Session session(runtime);
            check(session.reset());
            check(session.step_serve(persistent,std::span(&frame,1),prompt,std::span(&begin,1),
                false,false,32,acknowledged));
            require(acknowledged.async_tail && session.has_pending_async_tail(),"missing tail before destruction");
            if (launch) check(session.launch_async_tail());
        }
        Session reopened(runtime);
        abi::Epoch epoch{};
        std::uint32_t tape{};
        check(reopened.checkpoint_anchor(epoch,tape));
        require(reopened.epoch()==acknowledged.epoch && epoch==acknowledged.epoch &&
            tape==acknowledged.tape_pos,"Session destruction lost the acknowledged transaction");
    }
    {
        Session session(runtime);
        check(session.reset());
        StepTelemetry acknowledged;
        check(session.step_serve(persistent,std::span(&frame,1),prompt,std::span(&begin,1),
            false,false,32,acknowledged));
        require(acknowledged.async_tail,"missing tail for destructor failure test");
        check(session.launch_async_tail());
        // Force the destructor's drain to fail its frontier length check.
        AsyncTailTestAccess::invalidate_shadow_length(runtime);
    }
    {
        Session reopened(runtime);
        abi::Epoch epoch{};
        std::uint32_t tape{};
        abi::Transaction tx{};
        StepTelemetry out;
        auto require_poisoned=[](const host::Status& status) {
            require(status.code()==host::StatusCode::kInvalidState &&
                status.message()=="session invalidated by failed async tail; reset required",
                "reconstructed Session lost runtime poison");
        };
        require_poisoned(reopened.checkpoint_anchor(epoch,tape));
        require_poisoned(reopened.step_serve(persistent,{},delta_prompt,{},false,false,1,out));
        require_poisoned(reopened.commit_shadow(tx,epoch,tape));
        require_poisoned(reopened.abort_shadow(tx,epoch,tape));
        check(reopened.reset());
        check(reopened.checkpoint_anchor(epoch,tape));
        require(tape==0,"reset did not clear the poisoned window");
    }
    audit.finish("Session");
}

class Server {
public:
    Server(const std::string& engine, const std::string& model, const std::string& lexicon) {
        int sockets[2];
        require(socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) == 0, "IPC socketpair failed");
        const auto capacity = std::to_string(tape_capacity);
        pid_ = fork();
        if (pid_ == 0) {
            close(sockets[0]);
            if (dup2(sockets[1], STDIN_FILENO) < 0 || dup2(sockets[1], STDOUT_FILENO) < 0) _exit(126);
            close(sockets[1]);
            execl(engine.c_str(), engine.c_str(), "--mode", "serve-ipc", "--model", model.c_str(),
                "--lexicon", lexicon.c_str(), "--enable-thought", "--tape-capacity", capacity.c_str(), nullptr);
            _exit(127);
        }
        close(sockets[1]);
        fd_ = sockets[0];
        if (pid_ < 0) {
            close(fd_);
            throw std::runtime_error("IPC fork failed");
        }
    }
    ~Server() {
        close(fd_);
        if (pid_ > 0) {
            kill(pid_, SIGKILL);
            while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
        }
    }
    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    Json read_json() const {
        std::string line;
        for (;;) {
            char c;
            const auto count = read(fd_, &c, 1);
            if (count < 0 && errno == EINTR) continue;
            require(count == 1, "IPC exited before a complete reply");
            if (c == '\n') return JsonParser(line).parse();
            line += c;
        }
    }
    Json request(std::string line, bool ok = true) const {
        line += '\n';
        std::string_view pending(line);
        while (!pending.empty()) {
            const auto count = send(fd_, pending.data(), pending.size(), MSG_NOSIGNAL);
            if (count < 0 && errno == EINTR) continue;
            require(count > 0, "IPC write failed");
            pending.remove_prefix(count);
        }
        auto reply = read_json();
        if (ipc::flag(reply, "ok", !ok) != ok) throw std::runtime_error("unexpected IPC reply for " + line +
            (ok ? reply.at("error").string() : "expected an error"));
        return reply;
    }
    void wait() {
        int status{};
        pid_t result;
        do { result = waitpid(pid_, &status, 0); } while (result < 0 && errno == EINTR);
        require(result == pid_, "IPC waitpid failed");
        pid_ = -1;
        require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "IPC subprocess failed its audit or exited abnormally");
        char extra;
        require(read(fd_, &extra, 1) == 0, "stray IPC output after quit");
    }
private:
    pid_t pid_ = -1;
    int fd_ = -1;
};

std::string step_request(std::string_view command, std::span<const abi::TokenId> prompt,
    const std::filesystem::path& frame = {}, std::size_t begin = 0, unsigned max_tokens = 3, bool burst = true) {
    std::ostringstream request;
    request << "{\"cmd\":" << ipc::quote(command) << ",\"max_tokens\":" << max_tokens
        << ",\"enable_burst\":" << std::boolalpha << burst << ",\"prompt_tokens\":[";
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        if (i) request << ',';
        request << prompt[i];
    }
    request << ']';
    if (!frame.empty()) request << ",\"frames\":[" << ipc::quote(frame.string()) << "],\"image_pad_begins\":[" << begin << ']';
    request << '}';
    return request.str();
}

double number(const Json& object, const char* key) {
    const auto& field = object.at(key);
    require(field.kind == Json::Number, "expected IPC numeric field");
    const auto value = std::stod(field.text);
    require(std::isfinite(value), "nonfinite IPC field");
    return value;
}

void test_ipc(const std::filesystem::path& engine, const std::filesystem::path& model,
    const std::filesystem::path& fixtures, const std::filesystem::path& frame, std::span<const abi::TokenId> prompt) {
    Server server(engine.string(), model.string(), (fixtures / "motor.tplexicon").string());
    const auto ready = server.read_json();
    require(ipc::flag(ready, "ready", false), "IPC readiness missing");
    std::cout << "IPC free_bytes_at_seal=" << ready.at("free_bytes_at_seal").uint() << std::endl;
    const auto begin = std::find(prompt.begin(), prompt.end(), 248056u) - prompt.begin();
    const auto shadow = step_request("step_shadow", prompt, frame, begin);
    const auto step = step_request("step", delta_prompt);
    const auto first = server.request(shadow);
    require(ipc::flag(first, "pending_commit", false) && !ipc::flag(first, "async_tail", true) &&
        first.at("tape_pos").uint() == 0 &&
        number(first, "gdn_state_l2") > 0 && number(first, "gdn_delta_l2") == number(first, "gdn_state_l2") &&
        number(first, "gdn_state_rms") > 0 && number(first, "gdn_max_abs") > 0 &&
        number(first, "gdn_rel_delta") == 0 && number(first, "gdn_cosine") == 0, "invalid IPC shadow telemetry");
    server.request(step, false);
    const auto aborted = server.request(R"({"cmd":"abort"})");
    require(aborted.at("transaction_id").uint() == first.at("transaction_id").uint() &&
        aborted.at("epoch").uint() == 0 && aborted.at("tape_pos").uint() == 0, "IPC abort advanced state");
    const auto retry = server.request(shadow);
    const auto committed = server.request(R"({"cmd":"commit"})");
    const auto tape = committed.at("tape_pos").uint();
    require(committed.at("transaction_id").uint() == retry.at("transaction_id").uint() &&
        committed.at("epoch").uint() == 1 && tape == prompt.size() + retry.at("completion_tokens").uint(),
        "IPC commit position mismatch");
    const auto anchor = server.request(R"({"cmd":"checkpoint_anchor"})");
    require(anchor.at("epoch").uint() == 1 && anchor.at("tape_pos").uint() == tape, "IPC anchor position mismatch");
    const auto second = server.request(step);
    require(!ipc::flag(second, "pending_commit", true) && second.at("tape_pos").uint() > tape &&
        second.at("transaction_id").uint() > committed.at("transaction_id").uint(), "invalid IPC committed step");
    server.request(R"({"cmd":"step_shadow","mode":"stateless","prompt_tokens":[198],"max_tokens":1})",false);
    const auto rolled = server.request(R"({"cmd":"rollback_anchor"})");
    require(rolled.at("epoch").uint() == 1 && rolled.at("tape_pos").uint() == tape, "IPC rollback position mismatch");
    for (const auto* request : {R"({"cmd":"attenuate_gdn","rho":1.00000001})",
            R"({"cmd":"attenuate_gdn","rho":"0.5"})", R"({"cmd":"attenuate_gdn","rho":true})",
            R"({"cmd":"attenuate_gdn","rho":1.5})", R"({"cmd":"attenuate_gdn","rho":-0.1})"})
        server.request(request,false);
    const auto attenuated = server.request(R"({"cmd":"attenuate_gdn","rho":5e-1})");
    require(number(attenuated, "rho") == 0.5 &&
        relative_error(number(attenuated, "gdn_state_l2"), number(retry, "gdn_state_l2") * 0.5) < 1e-5,
        "IPC half attenuation mismatch");
    require(number(server.request(R"({"cmd":"attenuate_gdn","rho":0})"), "gdn_state_l2") == 0.0,
        "IPC zero attenuation mismatch");
    server.request(R"({"cmd":"reset"})");
    const auto final_action=server.request(step_request("step",prompt,frame,begin,32,false));
    require(ipc::flag(final_action,"async_tail",false) &&
        final_action.at("completion_tokens").uint()>=2 && final_action.at("completion_tokens").uint()<32,
        "expected complete IPC action before quit");
    server.request(R"({"cmd":"quit"})");
    server.wait();
}
}

int main(int argc, char** argv) {
    try {
        require(argc == 5, "expected engine, checkpoint, fixture directory, and frame");
        require(std::getenv("TP_REQUIRE_M1_AUDIT") != nullptr, "M10 requires TP_REQUIRE_M1_AUDIT");
        const std::filesystem::path model = argv[2], fixtures = argv[3], frame = argv[4];
        const auto prompt = read_binary<abi::TokenId>(fixtures / "multimodal_prompt.u32");
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        audit_positive_control();
        test_gpu_primitives();
        test_anchor_storage();
        test_session(model, fixtures, frame, prompt);
        test_ipc(argv[1], model, fixtures, frame, prompt);
        std::cout << "PASS: GPU telemetry, transactional state, anchor replay, attenuation, and audited IPC\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
