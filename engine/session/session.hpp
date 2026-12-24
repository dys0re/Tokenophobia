#pragma once
#include "engine/bootstrap/bootstrap.hpp"
#include "clock/actuator/actuator.hpp"
#include "core/host/status.hpp"
#include <span>
#include <string>
#include <vector>

namespace tp::engine {
enum class SessionMode { StatelessWindow, PersistentTape };
struct StepTelemetry {
    std::uint64_t step_id{}, epoch{}, frame_id{};
    std::uint32_t tape_pos{};
    std::uint64_t decode_weight_sweeps{}, burst_proposals{}, burst_accepted_tokens{};
    double committed_tokens_per_weight_sweep{};
    double capture_preprocess_ms{}, vision_ms{}, prefill_ms{}, decode_ms{}, exec_ms{}, gpu_step_ms{}, total_step_ms{};
    std::vector<abi::TokenId> action_tokens;
    std::string action_wire;
    abi::ActionPacket action{};
    abi::ReceiptPhase receipt_phase{};
    abi::TransactionPhase transaction_phase{};
    abi::Transaction transaction{};
    bool reconciled_match=false, frame_evidence_fresh=false;
};
// One live Session per runtime; synchronous steps, no concurrent callers.
class Session {
public:
    explicit Session(EngineRuntime&,SessionMode = SessionMode::PersistentTape, bool suffix_burst = true);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    host::Status step_multimodal(std::span<const unsigned char> raw_bgrx_1280x720,
        std::span<const abi::TokenId> prompt_tokens,std::uint32_t image_pad_begin,
        clock::IActuator&,StepTelemetry&);
    host::Status step_recorded_replay(std::span<const abi::TokenId>,clock::IActuator&,StepTelemetry&);
    std::size_t receipt_count() const;
    abi::Epoch epoch() const;
private:
    EngineRuntime& runtime_;
    SessionMode mode_;
    bool suffix_burst_;
    std::uint64_t step_id_=0;
    std::uint64_t capture(std::span<const unsigned char>,bool preprocess,bool await_commit = false);
    void complete(StepTelemetry&,clock::IActuator&,const abi::MotorState&,bool aborted);
    void recover() noexcept;
};
}
