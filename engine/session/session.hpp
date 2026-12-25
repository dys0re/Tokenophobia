#pragma once
#include "engine/bootstrap/bootstrap.hpp"
#include "clock/actuator/actuator.hpp"
#include "core/host/status.hpp"
#include <array>
#include <exception>
#include <span>
#include <string>
#include <vector>

namespace tp::engine {
enum class SessionMode { StatelessWindow, PersistentTape };
using FrameBytes = std::span<const unsigned char>;
struct StepTelemetry {
    std::uint64_t step_id{}, epoch{}, frame_id{};
    std::uint32_t tape_pos{};
    std::uint64_t decode_weight_sweeps{}, burst_proposals{}, burst_accepted_tokens{};
    std::uint64_t burst_correction_overrides{};
    std::uint64_t burst_prechecks{}, burst_precheck_rejects{}, burst_cost_skips{};
    std::uint64_t burst_previous_action_proposals{};
    std::uint64_t burst_full_accepts{}, burst_partial_accepts{}, burst_j1_rejects{}, burst_replay_sweeps{};
    std::uint32_t vision_cache_hits{}, vision_cache_misses{};
    double action_start_logit{0.0}, thought_start_logit{0.0}, margin_action_minus_thought{0.0};
    double committed_tokens_per_weight_sweep{};
    double capture_preprocess_ms{}, vision_ms{}, prefill_ms{}, decode_ms{}, exec_ms{}, gpu_step_ms{}, total_step_ms{};
    std::vector<abi::TokenId> action_tokens, token_ids;
    std::string raw_text;
    bool thought_escape=false;
    std::string action_wire;
    abi::ActionPacket action{};
    abi::ReceiptPhase receipt_phase{};
    abi::TransactionPhase transaction_phase{};
    abi::Transaction transaction{};
    bool reconciled_match=false, frame_evidence_fresh=false;
    double gdn_state_l2{0.0}, gdn_state_rms{0.0}, gdn_delta_l2{0.0}, gdn_rel_delta{0.0}, gdn_cosine{0.0}, gdn_max_abs{0.0};
    bool pending_commit = false;
    bool async_tail = false;
};
struct ActionHistory {
    std::array<abi::TokenId,128> ids{};
    std::uint32_t length{0};
    bool valid{false};
};
// One live Session per runtime, no concurrent callers.
class Session {
public:
    explicit Session(EngineRuntime&,SessionMode = SessionMode::PersistentTape, bool suffix_burst = true);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    host::Status step_multimodal(std::span<const unsigned char> raw_bgrx_1280x720,
        std::span<const abi::TokenId> prompt_tokens,std::uint32_t image_pad_begin,
        clock::IActuator&,StepTelemetry&);
    host::Status reset();
    // Launch after publishing the response. Draining also launches an armed tail.
    host::Status launch_async_tail();
    host::Status drain_async_tail();
    bool has_pending_async_tail() const { return pending_async_tail_; }
    host::Status step_serve(SessionMode, std::span<const FrameBytes> frames,
        std::span<const abi::TokenId> prompt_tokens, std::span<const std::uint32_t> image_pad_begins,
        bool allow_thought_escape, bool enable_burst, std::uint32_t max_tokens, StepTelemetry&);
    host::Status step_serve_shadow(SessionMode, std::span<const FrameBytes> frames,
        std::span<const abi::TokenId> prompt_tokens, std::span<const std::uint32_t> image_pad_begins,
        bool allow_thought_escape, bool enable_burst, std::uint32_t max_tokens, StepTelemetry&);
    host::Status commit_shadow(abi::Transaction&, abi::Epoch&, std::uint32_t& tape_pos);
    host::Status abort_shadow(abi::Transaction&, abi::Epoch&, std::uint32_t& tape_pos);
    host::Status checkpoint_anchor(abi::Epoch&, std::uint32_t& tape_pos);
    host::Status rollback_anchor(abi::Epoch&, std::uint32_t& tape_pos);
    host::Status attenuate_gdn(float rho, double& gdn_state_l2);
    bool has_pending_shadow() const { return pending_shadow_commit_; }
    host::Status step_recorded_replay(std::span<const abi::TokenId>,clock::IActuator&,StepTelemetry&);
    std::size_t receipt_count() const;
    abi::Epoch epoch() const;
private:
    EngineRuntime& runtime_;
    SessionMode mode_;
    bool suffix_burst_;
    ActionHistory committed_action_, pending_action_, anchor_action_;
    bool action_history_current_=false; // A stateless window replaces the frontier without touching the history slot.
    void publish_action(const ActionHistory&);
    friend struct AsyncTailTestAccess;
    std::uint64_t step_id_=0;
    bool pending_shadow_commit_=false;
    std::uint32_t pending_shadow_len_=0;
    bool pending_async_tail_=false;
    abi::TokenId pending_tail_token_=0;
    std::uint32_t pending_tail_len_=0;
    bool pending_tail_launched_=false;
    host::Status check_tail_health() const;
    host::Status fail_async_tail(const std::exception&);
    void clear_async_tail();
    host::Status finish_shadow(bool commit, abi::Transaction&, abi::Epoch&, std::uint32_t&);
    void canonical_position(abi::Epoch&, std::uint32_t&) const;
    std::uint64_t capture(std::span<const unsigned char>,bool preprocess,bool await_commit = false);
    void complete(StepTelemetry&,clock::IActuator&,const abi::MotorState&,bool aborted);
    void recover() noexcept;
    host::Status step_inference(SessionMode, std::span<const FrameBytes>, std::span<const abi::TokenId>,
        std::span<const std::uint32_t>, bool allow_thought_escape, bool enable_burst, std::uint32_t max_tokens,
        clock::IActuator*, StepTelemetry&, bool commit_on_finish = true);
};
}
