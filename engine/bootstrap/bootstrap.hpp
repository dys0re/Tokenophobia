#pragma once
#include "arena/layout/memory_plan.hpp"
#include <filesystem>
#include <memory>
#include <optional>

namespace tp::engine {
enum class BurstPolicy { ActionAware, LegacySuffix };

struct EngineConfig {
    std::filesystem::path model_dir, lexicon_path, tokenizer_path;
    std::uint32_t max_prompt_tokens = 1024, tape_capacity = 0;
    std::optional<abi::ResidencyPolicy> residency_override;
    std::uint64_t headroom_bytes = 0;
    bool enable_vision = true;
    bool enable_suffix_burst = true;
    // Explicit control-plane-only replay; never substitutes for model inference.
    bool recorded_replay_only = false;
    bool enable_thought_escape = false;
    BurstPolicy burst_policy = BurstPolicy::ActionAware;
};
struct RuntimeTelemetry {
    abi::DeviceSpec device{};
    abi::TargetProfile profile{};
    std::uint64_t memory_plan_bytes{}, visual_weight_bytes{}, language_weight_bytes{},
        lexicon_weight_bytes{}, tape_bytes{}, frontier_bytes{}, scratch_bytes{},
        allocated_bytes{}, free_bytes_before_full_head{}, free_bytes_at_seal{}, shm_bytes{};
    bool sealed = false, recorded_replay_only = false;
    bool full_head_resident = false;
};
class Session;
// Single host owner. Sessions borrow this runtime and must not outlive it.
class EngineRuntime {
public:
    explicit EngineRuntime(const EngineConfig&);
    ~EngineRuntime();
    EngineRuntime(const EngineRuntime&) = delete;
    EngineRuntime& operator=(const EngineRuntime&) = delete;
    const RuntimeTelemetry& telemetry() const;
    static RuntimeTelemetry inspect(const EngineConfig& = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class Session;
    friend struct AsyncTailTestAccess;
};
}
