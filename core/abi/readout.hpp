#pragma once
#include "core/abi/scalar.hpp"

namespace tp::abi {
enum class ReadoutKind : std::uint32_t { CompactLexicon=1, DecisionProbe=2, DirectMotor=3, FullVocabulary=4 };
enum class ScoreSemantics : std::uint32_t { RawLogits, RestrictedProbability, FullVocabularyProbability, PairwiseLogOdds, Regression, StructuredAction };
struct alignas(16) ReadoutDescriptor {
    DeviceAddr weights, bias, token_ids, legal_mask, auxiliary, output;
    std::uint32_t hidden_dim, output_dim, row_stride, output_stride;
    ReadoutKind kind;
    ScoreSemantics semantics;
    DType weight_dtype, output_dtype;
    std::uint32_t flags;
};
struct alignas(16) DecisionResult {
    std::uint32_t action_class, flags;
    float confidence, margin, cursor_dx, cursor_dy, urgency, uncertainty;
};
static_assert(sizeof(ReadoutDescriptor) == 80 && std::is_trivially_copyable_v<ReadoutDescriptor>);
static_assert(sizeof(DecisionResult) == 32 && std::is_trivially_copyable_v<DecisionResult>);
}
