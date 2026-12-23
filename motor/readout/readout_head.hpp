#pragma once
#include "motor/readout/compact_head.hpp"
#include "motor/lexicon/lexicon.hpp"
#include <memory>

namespace tp::motor {
class IReadoutHead {
public:
    virtual ~IReadoutHead() = default;
    virtual abi::ReadoutKind kind() const = 0;
    virtual abi::ReadoutDescriptor descriptor() const = 0;
    virtual std::size_t gpu_scratch_bytes() const = 0;
    virtual host::Status execute(const __nv_bfloat16* hidden,int m,const std::uint32_t* legal_mask_dev,
                                HeadResult* output_dev,float* optional_logits_dev,cudaStream_t stream) = 0;
};
// Initialize before use/capture. Calls share workspace: use one caller stream,
// or synchronize completion before switching caller streams. No concurrent use.
class CompactLexiconReadout final : public IReadoutHead {
public:
    CompactLexiconReadout();
    ~CompactLexiconReadout() override;
    CompactLexiconReadout(const CompactLexiconReadout&) = delete;
    CompactLexiconReadout& operator=(const CompactLexiconReadout&) = delete;
    host::Status initialize(const MotorLexicon&,int max_m=4,void* caller_workspace=nullptr,std::size_t workspace_bytes=0);
    abi::ReadoutKind kind() const override { return abi::ReadoutKind::CompactLexicon; }
    abi::ReadoutDescriptor descriptor() const override;
    std::size_t gpu_scratch_bytes() const override;
    host::Status execute(const __nv_bfloat16*,int,const std::uint32_t*,HeadResult*,float*,cudaStream_t) override;
private:
    struct Impl; std::unique_ptr<Impl> impl_;
};
class FullVocabularyReadout final : public IReadoutHead {
public:
    static constexpr int chunk_rows=3880;
    FullVocabularyReadout();
    ~FullVocabularyReadout() override;
    FullVocabularyReadout(const FullVocabularyReadout&) = delete;
    FullVocabularyReadout& operator=(const FullVocabularyReadout&) = delete;
    // source is host BF16 [248320,4096]. If caller_pinned is true its lifetime
    // must extend through destruction. Otherwise CompactOnly owns a pinned copy.
    host::Status initialize(const MotorLexicon&,const __nv_bfloat16* source,abi::ResidencyPolicy,
                            int max_m=4,bool caller_pinned=false);
    void set_compact_restricted(bool enabled);
    abi::ReadoutKind kind() const override { return abi::ReadoutKind::FullVocabulary; }
    abi::ReadoutDescriptor descriptor() const override;
    // Includes all owned device allocations except resident weights. CompactOnly
    // includes both staging buffers, chunk logits, IDs and GEMM workspace.
    std::size_t gpu_scratch_bytes() const override;
    // Optional logits are raw [m,248320], including non-selected entries.
    // A non-null compact mask requires set_compact_restricted(true).
    host::Status execute(const __nv_bfloat16*,int,const std::uint32_t*,HeadResult*,float*,cudaStream_t) override;
private:
    struct Impl; std::unique_ptr<Impl> impl_;
};
}
