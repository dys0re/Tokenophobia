#pragma once
#include "engine/bootstrap/bootstrap.hpp"
#include "core/host/handles.hpp"
#include "cortex/trunk/cortex_trunk.hpp"
#include "cortex/trunk/embedding.hpp"
#include "retina/preprocess/frame_preprocess.hpp"
#include "retina/merger/spatial_merger.hpp"
#include "retina/ring/frame_ring.hpp"
#include "motor/readout/readout_head.hpp"
#include "motor/codec/action_codec.hpp"
#include "motor/burst/suffix_burst.hpp"
#include "clock/schedule/pipeline_scheduler.hpp"
#include "clock/transaction/shadow_tx.hpp"
#include "cortex/gdn/gdn_telemetry.hpp"
#include "clock/receipt/receipt_manager.hpp"
#include <array>
#include <chrono>
#include <stdexcept>

namespace tp::engine::detail {
inline void check(const host::Status& s) { if (!s) throw std::runtime_error(s.message()); }
inline void check(cudaError_t e) { check(host::Status::cuda(e,"engine CUDA")); }
inline void require(bool b,const char* msg) { if (!b) throw std::runtime_error(msg); }
inline abi::DeviceAddr addr(const void* p) { return reinterpret_cast<abi::DeviceAddr>(p); }
using Time = std::chrono::steady_clock;
inline double elapsed(Time::time_point t) { return std::chrono::duration<double,std::milli>(Time::now()-t).count(); }
template<class T> struct Buffer {
    host::DeviceBuffer storage;
    T* p{};
    void allocate(std::size_t n) { check(storage.allocate(n*sizeof(T))); p=static_cast<T*>(storage.data()); }
    void upload(const T* v,std::size_t n) { require(n*sizeof(T)<=storage.size(),"upload capacity"); check(cudaMemcpy(p,v,n*sizeof(T),cudaMemcpyHostToDevice)); }
};
}
namespace tp::engine {
struct EngineRuntime::Impl {
    EngineConfig config;
    RuntimeTelemetry telemetry;
    bool session_active=false, recorded_state=false;
    bool tail_poisoned=false;
    cortex::trunk::CheckpointLoader checkpoint;
    retina::VitLoader visual_weights;
    motor::MotorLexicon lexicon;
    retina::ShmTransport shm;
    retina::FrameRing ring;
    retina::VitGrid grid;
    detail::Buffer<unsigned char> keys, values, pixels;
    detail::Buffer<__half> key_scales,value_scales;
    detail::Buffer<unsigned char> bank_memory[2], anchor_bank, burst_bank;
    clock::PipelineScheduler pipeline;
    host::CudaEvent stages[3];
    static constexpr std::size_t max_frames=5;
    static constexpr std::size_t visual_embedding_elements=880*4096;
    static constexpr std::size_t frame_bytes=1280*720*4;
    host::CudaEvent frame_stages[max_frames][3];
    struct VisionCacheSlot {
        std::uint64_t hash{}, last_used{};
        bool valid=false;
    };
    std::array<VisionCacheSlot,max_frames> vision_cache{};
    std::uint64_t vision_cache_clock{};
    detail::Buffer<__nv_bfloat16> vision_cache_embeddings;
    std::vector<unsigned char> vision_cache_frames;
    // Boot warmup queues 1+...+8 rows. Decode recycles staging after each readout.
    static constexpr std::size_t staging_rows=36;
    static_assert(staging_rows >= motor::kMaxBurstBucket * (motor::kMaxBurstBucket + 1) / 2);
    host::PinnedHostBuffer staging;
    std::size_t staged{};
    std::size_t pipeline_slot{};
    bool pipeline_pending=false;
    std::vector<bool> pipeline_used;
    std::unique_ptr<motor::IProposalSource> proposal;
    motor::BurstVerifier verifier;
    clock::FrontierBankGeometry geometry;
    clock::FrontierBankStorage banks[2]{}, anchor_storage{};
    bool anchor_recorded_state = false;
    detail::Buffer<cortex::gdn::GdnTelemetryAccumulator> gdn_telemetry_dev;
    host::PinnedHostBuffer gdn_telemetry_host;
    std::size_t gdn_state_size() const { return geometry.recurrent_bytes / sizeof(float); }
    host::Status measure_gdn(const abi::FrontierView& curr, const abi::FrontierView* prev);
    cortex::gdn::GdnTelemetryMetrics gdn_metrics(bool has_prev) const;
    detail::Buffer<__nv_bfloat16> patches, visual_hidden, visual_embedding, embedding, output;
    detail::Buffer<std::uint32_t> ids,mask;
    detail::Buffer<std::int32_t> positions[3];
    detail::Buffer<motor::HeadResult> result;
    cortex::trunk::CortexTrunk trunk;
    retina::VitEncoder vit;
    retina::SpatialMerger merger;
    motor::CompactLexiconReadout head;
    host::PinnedHostBuffer full_head_weights;
    motor::FullVocabularyReadout full_head;
    detail::Buffer<float> compact_logits, full_logits;
    std::vector<std::string> token_bytes;
    clock::ShadowTransactionManager tx;
    clock::ReceiptManager receipts{64,1};
    abi::TapeView tape{};
    std::vector<std::int32_t> host_positions;
    std::vector<unsigned char> recorded_frame;
    void reset_window();
    void forward_token(abi::TokenId);
    void forward_tokens(std::span<const abi::TokenId>, abi::FrontierView&);
    void finish_pipeline();
    ~Impl() { cudaDeviceSynchronize(); }
};
}
