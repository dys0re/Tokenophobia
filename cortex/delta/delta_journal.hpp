#pragma once
#include "core/abi/transaction.hpp"
#include <cuda_runtime.h>
#include <cstddef>

namespace tp::cortex::delta {
inline constexpr unsigned kGdnLayers=24, kGdnHeads=32, kGdnHeadDim=128;
inline constexpr unsigned kFullAttnLayers=8, kQHeads=16, kKvHeads=4, kAttnHeadDim=256;
inline constexpr unsigned kRootNode=tp::abi::kRootNode;
inline constexpr std::size_t kHeadRows=kGdnLayers*kGdnHeads;
inline constexpr std::size_t kVectorFloats=kHeadRows*kGdnHeadDim;
inline constexpr std::size_t kStateFloats=kVectorFloats*kGdnHeadDim;
inline constexpr std::size_t kPrimaryBytes=kHeadRows*(2*kGdnHeadDim+1)*sizeof(float);
static_assert(kPrimaryBytes==789504 && sizeof(tp::abi::DeltaNode)==48 && sizeof(tp::abi::DeltaJournalView)==80);
// Slots are node-major; primary arrays are [node][layer][head][dimension].
// Canonical state is [layer][head][key][value], matching the repository GDN.
struct DeltaJournalLayout {
    std::size_t nodes, alpha, update_u, update_k, conv_input, branch_kv, bytes;
    unsigned capacity, max_depth, conv_channels, kv_element_bytes;
    explicit DeltaJournalLayout(unsigned capacity_=64, unsigned max_depth_=8,
                                unsigned conv_channels_=24*8192, unsigned kv_element_bytes_=4);
    // backing must be device memory aligned to 256 bytes, of at least bytes size.
    tp::abi::DeltaJournalView bind(void* backing, unsigned generation=0) const;
};
struct GdnStep { const float *k, *q, *v, *alpha, *beta; };
// Inputs/output always have full [24][32] strides, including single-layer calls.
// Parent payload and metadata must be complete on this stream before launching.
// update_metadata=false requires caller-provided valid node metadata/slots.
cudaError_t apply2(const float* root, tp::abi::DeltaJournalView journal, unsigned parent,
                   unsigned node, GdnStep input, float* output, cudaStream_t stream=nullptr,
                   bool update_metadata=true);
cudaError_t apply2_layer(const float* root, tp::abi::DeltaJournalView journal, unsigned parent,
                         unsigned node, GdnStep input, float* output, unsigned layer,
                         cudaStream_t stream=nullptr, bool update_metadata=true);
cudaError_t commit_delta(float* root, tp::abi::DeltaJournalView journal, unsigned leaf,
                         cudaStream_t stream=nullptr);
cudaError_t commit_delta_layer(float* root, tp::abi::DeltaJournalView journal, unsigned leaf,
                               unsigned layer, cudaStream_t stream=nullptr);
// Invalidates the entire generation, not individual siblings. Do not reuse slots
// until all readers of the old generation have completed. No canonical writes.
__host__ __device__ inline void logical_rollback(tp::abi::DeltaJournalView& view, unsigned& cursor) {
    cursor=0; ++view.generation;
}
cudaError_t logical_rollback_device(tp::abi::DeltaJournalView* view, unsigned* cursor,
                                   cudaStream_t stream=nullptr);
}
