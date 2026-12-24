#pragma once
#include "retina/vit/vit_encoder.hpp"
#include "core/abi/frame.hpp"
namespace tp::retina {
// Dense raster positions, int32 device arrays; origin is supplied explicitly.
// Serialize calls on one stream. The position arrays and device plan are
// workspace views and are updated on each forward.
class SpatialMerger {
public:
    SpatialMerger(); ~SpatialMerger();
    SpatialMerger(const SpatialMerger&)=delete;
    SpatialMerger& operator=(const SpatialMerger&)=delete;
    void initialize(const VitWeights&);
    host::Status forward(const Bf16* hidden,Bf16* output,abi::VisualTokenPlan& visual,
                         abi::PositionPlan& positions,std::uint64_t frame_id=0,
                         std::int32_t position_origin=0,cudaStream_t stream=nullptr);
    std::size_t workspace_bytes() const;
private:
    struct Impl; std::unique_ptr<Impl> impl_;
};
}
