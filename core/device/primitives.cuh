#pragma once
#include "core/device/numeric.cuh"
namespace tp::device {
// All lanes named in mask must participate. Partial warps are contiguous low lanes.
__device__ inline float warp_reduce_sum(float x, unsigned mask = kFullWarpMask) {
    unsigned lane = threadIdx.x & 31;
    for (unsigned d=16; d; d>>=1) { float y=__shfl_down_sync(mask,x,d); if (lane+d<32 && (mask & (1u<<(lane+d)))) x+=y; }
    return x;
}
__device__ inline float warp_reduce_max(float x, unsigned mask = kFullWarpMask) {
    unsigned lane = threadIdx.x & 31;
    for (unsigned d=16; d; d>>=1) { float y=__shfl_down_sync(mask,x,d); if (lane+d<32 && (mask & (1u<<(lane+d)))) x=fmaxf(x,y); }
    return x;
}
// One-dimensional blocks, 1..1024 threads; result is broadcast to every thread.
__device__ inline float block_reduce_sum(float x) {
    __shared__ float partials[32];
    unsigned lane=threadIdx.x&31, warp=threadIdx.x>>5;
    x=warp_reduce_sum(x,__activemask());
    if (!lane) partials[warp]=x;
    __syncthreads();
    if (!warp) {
        float value=threadIdx.x < (blockDim.x+31)/32 ? partials[lane] : 0.0f;
        value=warp_reduce_sum(value,__activemask());
        if (!lane) partials[0]=value;
    }
    __syncthreads();
    return partials[0];
}
}
