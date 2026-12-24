#include "islands/motor_island/motor_verify_island.hpp"
#include "core/device/primitives.cuh"
#include <math_constants.h>

namespace tp::islands {
namespace {
using motor::HeadResult;
__device__ HeadResult empty() { return {abi::kInvalidToken,abi::kInvalidToken,-CUDART_INF_F}; }
__device__ HeadResult better(HeadResult a,HeadResult b) {
    return b.best_logit>a.best_logit || (b.best_logit==a.best_logit && b.best_compact_idx<a.best_compact_idx)?b:a;
}
template<int V,int P> __global__ void verify_kernel(MotorVerifyIsland x) {
    __shared__ __nv_bfloat16 normalized[P*4096];
    __shared__ HeadResult local[P*V], final_heads[8];
    __shared__ bool last;
    auto* counter=static_cast<unsigned*>(x.workspace);
    auto* scratch=reinterpret_cast<HeadResult*>(counter+4);
    const int t=threadIdx.x,lane=t%32,warp=t/32,v=int(blockIdx.x)*V+warp;
    for(unsigned base=0;base<x.valid_len;base+=P) {
        unsigned count=min(unsigned(P),x.valid_len-base);
        for(unsigned r=0;r<count;++r) {
            unsigned row=base+r;
            const auto* input=row?x.draft_hidden+(row-1)*4096:x.last_hidden;
            float sum=0;
            for(int d=t;d<4096;d+=256) { float a=__bfloat162float(input[d]); sum+=a*a; }
            float inv=rsqrtf(device::block_reduce_sum(sum)/4096+1e-6f);
            for(int d=t;d<4096;d+=256)
                normalized[r*4096+d]=__float2bfloat16_rn(__bfloat162float(input[d])*inv*(1.f+__bfloat162float(x.norm_weight[d])));
            __syncthreads();
        }
        if(warp<V) {
            float sums[P]{};
            bool legal[P]{};
            for(unsigned r=0;r<count;++r) legal[r]=(x.legal_masks[(base+r)*16+v/32]>>(v%32))&1;
            bool any=false; for(unsigned r=0;r<count;++r) any|=legal[r];
            if(any) for(int d=lane*2;d<4096;d+=64) {
                float2 w=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x.head.weights+v*4096+d));
#pragma unroll
                for(int r=0;r<P;++r) if(unsigned(r)<count && legal[r]) {
                    float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normalized+r*4096+d));
                    sums[r]=fmaf(a.x,w.x,sums[r]); sums[r]=fmaf(a.y,w.y,sums[r]);
                }
            }
            for(unsigned r=0;r<count;++r) {
                for(int offset=16;offset;offset/=2) sums[r]+=__shfl_down_sync(0xffffffff,sums[r],offset);
                if(lane==0) {
                    HeadResult best=empty();
                    if(legal[r] && !isnan(sums[r])) best={unsigned(v),x.head.token_ids?x.head.token_ids[v]:unsigned(v),sums[r]};
                    local[r*V+warp]=best;
                    if(x.logits_out) x.logits_out[(base+r)*512+v]=best.best_logit;
                }
            }
        }
        __syncthreads();
        if(unsigned(t)<count) {
            HeadResult best=empty();
            for(int j=0;j<V;++j) best=better(best,local[t*V+j]);
            scratch[(base+t)*gridDim.x+blockIdx.x]=best;
        }
        __syncthreads();
    }
    // Publish tile results before the ticket. Last-block protocol never spins,
    // so it does not require cooperative occupancy or a grid-wide barrier.
    __threadfence();
    if(t==0) last=atomicInc(counter,gridDim.x-1)==gridDim.x-1;
    __syncthreads();
    if(last) {
        // One warp per position, parallel across vocabulary tiles. Keeping the
        // final reduction serial would erase fusion's gain on early rejection.
        if(unsigned(warp)<x.valid_len) {
            HeadResult best=empty();
            const volatile HeadResult* published=scratch;
            for(unsigned j=lane;j<gridDim.x;j+=32) {
                const volatile auto& p=published[warp*gridDim.x+j];
                best=better(best,{p.best_compact_idx,p.token_id,p.best_logit});
            }
            for(int offset=16;offset;offset/=2) {
                HeadResult other{__shfl_down_sync(0xffffffff,best.best_compact_idx,offset),
                    __shfl_down_sync(0xffffffff,best.token_id,offset),
                    __shfl_down_sync(0xffffffff,best.best_logit,offset)};
                best=better(best,other);
            }
            if(lane==0) {
                final_heads[warp]=best;
                if(x.heads_out) x.heads_out[warp]=best;
            }
        }
        __syncthreads();
        if(t==0) {
            motor::BurstVerifyResult result{0,abi::kInvalidToken,-CUDART_INF_F,x.valid_len,x.bucket_capacity};
            for(unsigned row=0;row<x.valid_len;++row) {
                HeadResult best=final_heads[row];
                if(best.best_compact_idx==abi::kInvalidToken || best.token_id!=x.candidates[row]) {
                    result.next_token=best.token_id; result.next_logit=best.best_logit; break;
                }
                ++result.accepted_len;
            }
            *x.verify_out=result;
            // atomicInc already wrapped the ticket to zero. No replay memset.
        }
    }
}
bool valid(MotorIslandTileConfig c) { return (c.vocab_rows==4 || c.vocab_rows==8) &&
    (c.rows_per_pass==1 || c.rows_per_pass==2 || c.rows_per_pass==4); }
}
MotorIslandTileConfig select_motor_island_tile(const abi::DeviceSpec& s) {
    unsigned budget=s.max_smem_per_block/(s.sm_count<32?2u:1u);
    return {s.sm_count>64?4:8,budget>=33792?4:(budget>=17408?2:1)};
}
std::size_t motor_island_workspace_bytes(MotorIslandTileConfig c) {
    return valid(c)?16+8ull*(512/c.vocab_rows)*sizeof(HeadResult):0;
}
host::Status motor_verify_island(const MotorVerifyIsland& x,MotorIslandTileConfig c,cudaStream_t stream) {
    if(!valid(c) || !x.last_hidden || (x.valid_len>1 && !x.draft_hidden) || !x.norm_weight ||
       !x.head.weights || x.head.vocab!=512 || x.head.hidden!=4096 || !x.candidates || !x.legal_masks ||
       !x.verify_out || !x.workspace || (reinterpret_cast<std::uintptr_t>(x.workspace)&15) ||
       (reinterpret_cast<std::uintptr_t>(x.head.weights)&3) ||
       (reinterpret_cast<std::uintptr_t>(x.last_hidden)&3) || (reinterpret_cast<std::uintptr_t>(x.draft_hidden)&3) ||
       x.valid_len<1 || x.valid_len>x.bucket_capacity ||
       (x.bucket_capacity!=1 && x.bucket_capacity!=2 && x.bucket_capacity!=4 && x.bucket_capacity!=8) ||
       x.workspace_bytes<motor_island_workspace_bytes(c))
        return {host::StatusCode::kInvalidArgument,"invalid motor island arguments/tile/workspace"};
#define TP_LAUNCH(V,P) verify_kernel<V,P><<<512/V,256,0,stream>>>(x)
    if(c.vocab_rows==4) {
        if(c.rows_per_pass==1) { TP_LAUNCH(4,1); }
        else if(c.rows_per_pass==2) { TP_LAUNCH(4,2); }
        else { TP_LAUNCH(4,4); }
    } else {
        if(c.rows_per_pass==1) { TP_LAUNCH(8,1); }
        else if(c.rows_per_pass==2) { TP_LAUNCH(8,2); }
        else { TP_LAUNCH(8,4); }
    }
#undef TP_LAUNCH
    return host::Status::cuda(cudaGetLastError(),"motor verification island");
}
}
