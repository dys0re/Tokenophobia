#include "cortex/trunk/embedding.hpp"
#include <algorithm>
namespace tp::cortex::trunk {
namespace {
__global__ void gather(const __nv_bfloat16* table, const std::uint32_t* ids,
                       __nv_bfloat16* out, std::size_t count) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; i<count;
         i+=std::size_t(gridDim.x)*blockDim.x) {
        auto id=ids[i/4096];
        out[i]=id<248320 ? table[std::size_t(id)*4096+i%4096] : __float2bfloat16_rn(0);
    }
}
}
host::Status embedding_lookup_bf16(const __nv_bfloat16* table,
    const std::uint32_t* ids, __nv_bfloat16* out, int tokens, cudaStream_t stream) {
    if (!table || !ids || !out || tokens<0)
        return {host::StatusCode::kInvalidArgument,"invalid embedding arguments"};
    if (!tokens) return {};
    auto count=std::size_t(tokens)*4096;
    gather<<<unsigned(std::min<std::size_t>((count+255)/256,65535)),256,0,stream>>>(table,ids,out,count);
    return host::Status::cuda(cudaGetLastError(),"embedding lookup");
}
}
