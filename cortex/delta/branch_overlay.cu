#include "cortex/delta/branch_overlay.hpp"
#include "core/device/primitives.cuh"
#include <cassert>
namespace tp::cortex::delta {
namespace {
__device__ const tp::abi::DeltaNode* nodes(tp::abi::DeltaJournalView j) { return reinterpret_cast<const tp::abi::DeltaNode*>(j.nodes); }
__device__ unsigned chain_node(tp::abi::DeltaJournalView j,unsigned leaf,unsigned depth) {
    unsigned n=leaf; [[maybe_unused]] unsigned steps=0;
    while(nodes(j)[n].depth>depth) {
        unsigned p=nodes(j)[n].parent; assert(p<n && ++steps<=j.max_depth); n=p;
    }
    return n;
}
__device__ float load(const void* p,std::size_t i,KVType t) {
    return t==KVType::FP32?static_cast<const float*>(p)[i]:__bfloat162float(static_cast<const __nv_bfloat16*>(p)[i]);
}
__device__ void copy(void* dst,std::size_t di,const void* src,std::size_t si,KVType t) {
    if(t==KVType::FP32) static_cast<float*>(dst)[di]=static_cast<const float*>(src)[si];
    else static_cast<__nv_bfloat16*>(dst)[di]=static_cast<const __nv_bfloat16*>(src)[si];
}
__global__ void write_kv(BranchKVOverlay o,unsigned n,const void* k,const void* v) {
    unsigned slot=nodes(o.journal)[n].kv_slot; assert(slot<o.journal.capacity);
    auto* dest=reinterpret_cast<void*>(o.journal.branch_kv);
    std::size_t width=o.token_elements(),total=width*o.journal.capacity;
    for(std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<width;i+=gridDim.x*blockDim.x) {
        copy(dest,slot*width+i,k,i,o.type); copy(dest,total+slot*width+i,v,i,o.type);
    }
}
__global__ void attention(BranchKVOverlay o,CommittedKV tape,unsigned node,const float* q,float* out,float scale) {
    unsigned layer=blockIdx.x/o.q_heads,h=blockIdx.x%o.q_heads,d=threadIdx.x;
    unsigned depth=nodes(o.journal)[node].depth; assert(depth && depth<=o.journal.max_depth);
    std::size_t vec=(std::size_t(layer)*o.q_heads+h)*o.dim;
    std::size_t kv=(std::size_t(layer)*o.kv_heads+h/(o.q_heads/o.kv_heads))*o.dim;
    float maximum=-INFINITY,denom=0,value=0;
    const void* branch=reinterpret_cast<const void*>(o.journal.branch_kv);
    for(unsigned t=0;t<tape.length+depth;++t) {
        bool committed=t<tape.length;
        unsigned slot=committed?t:nodes(o.journal)[chain_node(o.journal,node,t-tape.length+1)].kv_slot;
        assert(committed || slot<o.journal.capacity);
        std::size_t index=std::size_t(slot)*o.token_elements()+kv+d;
        float key=load(committed?tape.keys:branch,index,o.type);
        float score=tp::device::block_reduce_sum(q[vec+d]*key)*scale;
        float next=fmaxf(maximum,score),old=expf(maximum-next),weight=expf(score-next);
        float val=load(committed?tape.values:branch,index+(committed?0:o.token_elements()*o.journal.capacity),o.type);
        value=value*old+weight*val; denom=denom*old+weight; maximum=next;
    }
    out[vec+d]=value/denom;
}
__global__ void commit_kv(BranchKVOverlay o,CommittedKV tape,unsigned leaf,unsigned len) {
    assert(nodes(o.journal)[leaf].depth==len);
    std::size_t width=o.token_elements();
    const void* branch=reinterpret_cast<const void*>(o.journal.branch_kv);
    for(std::size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<width*len;i+=gridDim.x*blockDim.x) {
        unsigned t=i/width,slot=nodes(o.journal)[chain_node(o.journal,leaf,t+1)].kv_slot;
        assert(slot<o.journal.capacity);
        auto si=std::size_t(slot)*width+i%width,di=std::size_t(tape.length)*width+i;
        copy(tape.keys,di,branch,si,o.type);
        copy(tape.values,di,branch,si+width*o.journal.capacity,o.type);
    }
}
__global__ void write_conv(tp::abi::DeltaJournalView j,unsigned n,const float* x,unsigned C) {
    auto slot=nodes(j)[n].conv_slot; assert(slot<j.capacity);
    for(unsigned c=blockIdx.x*blockDim.x+threadIdx.x;c<C;c+=gridDim.x*blockDim.x)
        reinterpret_cast<float*>(j.conv_input)[std::size_t(slot)*C+c]=x[c];
}
// Fetch x_{node-lag}; at the root boundary lag=0 refers to the newest tail entry.
__device__ float history(tp::abi::DeltaJournalView j,unsigned n,unsigned lag,const float* tail,unsigned C,unsigned c) {
    while(n!=kRootNode && lag) { auto p=nodes(j)[n].parent; assert(p==kRootNode || p<n); n=p; --lag; }
    if(n==kRootNode) { assert(lag<3); return tail[std::size_t(2-lag)*C+c]; }
    unsigned slot=nodes(j)[n].conv_slot; assert(slot<j.capacity);
    return reinterpret_cast<const float*>(j.conv_input)[std::size_t(slot)*C+c];
}
__global__ void conv(tp::abi::DeltaJournalView j,unsigned n,const float* tail,const float* w,float* y,unsigned C,bool activation,bool commit) {
    for(unsigned c=blockIdx.x*blockDim.x+threadIdx.x;c<C;c+=gridDim.x*blockDim.x) {
        // Load before any stores: canonical tail can alias output during commit.
        float x0=history(j,n,2,tail,C,c),x1=history(j,n,1,tail,C,c),x2=history(j,n,0,tail,C,c);
        if(commit) { y[c]=x0; y[C+c]=x1; y[2ull*C+c]=x2; }
        else {
            float sum=0;
            sum=__fadd_rn(sum,__fmul_rn(history(j,n,3,tail,C,c),w[4ull*c]));
            sum=__fadd_rn(sum,__fmul_rn(x0,w[4ull*c+1]));
            sum=__fadd_rn(sum,__fmul_rn(x1,w[4ull*c+2]));
            sum=__fadd_rn(sum,__fmul_rn(x2,w[4ull*c+3]));
            y[c]=activation?sum*tp::device::sigmoid(sum):sum;
        }
    }
}
bool valid(BranchKVOverlay o,unsigned n) {
    return o.journal.nodes && o.journal.branch_kv && n<o.journal.capacity && o.layers && o.q_heads &&
           o.kv_heads && o.q_heads%o.kv_heads==0 && o.dim && o.dim<=1024 &&
           (o.type==KVType::FP32 || o.type==KVType::BF16);
}
}
cudaError_t write_branch_kv(BranchKVOverlay o,unsigned n,const void* k,const void* v,cudaStream_t s) {
    if(!valid(o,n)||!k||!v) return cudaErrorInvalidValue;
    write_kv<<<128,256,0,s>>>(o,n,k,v); return cudaGetLastError();
}
cudaError_t branch_attention(BranchKVOverlay o,CommittedKV t,unsigned n,const float* q,float* out,float scale,cudaStream_t s) {
    if(!valid(o,n)||!q||!out||!t.keys||!t.values||t.length>t.capacity) return cudaErrorInvalidValue;
    attention<<<o.layers*o.q_heads,o.dim,0,s>>>(o,t,n,q,out,scale); return cudaGetLastError();
}
cudaError_t commit_branch_kv(BranchKVOverlay o,CommittedKV t,unsigned n,unsigned len,cudaStream_t s) {
    if(!valid(o,n)||!t.keys||!t.values||t.length>t.capacity||len>t.capacity-t.length||!len||len>o.journal.max_depth) return cudaErrorInvalidValue;
    commit_kv<<<128,256,0,s>>>(o,t,n,len); return cudaGetLastError();
}
cudaError_t write_conv_input(tp::abi::DeltaJournalView j,unsigned n,const float* x,unsigned C,cudaStream_t s) {
    if(!j.nodes||!j.conv_input||n>=j.capacity||!x||!C) return cudaErrorInvalidValue;
    write_conv<<<(C+255)/256,256,0,s>>>(j,n,x,C); return cudaGetLastError();
}
cudaError_t causal_conv1d_branch_step(tp::abi::DeltaJournalView j,unsigned n,const float* tail,const float* w,float* out,unsigned C,bool act,cudaStream_t s) {
    if(!j.nodes||!j.conv_input||n>=j.capacity||!tail||!w||!out||!C) return cudaErrorInvalidValue;
    conv<<<(C+255)/256,256,0,s>>>(j,n,tail,w,out,C,act,false); return cudaGetLastError();
}
cudaError_t commit_conv_tail(tp::abi::DeltaJournalView j,unsigned n,float* tail,unsigned C,cudaStream_t s) {
    if(!j.nodes||!j.conv_input||n>=j.capacity||!tail||!C) return cudaErrorInvalidValue;
    conv<<<(C+255)/256,256,0,s>>>(j,n,tail,nullptr,tail,C,false,true); return cudaGetLastError();
}
}
