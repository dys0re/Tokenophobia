#include "cortex/delta/delta_journal.hpp"
#include <cassert>
#include <stdexcept>
namespace tp::cortex::delta {
DeltaJournalLayout::DeltaJournalLayout(unsigned c,unsigned d,unsigned conv,unsigned element)
    :capacity(c),max_depth(d),conv_channels(conv),kv_element_bytes(element) {
    if (!c || !d || d>c || (element!=2 && element!=4)) throw std::invalid_argument("delta layout");
    std::size_t at=0;
    auto reserve=[&](std::size_t n) { auto start=at; at=tp::abi::align_up_u64(at+n); return start; };
    nodes=reserve(std::size_t(c)*sizeof(tp::abi::DeltaNode));
    alpha=reserve(std::size_t(c)*kHeadRows*4);
    update_u=reserve(std::size_t(c)*kVectorFloats*4);
    update_k=reserve(std::size_t(c)*kVectorFloats*4);
    conv_input=reserve(std::size_t(c)*conv*4);
    branch_kv=reserve(std::size_t(c)*2*kFullAttnLayers*kKvHeads*kAttnHeadDim*element);
    bytes=at;
}
tp::abi::DeltaJournalView DeltaJournalLayout::bind(void* p,unsigned generation) const {
    auto base=reinterpret_cast<tp::abi::DeviceAddr>(p);
    return {base+nodes,base+alpha,base+update_u,base+update_k,base+conv_input,base+branch_kv,0,0,
            capacity,max_depth,kv_element_bytes,generation};
}
namespace {
__global__ void metadata(tp::abi::DeltaJournalView j,unsigned p,unsigned n) {
    auto* nodes=reinterpret_cast<tp::abi::DeltaNode*>(j.nodes);
    unsigned depth=p==kRootNode?1:nodes[p].depth+1;
    assert(depth<=j.max_depth);
    nodes[n]={p,0,0,depth,0,0,n,n,j.generation,0,0};
}
__global__ void apply(const float* root,tp::abi::DeltaJournalView j,unsigned p,unsigned n,
                      GdnStep x,float* out,unsigned first) {
    unsigned h=first*kGdnHeads+blockIdx.x, v=threadIdx.x;
    std::size_t base=std::size_t(h)*128;
    __shared__ float k[128],q[128],dk,dq;
    k[v]=x.k[base+v]; q[v]=x.q[base+v]; __syncthreads();
    float sk=0,sq=0;
    for(unsigned d=0;d<128;++d) {
        float s=root[(base+d)*128+v]; // exactly one canonical read, two queries
        sk=__fadd_rn(sk,__fmul_rn(s,k[d]));
        sq=__fadd_rn(sq,__fmul_rn(s,q[d]));
    }
    auto* nodes=reinterpret_cast<const tp::abi::DeltaNode*>(j.nodes);
    auto* a=reinterpret_cast<float*>(j.alpha);
    auto* u=reinterpret_cast<float*>(j.update_u);
    auto* keys=reinterpret_cast<float*>(j.update_k);
    float coeff=1,ak=0,aq=0;
    [[maybe_unused]] unsigned depth=0;
    for(unsigned ancestor=p;ancestor!=kRootNode;ancestor=nodes[ancestor].parent) {
        assert(ancestor<n && ++depth<=j.max_depth);
        std::size_t row=std::size_t(ancestor)*kVectorFloats+base;
        if(v==0) {
            float dotk=0,dotq=0;
            for(unsigned d=0;d<128;++d) {
                float key=keys[row+d];
                dotk=__fadd_rn(dotk,__fmul_rn(key,k[d]));
                dotq=__fadd_rn(dotq,__fmul_rn(key,q[d]));
            }
            dk=dotk; dq=dotq;
        }
        __syncthreads();
        float weighted=coeff*u[row+v]; ak+=weighted*dk; aq+=weighted*dq;
        coeff*=a[std::size_t(ancestor)*kHeadRows+h];
        __syncthreads();
    }
    if(v==0) {
        float dot=0; for(unsigned d=0;d<128;++d) dot=__fadd_rn(dot,__fmul_rn(k[d],q[d]));
        dk=dot; a[std::size_t(n)*kHeadRows+h]=x.alpha[h];
    }
    __syncthreads();
    float update=x.beta[h]*(x.v[base+v]-x.alpha[h]*(coeff*sk+ak));
    out[base+v]=x.alpha[h]*(coeff*sq+aq)+update*dk;
    u[std::size_t(n)*kVectorFloats+base+v]=update;
    keys[std::size_t(n)*kVectorFloats+base+v]=k[v];
}
__global__ void commit(float* root,tp::abi::DeltaJournalView j,unsigned leaf,unsigned first) {
    unsigned h=first*kGdnHeads+blockIdx.x;
    auto* nodes=reinterpret_cast<const tp::abi::DeltaNode*>(j.nodes);
    auto* a=reinterpret_cast<const float*>(j.alpha);
    auto* u=reinterpret_cast<const float*>(j.update_u);
    auto* k=reinterpret_cast<const float*>(j.update_k);
    // A tile is one complete head; each state element is read/written once.
    for(unsigned i=threadIdx.x;i<128*128;i+=blockDim.x) {
        float sum=0,weight=1; [[maybe_unused]] unsigned depth=0;
        for(unsigned n=leaf;n!=kRootNode;n=nodes[n].parent) {
            assert(n<j.capacity && ++depth<=j.max_depth);
            std::size_t row=std::size_t(n)*kVectorFloats+std::size_t(h)*128;
            sum+=weight*u[row+i%128]*k[row+i/128];
            weight*=a[std::size_t(n)*kHeadRows+h];
        }
        auto idx=std::size_t(h)*128*128+i;
        root[idx]=weight*root[idx]+sum;
    }
}
__global__ void rollback(tp::abi::DeltaJournalView* j,unsigned* cursor) { logical_rollback(*j,*cursor); }
bool valid(tp::abi::DeltaJournalView j) { return j.capacity && j.max_depth && j.nodes && j.alpha && j.update_u && j.update_k; }
cudaError_t launch(const float* root,tp::abi::DeltaJournalView j,unsigned p,unsigned n,GdnStep x,
                   float* out,unsigned first,unsigned count,cudaStream_t s,bool meta) {
    if(!valid(j)||!root||!out||!x.k||!x.q||!x.v||!x.alpha||!x.beta||n>=j.capacity||
       (p!=kRootNode && p>=n)) return cudaErrorInvalidValue;
    if(meta) metadata<<<1,1,0,s>>>(j,p,n);
    apply<<<count*kGdnHeads,128,0,s>>>(root,j,p,n,x,out,first);
    return cudaGetLastError();
}
}
cudaError_t apply2(const float* r,tp::abi::DeltaJournalView j,unsigned p,unsigned n,GdnStep x,float* o,cudaStream_t s,bool m) { return launch(r,j,p,n,x,o,0,24,s,m); }
cudaError_t apply2_layer(const float* r,tp::abi::DeltaJournalView j,unsigned p,unsigned n,GdnStep x,float* o,unsigned l,cudaStream_t s,bool m) { return l<24?launch(r,j,p,n,x,o,l,1,s,m):cudaErrorInvalidValue; }
cudaError_t commit_delta_layer(float* r,tp::abi::DeltaJournalView j,unsigned n,unsigned l,cudaStream_t s) {
    if(!valid(j)||!r||l>=24||(n!=kRootNode && n>=j.capacity)) return cudaErrorInvalidValue;
    commit<<<32,256,0,s>>>(r,j,n,l); return cudaGetLastError();
}
cudaError_t commit_delta(float* r,tp::abi::DeltaJournalView j,unsigned n,cudaStream_t s) {
    if(!valid(j)||!r||(n!=kRootNode && n>=j.capacity)) return cudaErrorInvalidValue;
    commit<<<24*32,256,0,s>>>(r,j,n,0); return cudaGetLastError();
}
cudaError_t logical_rollback_device(tp::abi::DeltaJournalView* j,unsigned* c,cudaStream_t s) {
    if(!j||!c) return cudaErrorInvalidValue;
    rollback<<<1,1,0,s>>>(j,c); return cudaGetLastError();
}
}
