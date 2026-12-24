#include "cortex/delta/delta_journal.hpp"
#include "cortex/delta/branch_overlay.hpp"
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>
#include <stdexcept>
using namespace tp::cortex::delta;
static_assert(kPrimaryBytes==789504);
static_assert(sizeof(tp::abi::DeltaNode)==48 && sizeof(tp::abi::DeltaJournalView)==80);
void ck(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
void require(bool b,const char* m) { if(!b) throw std::runtime_error(m); }
template<class T> struct Buffer {
    T* p=nullptr; std::size_t n;
    explicit Buffer(std::size_t count):n(count) { ck(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    void put(const std::vector<T>& a) { require(a.size()<=n,"upload capacity"); ck(cudaMemcpy(p,a.data(),a.size()*sizeof(T),cudaMemcpyHostToDevice)); }
    std::vector<T> get(std::size_t count=0) const { if(!count) count=n; std::vector<T> a(count); ck(cudaMemcpy(a.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost)); return a; }
};
struct Error { double abs=0,rel=0; };
Error compare(const std::vector<float>& a,const std::vector<float>& b) {
    require(a.size()==b.size(),"comparison size"); double mx=0,scale=1,ss=0,rr=0;
    for(std::size_t i=0;i<a.size();++i) {
        require(std::isfinite(a[i])&&std::isfinite(b[i]),"nonfinite result");
        double diff=double(a[i])-b[i]; mx=std::max(mx,std::abs(diff)); scale=std::max(scale,std::abs(double(b[i]))); ss+=diff*diff; rr+=double(b[i])*b[i];
    }
    double rel=std::sqrt(ss/std::max(rr,1e-300));
    require(mx<=2e-4*scale && rel<=5e-5,"O5 tolerance exceeded"); return {mx,rel};
}
void merge(Error& a,Error b) { a.abs=std::max(a.abs,b.abs); a.rel=std::max(a.rel,b.rel); }
std::vector<float> randoms(std::size_t n,float scale,unsigned seed) {
    std::mt19937 rng(seed); std::uniform_real_distribution<float> d(-scale,scale);
    std::vector<float> x(n); for(auto& v:x) v=d(rng); return x;
}
// Independent materialized recurrence. Explicit rounded multiply/add matches
// cortex/gdn/gdn_ops.cu; no delta code is used by the oracle/baselines.
__global__ void sequential(float* state,GdnStep x,float* out) {
    unsigned h=blockIdx.x,v=threadIdx.x; std::size_t row=std::size_t(h)*128;
    float prediction=0;
    for(unsigned d=0;d<128;++d) {
        auto idx=(row+d)*128+v; float decayed=state[idx]*x.alpha[h]; state[idx]=decayed;
        prediction=__fadd_rn(prediction,__fmul_rn(decayed,x.k[row+d]));
    }
    float u=(x.v[row+v]-prediction)*x.beta[h],sum=0;
    for(unsigned d=0;d<128;++d) {
        auto idx=(row+d)*128+v; float value=__fadd_rn(state[idx],__fmul_rn(x.k[row+d],u));
        state[idx]=value; sum=__fadd_rn(sum,__fmul_rn(value,x.q[row+d]));
    }
    out[row+v]=sum;
}
void seq(float* s,GdnStep x,float* out) { sequential<<<kHeadRows,128>>>(s,x,out); ck(cudaGetLastError()); }
struct Fixture {
    static constexpr unsigned capacity=64,C=257;
    DeltaJournalLayout layout{capacity,8,C};
    Buffer<unsigned char> backing{layout.bytes};
    tp::abi::DeltaJournalView j=layout.bind(backing.p);
    Buffer<float> root{kStateFloats},scratch{kStateFloats},committed{kStateFloats};
    Buffer<float> k{capacity*kVectorFloats},q{capacity*kVectorFloats},v{capacity*kVectorFloats};
    Buffer<float> a{capacity*kHeadRows},b{capacity*kHeadRows},out{kVectorFloats},refout{kVectorFloats};
    std::vector<float> initial=randoms(kStateFloats,.1f,9);
    std::vector<unsigned> parents;
    Fixture() {
        root.put(initial); k.put(randoms(k.n,.13f,10)); q.put(randoms(q.n,.03f,11)); v.put(randoms(v.n,.3f,12));
        auto al=randoms(a.n,.2f,13); for(auto& x:al) x+=.75f; a.put(al);
        auto be=randoms(b.n,.2f,14); for(auto& x:be) x+=.5f; b.put(be);
        for(unsigned n=0;n<4;++n) parents.push_back(n?n-1:kRootNode);
        for(unsigned branch=0;branch<4;++branch) for(unsigned d=0;d<4;++d) parents.push_back(d?unsigned(parents.size()-1):3);
    }
    GdnStep step(unsigned n) const { return {k.p+n*kVectorFloats,q.p+n*kVectorFloats,v.p+n*kVectorFloats,a.p+n*kHeadRows,b.p+n*kHeadRows}; }
    void reset(float* s) { ck(cudaMemcpyAsync(s,root.p,kStateFloats*4,cudaMemcpyDeviceToDevice)); }
    std::vector<unsigned> path(unsigned n) const {
        std::vector<unsigned> p; for(;n!=kRootNode;n=parents[n]) p.push_back(n); std::reverse(p.begin(),p.end()); return p;
    }
    void oracle(unsigned n) { reset(scratch.p); for(auto t:path(n)) seq(scratch.p,step(t),refout.p); }
};
Error accuracy(Fixture& f,bool stress) {
    if(stress) f.a.put(std::vector<float>(f.a.n,1e-6f));
    Error worst; unsigned depth_mask=0;
    for(unsigned n=0;n<f.parents.size();++n) {
        ck(apply2(f.root.p,f.j,f.parents[n],n,f.step(n),f.out.p));
        f.oracle(n); merge(worst,compare(f.out.get(),f.refout.get()));
        f.reset(f.committed.p); ck(commit_delta(f.committed.p,f.j,n));
        merge(worst,compare(f.committed.get(),f.scratch.get()));
        depth_mask|=1u<<f.path(n).size();
    }
    require(depth_mask==510,"all depths 1..8");
    require(std::memcmp(f.root.get().data(),f.initial.data(),kStateFloats*4)==0,"canonical GDN mutated");
    std::printf("O5 %s: max_abs=%.9g rel_l2=%.9g (all nodes, all commits, depths 1..8)\n",stress?"alpha=1e-6":"normal tree",worst.abs,worst.rel);
    return worst;
}
// CPU sequential attention on exactly the committed prefix plus one clean path.
std::vector<float> attention_ref(const std::vector<float>& keys,const std::vector<float>& values,
                                const std::vector<float>& query,unsigned tokens) {
    constexpr unsigned L=8,H=16,KH=4,D=256; const std::size_t W=L*KH*D;
    std::vector<float> result(L*H*D);
    for(unsigned l=0;l<L;++l) for(unsigned h=0;h<H;++h) {
        std::vector<double> scores(tokens); double maximum=-INFINITY,den=0;
        for(unsigned t=0;t<tokens;++t) {
            double dot=0; for(unsigned d=0;d<D;++d) dot+=double(query[(l*H+h)*D+d])*keys[t*W+(l*KH+h/4)*D+d];
            scores[t]=dot/16; maximum=std::max(maximum,scores[t]);
        }
        for(auto& s:scores) { s=std::exp(s-maximum); den+=s; }
        for(unsigned d=0;d<D;++d) { double sum=0; for(unsigned t=0;t<tokens;++t) sum+=scores[t]*values[t*W+(l*KH+h/4)*D+d]; result[(l*H+h)*D+d]=float(sum/den); }
    }
    return result;
}
void isolation(Fixture& f) {
    // Same target evaluated on both sides of an adversarial root sibling.
    const unsigned target=19,poison=40;
    ck(apply2(f.root.p,f.j,f.parents[target],target,f.step(target),f.out.p)); auto clean=f.out.get();
    auto huge=std::vector<float>(kVectorFloats,1e4f); ck(cudaMemcpy(f.v.p+poison*kVectorFloats,huge.data(),huge.size()*4,cudaMemcpyHostToDevice));
    ck(apply2(f.root.p,f.j,kRootNode,poison,f.step(poison),f.out.p));
    ck(apply2(f.root.p,f.j,f.parents[target],target,f.step(target),f.out.p)); auto after=f.out.get();
    require(std::memcmp(clean.data(),after.data(),clean.size()*4)==0,"GDN sibling pollution");
    // Exercise every depth, non-identity KV and conv slots, all 8 attention layers,
    // all 16 query heads, FP32 and BF16, tails shorter/longer than the path.
    auto meta=std::vector<tp::abi::DeltaNode>(64);
    ck(cudaMemcpy(meta.data(),reinterpret_cast<void*>(f.j.nodes),meta.size()*sizeof(meta[0]),cudaMemcpyDeviceToHost));
    for(unsigned n=0;n<f.parents.size();++n) { meta[n].kv_slot=63-n; meta[n].conv_slot=63-n; }
    meta[poison].kv_slot=23; meta[poison].conv_slot=23;
    ck(cudaMemcpy(reinterpret_cast<void*>(f.j.nodes),meta.data(),meta.size()*sizeof(meta[0]),cudaMemcpyHostToDevice));
    constexpr std::size_t W=8*4*256,Q=8*16*256; constexpr unsigned T=2,Cap=16,C=Fixture::C;
    Buffer<float> kin{W},vin{W},query{Q},output{Q},tapeK{Cap*W},tapeV{Cap*W};
    Buffer<__nv_bfloat16> bkin{W},bvin{W},btapeK{Cap*W},btapeV{Cap*W};
    auto query_h=randoms(Q,.2f,101); query.put(query_h);
    Error attention_error;
    for(KVType type:{KVType::FP32,KVType::BF16}) {
        BranchKVOverlay overlay{f.j}; overlay.type=type;
        auto prefixK=randoms(Cap*W,.2f,102),prefixV=randoms(Cap*W,.5f,103);
        auto quantize=[](std::vector<float>& x) { for(auto& z:x) z=__bfloat162float(__float2bfloat16(z)); };
        auto upload_b=[](Buffer<__nv_bfloat16>& dst,const std::vector<float>& x) { std::vector<__nv_bfloat16> b(x.size()); for(std::size_t i=0;i<x.size();++i) b[i]=__float2bfloat16(x[i]); dst.put(b); };
        if(type==KVType::BF16) { quantize(prefixK); quantize(prefixV); upload_b(btapeK,prefixK); upload_b(btapeV,prefixV); }
        else { tapeK.put(prefixK); tapeV.put(prefixV); }
        CommittedKV tape{type==KVType::FP32?static_cast<void*>(tapeK.p):btapeK.p,type==KVType::FP32?static_cast<void*>(tapeV.p):btapeV.p,Cap,T};
        std::vector<std::vector<float>> keys,values;
        for(unsigned n=0;n<f.parents.size();++n) {
            keys.push_back(randoms(W,.4f,200+n)); values.push_back(randoms(W,.6f,300+n));
            if(type==KVType::BF16) { quantize(keys.back()); quantize(values.back()); upload_b(bkin,keys.back()); upload_b(bvin,values.back()); }
            else { kin.put(keys.back()); vin.put(values.back()); }
            ck(write_branch_kv(overlay,n,type==KVType::FP32?static_cast<void*>(kin.p):bkin.p,type==KVType::FP32?static_cast<void*>(vin.p):bvin.p));
        }
        // Before poison, record all clean outputs, then fill an unrelated sibling.
        std::vector<std::vector<float>> before;
        for(unsigned n=0;n<f.parents.size();++n) { ck(branch_attention(overlay,tape,n,query.p,output.p,1.f/16)); before.push_back(output.get()); }
        std::vector<float> adversary(W,1e4f); kin.put(adversary); vin.put(adversary); upload_b(bkin,adversary); upload_b(bvin,adversary);
        ck(write_branch_kv(overlay,poison,type==KVType::FP32?static_cast<void*>(kin.p):bkin.p,type==KVType::FP32?static_cast<void*>(vin.p):bvin.p));
        for(unsigned n=0;n<f.parents.size();++n) {
            ck(branch_attention(overlay,tape,n,query.p,output.p,1.f/16)); auto got=output.get();
            require(std::memcmp(got.data(),before[n].data(),Q*4)==0,"KV sibling pollution");
            std::vector<float> rk(prefixK.begin(),prefixK.begin()+T*W),rv(prefixV.begin(),prefixV.begin()+T*W);
            for(auto p:f.path(n)) { rk.insert(rk.end(),keys[p].begin(),keys[p].end()); rv.insert(rv.end(),values[p].begin(),values[p].end()); }
            merge(attention_error,compare(got,attention_ref(rk,rv,query_h,T+unsigned(f.path(n).size()))));
        }
        // Commit all possible accepted depths, and verify untouched prefix/suffix.
        for(unsigned leaf=0;leaf<f.parents.size();++leaf) {
            if(type==KVType::FP32) { tapeK.put(prefixK); tapeV.put(prefixV); }
            else { upload_b(btapeK,prefixK); upload_b(btapeV,prefixV); }
            auto path=f.path(leaf); ck(commit_branch_kv(overlay,tape,leaf,unsigned(path.size())));
            auto expectedK=prefixK,expectedV=prefixV;
            for(unsigned i=0;i<path.size();++i) { std::copy(keys[path[i]].begin(),keys[path[i]].end(),expectedK.begin()+(T+i)*W); std::copy(values[path[i]].begin(),values[path[i]].end(),expectedV.begin()+(T+i)*W); }
            if(type==KVType::FP32) { require(tapeK.get()==expectedK && tapeV.get()==expectedV,"FP32 KV commit"); }
            else {
                auto kk=btapeK.get(),vv=btapeV.get();
                for(std::size_t i=0;i<kk.size();++i) require(__bfloat162float(kk[i])==expectedK[i]&&__bfloat162float(vv[i])==expectedV[i],"BF16 KV commit");
            }
        }
    }
    Buffer<float> tail{3*C},weights{4*C},convinput{C},convout{C};
    auto original_tail=randoms(3*C,.3f,400),w=randoms(4*C,.4f,401); tail.put(original_tail); weights.put(w);
    std::vector<std::vector<float>> inputs;
    for(unsigned n=0;n<f.parents.size();++n) { inputs.push_back(randoms(C,.5f,500+n)); convinput.put(inputs.back()); ck(write_conv_input(f.j,n,convinput.p,C)); }
    std::vector<std::vector<float>> before;
    for(unsigned n=0;n<f.parents.size();++n) { ck(causal_conv1d_branch_step(f.j,n,tail.p,weights.p,convout.p,C)); before.push_back(convout.get()); }
    convinput.put(std::vector<float>(C,1e4f)); ck(write_conv_input(f.j,poison,convinput.p,C));
    Error conv_error;
    for(bool activation:{false,true}) for(unsigned n=0;n<f.parents.size();++n) {
        auto history=original_tail; std::vector<float> expected(C);
        for(auto p:f.path(n)) {
            for(unsigned c=0;c<C;++c) {
                float sum=0; for(unsigned t=0;t<3;++t) sum+=history[t*C+c]*w[4*c+t]; sum+=inputs[p][c]*w[4*c+3];
                expected[c]=activation?sum/(1+std::exp(-sum)):sum;
            }
            std::move(history.begin()+C,history.end(),history.begin()); std::copy(inputs[p].begin(),inputs[p].end(),history.begin()+2*C);
        }
        ck(causal_conv1d_branch_step(f.j,n,tail.p,weights.p,convout.p,C,activation)); auto got=convout.get();
        merge(conv_error,compare(got,expected));
        if(!activation) require(std::memcmp(got.data(),before[n].data(),C*4)==0,"Conv sibling pollution");
        ck(commit_conv_tail(f.j,n,tail.p,C)); require(tail.get()==history,"Conv commit"); tail.put(original_tail);
    }
    auto state_before=f.root.get(),tail_before=tail.get(),tape_before=tapeK.get(),values_before=tapeV.get();
    unsigned cursor=20,generation=f.j.generation;
    logical_rollback(f.j,cursor); require(!cursor && f.j.generation==generation+1,"host rollback metadata");
    Buffer<tp::abi::DeltaJournalView> device_view{1}; Buffer<unsigned> device_cursor{1};
    device_view.put({f.j}); device_cursor.put({20}); ck(logical_rollback_device(device_view.p,device_cursor.p));
    require(device_cursor.get()[0]==0 && device_view.get()[0].generation==generation+2,"device rollback metadata");
    auto state_after=f.root.get(),tail_after=tail.get(),tape_after=tapeK.get(),values_after=tapeV.get();
    require(std::memcmp(state_before.data(),state_after.data(),state_before.size()*4)==0 &&
            std::memcmp(tail_before.data(),tail_after.data(),tail_before.size()*4)==0 &&
            std::memcmp(tape_before.data(),tape_after.data(),tape_before.size()*4)==0 &&
            std::memcmp(values_before.data(),values_after.data(),values_before.size()*4)==0,"rollback canonical bit preservation");
    std::printf("Zero pollution: GDN/KV/Conv sibling memcmp=0; KV FP32+BF16 max_abs=%.9g rel_l2=%.9g; Conv max_abs=%.9g rel_l2=%.9g\n",attention_error.abs,attention_error.rel,conv_error.abs,conv_error.rel);
    std::puts("Rollback: host+device cursor=0, generation +1 each; GDN/Conv/Committed K+V memcmp=0; KV+Conv commits exact at every depth");
}
struct Timing { double us; Error error; double mb,mib; };
void benchmark(Fixture& f) {
    // A shared prefix of d-1 nodes, followed by B alternative leaves. Accept
    // branch 0. All methods start at the same canonical state, verify the same
    // B paths, and publish the same accepted state. Snapshot retains B states;
    // replay retains one shadow and must reconstruct branch 0 after switching.
    // Traffic is analytical requested state/payload bytes, not profiler DRAM
    // counters: caches and compiler register reuse can reduce physical traffic.
    std::puts("\nBenchmark: 3 warmups, 12 CUDA-event samples; shared prefix d-1, accept branch 0; full 24x32x128 FP32 state.");
    std::puts("Traffic = analytical state/payload requests (decimal MB), not measured DRAM; VRAM = actual method backing, excluding common inputs/output/canonical.");
    std::puts("| Depth | B | Method | Latency (us) | HBM model (MB) | Extra VRAM (MiB) | max_abs | rel_l2 | Delta vs Snapshot | Delta vs Replay |");
    std::puts("|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|");
    auto al=randoms(f.a.n,.2f,13); for(auto& x:al) x+=.75f; f.a.put(al);
    for(unsigned depth:{1u,2u,4u,8u}) for(unsigned B:{1u,4u}) {
        unsigned count=depth-1+B,accepted=depth-1;
        DeltaJournalLayout layout(count,depth,0);
        Buffer<unsigned char> storage(layout.bytes); auto j=layout.bind(storage.p);
        Buffer<float> banks(B*kStateFloats),shadow(kStateFloats);
        Buffer<tp::abi::DeltaJournalView> dj(1); Buffer<unsigned> cursor(1); dj.put({j}); cursor.put({count});
        std::vector<unsigned> parent(count);
        for(unsigned n=0;n<depth-1;++n) parent[n]=n?n-1:kRootNode;
        for(unsigned b=0;b<B;++b) parent[depth-1+b]=depth>1?depth-2:kRootNode;
        auto run_path=[&](float* state,unsigned branch) {
            for(unsigned n=0;n<depth-1;++n) seq(state,f.step(n),f.out.p);
            seq(state,f.step(depth-1+branch),f.out.p);
        };
        f.reset(f.scratch.p); run_path(f.scratch.p,0); auto reference=f.scratch.get();
        Timing result[3];
        for(unsigned method=0;method<3;++method) {
            cudaEvent_t start,stop; ck(cudaEventCreate(&start)); ck(cudaEventCreate(&stop)); double total=0;
            for(unsigned iteration=0;iteration<15;++iteration) {
                // Reset benchmark canonical destination outside the measured stage.
                f.reset(f.committed.p); ck(cudaEventRecord(start));
                if(method==0) {
                    for(unsigned b=0;b<B;++b) { auto* bank=banks.p+b*kStateFloats; f.reset(bank); run_path(bank,b); }
                    ck(cudaMemcpyAsync(f.committed.p,banks.p,kStateFloats*4,cudaMemcpyDeviceToDevice));
                } else if(method==1) {
                    for(unsigned b=0;b<B;++b) { f.reset(shadow.p); run_path(shadow.p,b); }
                    if(B>1) { f.reset(shadow.p); run_path(shadow.p,0); }
                    ck(cudaMemcpyAsync(f.committed.p,shadow.p,kStateFloats*4,cudaMemcpyDeviceToDevice));
                } else {
                    for(unsigned n=0;n<count;++n) ck(apply2(f.root.p,j,parent[n],n,f.step(n),f.out.p));
                    ck(commit_delta(f.committed.p,j,accepted));
                    // Whole-generation retirement discards rejected siblings in O(1)
                    // after publishing the accepted path. No payload/state clearing.
                    ck(logical_rollback_device(dj.p,cursor.p));
                }
                ck(cudaEventRecord(stop)); ck(cudaEventSynchronize(stop)); float ms=0; ck(cudaEventElapsedTime(&ms,start,stop));
                if(iteration>=3) total+=ms*1000;
            }
            ck(cudaEventDestroy(start)); ck(cudaEventDestroy(stop));
            result[method].us=total/12; result[method].error=compare(f.committed.get(),reference);
        }
        const double S=kStateFloats*4, primary=kPrimaryBytes;
        result[0].mb=(2*S*(B+1)+4*S*B*depth)/1e6;
        result[1].mb=(2*S*(B+1+(B>1))+4*S*(B*depth+(B>1?depth:0)))/1e6;
        // Per Apply2: root read, primary write, one primary read per ancestor.
        // Commit: root read/write + one primary read per accepted ancestor.
        // Primary is a logical lower-bound payload model (reuse across tile rows).
        unsigned ancestor_reads=(depth-1)*(depth-2)/2+B*(depth-1);
        result[2].mb=(count*S+2*S+primary*(count+ancestor_reads+depth)+count*sizeof(tp::abi::DeltaNode)*2+sizeof(tp::abi::DeltaJournalView)+sizeof(unsigned))/1e6;
        result[0].mib=B*S/1048576; result[1].mib=S/1048576;
        result[2].mib=double(layout.bytes+sizeof(tp::abi::DeltaJournalView)+sizeof(unsigned))/1048576;
        const char* names[]={"Snapshot","Rollback Replay","Delta Journal"};
        for(unsigned m=0;m<3;++m) std::printf("| %u | %u | %s | %.3f | %.3f | %.3f | %.9g | %.9g | %.3fx | %.3fx |\n",depth,B,names[m],result[m].us,result[m].mb,result[m].mib,result[m].error.abs,result[m].error.rel,result[0].us/result[2].us,result[1].us/result[2].us);
    }
}
int main() {
    try {
        std::printf("Payload: %zu B/node; DeltaNode=%zu B; DeltaJournalView=%zu B; FP32 canonical=%zu B\n",kPrimaryBytes,sizeof(tp::abi::DeltaNode),sizeof(tp::abi::DeltaJournalView),kStateFloats*4);
        require(kPrimaryBytes==24*32*(2*128+1)*4,"payload geometry");
        Fixture fixture; accuracy(fixture,false); isolation(fixture); accuracy(fixture,true); benchmark(fixture);
        ck(cudaDeviceSynchronize()); std::puts("PASS: all M5-A checks"); return 0;
    } catch(const std::exception& e) { std::fprintf(stderr,"FAIL: %s\n",e.what()); return 1; }
}
