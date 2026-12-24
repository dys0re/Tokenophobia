/* Standalone build from the repository root (replace native with sm_80 for portability):
 nvcc -O3 -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I. \
   tests/m6_sequence_bench.cu cortex/gdn/gdn_ops.cu cortex/scan/gdn_scan.cu \
   cortex/tape/fp8_tape.cu islands/gdn_island/gdn_state_island.cu -o /tmp/m6_sequence_bench
 flock /tmp/tokenophobia-gpu.lock /tmp/m6_sequence_bench
*/
#include "cortex/gdn/gdn_ops.hpp"
#include "cortex/scan/gdn_scan.hpp"
#include "cortex/tape/fp8_tape.hpp"
#include "islands/gdn_island/gdn_state_island.hpp"
#include "core/device/numeric.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
namespace gdn=tp::cortex::gdn;
namespace scan=tp::cortex::scan;
namespace tape=tp::cortex::tape;
using B=__nv_bfloat16;
using Size=std::size_t;
constexpr int channels=8192, heads=32, width=128, core_size=heads*width;
constexpr int state_size=core_size*width, tail_size=3*channels, gdn_layers=24, attn_layers=8;
bool passed=true;

void check(cudaError_t e) {
    if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void check(const tp::host::Status& s) {
    if (!s.ok()) throw std::runtime_error(s.message());
}

template<class T> struct Buffer {
    T* ptr{};
    Size size;
    explicit Buffer(Size n):size(n) { check(cudaMalloc(&ptr,std::max<Size>(n,1)*sizeof(T))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    T* at(Size off=0) const { return ptr+off; }
    void upload(const std::vector<T>& x) const {
        if (x.size()!=size) throw std::runtime_error("upload size mismatch");
        if (size) check(cudaMemcpy(ptr,x.data(),size*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> read(Size n) const {
        if (n>size) throw std::runtime_error("download size mismatch");
        std::vector<T> x(n);
        if (n) check(cudaMemcpy(x.data(),ptr,n*sizeof(T),cudaMemcpyDeviceToHost));
        return x;
    }
    std::vector<T> read() const { return read(size); }
};

template<class T> __global__ void fill_kernel(T* x, Size n, unsigned seed, float scale, float bias) {
    Size i=Size{blockIdx.x}*blockDim.x+threadIdx.x;
    if (i<n) {
        unsigned v=static_cast<unsigned>(i)+seed*0x9e3779b9u;
        v^=v>>16; v*=0x7feb352du; v^=v>>15; v*=0x846ca68bu; v^=v>>16;
        float val=float(v>>8)*0x1p-23f-1.f;
        if constexpr (sizeof(T)==2) x[i]=__float2bfloat16_rn(val*scale+bias);
        else x[i]=val*scale+bias;
    }
}
template<class T> void fill(const Buffer<T>& x,unsigned seed,float scale=1,float bias=0) {
    fill_kernel<<<(x.size+255)/256,256>>>(x.ptr,x.size,seed,scale,bias);
    check(cudaGetLastError());
}
__global__ void round_bf16(float* x, Size n) {
    Size i=Size{blockIdx.x}*blockDim.x+threadIdx.x;
    if (i<n) x[i]=__bfloat162float(__float2bfloat16_rn(x[i]));
}
void round(const Buffer<float>& x) {
    round_bf16<<<(x.size+255)/256,256>>>(x.ptr,x.size);
    check(cudaGetLastError());
}
void metric(const std::string& label,const std::vector<float>& actual,const std::vector<float>& ref,
            double rel_limit,double max_ratio=std::numeric_limits<double>::infinity(),
            bool exact=false,bool component=false) {
    double error=0, norm=0, max_abs=0, peak=0;
    bool ok=actual.size()==ref.size();
    if (!ok) throw std::runtime_error("metric size mismatch");
    for (Size i=0;i<actual.size();++i) {
        double a=actual[i],b=ref[i],d=a-b;
        ok &= std::isfinite(a) && std::isfinite(b);
        error+=d*d; norm+=b*b;
        max_abs=std::max(max_abs,std::abs(d)); peak=std::max(peak,std::abs(b));
    }
    if (component) {
        for (Size i=0;i<actual.size();++i) {
            float b=__bfloat162float(__float2bfloat16_rn(ref[i]));
            int exponent=0;
            std::frexp(b,&exponent);
            double ulp=std::ldexp(1.,std::max(-126,exponent-1)-7);
            ok &= std::abs(double(actual[i])-b)<=ulp+1e-6*peak;
        }
    }
    double rel=norm ? std::sqrt(error/norm) : error ? INFINITY : 0;
    ok &= rel<=rel_limit && (std::isinf(max_ratio) || max_abs<=max_ratio*peak);
    if (exact && !actual.empty()) ok &= std::memcmp(actual.data(),ref.data(),actual.size()*sizeof(float))==0;
    passed &= ok;
    std::cout<<std::left<<std::setw(36)<<label<<std::right<<std::scientific<<std::setprecision(6)
             <<std::setw(16)<<rel<<std::setw(16)<<max_abs<<"  "<<(ok?"PASS":"FAIL")<<'\n';
}

void convolution_checks() {
    constexpr int C=129;
    for (int T:{0,1,2,3,8,923}) {
        Buffer<float> x(Size(T)*C), w(4*C), initial(3*C), out(Size(T)*C), tail(3*C);
        if (T) fill(x,11);
        fill(w,12); fill(initial,13);
        const auto hx=x.read(),hw=w.read(),history=initial.read();
        for (const std::string mode:{"disjoint","tail-alias","no-tail","in-place"}) {
            Buffer<float> xcopy(Size(T)*C), history_copy(3*C);
            xcopy.upload(hx); history_copy.upload(history);
            const bool in_place=mode=="in-place", alias=mode=="tail-alias";
            auto* prior=mode=="no-tail" ? nullptr : history_copy.ptr;
            auto* dst=alias ? history_copy.ptr : tail.ptr;
            const auto& result=in_place ? xcopy : out;
            auto at=[&](int t,int c) {
                return t>=0 ? hx[Size(t)*C+c] : prior ? history[Size(t+3)*C+c] : 0.f;
            };
            std::vector<float> y(Size(T)*C),next(3*C);
            for (int t=0;t<T;++t) for (int c=0;c<C;++c) {
                float sum=0;
                for (int j=0;j<4;++j) {
                    volatile float product=at(t-3+j,c)*hw[4*c+j];
                    sum+=product;
                }
                y[Size(t)*C+c]=sum;
            }
            for (int t=0;t<3;++t) for (int c=0;c<C;++c) next[t*C+c]=at(T-3+t,c);
            check(gdn::causal_conv1d(in_place ? xcopy.ptr : x.ptr,{w.ptr},prior,result.ptr,dst,T,C,false));
            std::string name="Conv "+std::to_string(T)+" "+mode;
            metric(name+" output",result.read(),y,0,0,true);
            metric(name+" tail",alias ? history_copy.read() : tail.read(),next,0,0,true);
        }
    }
}

// Independent serial recurrence, one thread per value column. The normalizer
// and gate routines supply the same FP32 inputs used by the public sequential API.
__global__ void reference_gdn(gdn::Sequence x,const float* q,const float* k,
                              const float* alpha,const float* beta,float* y,float* state) {
    const auto s=x.shape;
    const int h=blockIdx.x,v=threadIdx.x;
    for (int d=0;d<s.key_dim;++d) {
        Size i=(Size(h)*s.key_dim+d)*s.value_dim+v;
        state[i]=x.initial_state ? x.initial_state[i] : 0;
    }
    for (int t=0;t<s.tokens;++t) {
        Size row=Size(t)*s.value_heads+h;
        float pred=0,out=0;
        for (int d=0;d<s.key_dim;++d) {
            Size i=(Size(h)*s.key_dim+d)*s.value_dim+v;
            state[i]*=alpha[row];
            pred=__fadd_rn(pred,__fmul_rn(state[i],k[row*s.key_dim+d]));
        }
        Size stride=s.v_stride ? s.v_stride : Size(s.value_heads)*s.value_dim;
        float delta=(x.v[Size(t)*stride+h*s.value_dim+v]-pred)*beta[row];
        for (int d=0;d<s.key_dim;++d) {
            Size i=(Size(h)*s.key_dim+d)*s.value_dim+v;
            state[i]=__fadd_rn(state[i],__fmul_rn(k[row*s.key_dim+d],delta));
            out=__fadd_rn(out,__fmul_rn(state[i],q[row*s.key_dim+d]));
        }
        y[row*s.value_dim+v]=out;
    }
}
void serial(const gdn::Sequence& seq,float* y,float* state) {
    const auto s=seq.shape;
    Size n=Size(s.tokens)*s.value_heads;
    Buffer<float> q(n*s.key_dim),k(n*s.key_dim),alpha(n),beta(n);
    check(gdn::normalize_qk(seq,q.ptr,k.ptr));
    check(gdn::gates(seq.a,seq.b,seq.A_log,seq.dt_bias,{nullptr,alpha.ptr,beta.ptr},s.tokens,s.value_heads));
    reference_gdn<<<s.value_heads,s.value_dim>>>(seq,q.ptr,k.ptr,alpha.ptr,beta.ptr,y,state);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
}

void recurrence_checks() {
    for (int T:{1,4,8,65,923}) {
        gdn::Shape shape{T,16,heads,width,width,channels,channels,channels};
        Buffer<float> qkv(Size(T)*channels), a(Size(T)*heads), b(Size(T)*heads), al(heads),dt(heads),
                      initial(state_size),state(state_size),ref_state(state_size),
                      y(Size(T)*core_size),ref(Size(T)*core_size);
        fill(qkv,21); fill(initial,22,.15f); fill(al,23,.7f); fill(dt,24,.5f);
        std::vector<float> gates_a(a.size),gates_b(b.size);
        for (int t=0;t<T;++t) for (int h=0;h<heads;++h) {
            // Alternate fast resets, mid-range gates, and long-lived states.
            gates_a[t*heads+h]=20.f*((t/11+h)%3-1);
            gates_b[t*heads+h]=20.f*((t+h/3)%3-1);
        }
        a.upload(gates_a); b.upload(gates_b);
        const gdn::Sequence seq{shape,qkv.ptr,qkv.at(2048),qkv.at(4096),a.ptr,b.ptr,al.ptr,dt.ptr,initial.ptr};
        serial(seq,ref.ptr,ref_state.ptr);
        Size scratch=std::max(scan::workspace_bytes(shape,32),scan::workspace_bytes(shape,64));
        Buffer<unsigned char> work(scratch+4);
        // Public scan scratch is float-aligned, even on its WMMA path.
        auto* workspace=work.at(4);
        if (T<=8) {
            check(gdn::sequential(seq,y.ptr,state.ptr,workspace,scratch));
            metric("Small-M "+std::to_string(T)+" output",y.read(),ref.read(),1e-5);
            metric("Small-M "+std::to_string(T)+" state",state.read(),ref_state.read(),1e-5);
        } else for (int C:{32,64}) {
            check(scan::chunkwise(seq,y.ptr,state.ptr,workspace,scratch,C));
            std::string label="WY "+std::to_string(T)+" C="+std::to_string(C);
            metric(label+" output",y.read(),ref.read(),1e-4);
            metric(label+" state",state.read(),ref_state.read(),1e-4);
        }
    }
}

struct GdnInputs {
    int tokens;
    Buffer<float> qkv,z,a,b,al,dt,initial,tail,conv_weight,norm_weight;
    GdnInputs(int T,int layers):tokens(T),qkv(Size(T)*channels*layers),z(Size(T)*core_size*layers),
        a(Size(T)*heads*layers),b(a.size),al(heads*layers),dt(al.size),
        initial(state_size*layers),tail(tail_size*layers),conv_weight(4*channels*layers),norm_weight(width*layers) {
        fill(qkv,31,.5f); round(qkv); fill(z,32,.5f); fill(a,33,1,-2); fill(b,34);
        fill(al,35,.5f); fill(dt,36,.2f); fill(initial,37,.05f); fill(tail,38,.5f); round(tail);
        fill(conv_weight,39,.3f); fill(norm_weight,40,.2f,1);
    }
    tp::islands::GdnStateIsland island(int l,bool past,float* nt,float* ns,float* out,bool bf) const {
        return {qkv.at(Size(l)*tokens*channels),past ? tail.at(l*tail_size) : nullptr,
                past ? initial.at(l*state_size) : nullptr,a.at(l*tokens*heads),b.at(l*tokens*heads),
                al.at(l*heads),dt.at(l*heads),z.at(Size(l)*tokens*core_size),
                {conv_weight.at(l*4*channels)},{norm_weight.at(l*width)},nt,ns,out,1e-6f,bf};
    }
};
void island_checks(const tp::abi::DeviceSpec& dev) {
    GdnInputs in(1,1);
    Buffer<float> conv(channels), tail(tail_size),state(state_size),y(core_size),core(core_size),
                  ft(tail_size),fs(state_size),fy(core_size);
    // Deliberately use non-BF16 input and history to test rounding of the tail.
    fill(in.qkv,42); fill(in.tail,43,.3f);
    for (bool bf:{false,true}) {
        auto x=in.island(0,true,ft.ptr,fs.ptr,fy.ptr,bf);
        check(gdn::causal_conv1d(x.qkv,x.conv_weight,x.initial_tail,conv.ptr,tail.ptr,1,channels));
        if (bf) {
            round(conv); round(tail);
            Buffer<float> boundary(channels),boundary_tail(tail_size);
            check(gdn::causal_conv1d_bf16_boundary(x.qkv,x.conv_weight,x.initial_tail,boundary.ptr,
                                                   boundary_tail.ptr,1,channels));
            metric("Conv BF16 boundary output",boundary.read(),conv.read(),0,0,true);
            metric("Conv BF16 boundary tail",boundary_tail.read(),tail.read(),0,0,true);
        }
        gdn::Sequence seq{{1},conv.ptr,conv.at(2048),conv.at(4096),x.a,x.b,x.A_log,x.dt_bias,x.initial_state};
        serial(seq,core.ptr,state.ptr);
        check(gdn::gated_rmsnorm(core.ptr,x.z,x.norm_weight,y.ptr,heads,width,x.eps));
        check(tp::islands::gdn_state_island(x,tp::islands::select_gdn_island_tile(dev)));
        std::string label=bf ? "Island BF16" : "Island FP32";
        metric(label+" output",fy.read(),y.read(),1e-5);
        metric(label+" state",fs.read(),state.read(),1e-5);
        metric(label+" tail",ft.read(),tail.read(),0,0,true);
    }
}

struct TapeInputs {
    unsigned cap;
    Buffer<unsigned char> k,v;
    Buffer<__half> ks,vs;
    tp::abi::TapeView view;
    TapeInputs(unsigned n,int layers):cap(n),k(Size(n)*attn_layers*4*256),v(k.size),
        ks(Size(n)*attn_layers*4),vs(ks.size),view(tape::make_tape_view(k.ptr,v.ptr,ks.ptr,vs.ptr,n)) {
        Buffer<B> keys(Size(n)*4*256),values(keys.size);
        for (int l=0;l<layers;++l) {
            fill(keys,51+l,.7f); fill(values,61+l,.7f,.12f);
            check(tape::tape_append_kv_bf16(view,l,0,n,keys.ptr,values.ptr,nullptr));
        }
        check(cudaDeviceSynchronize());
    }
};

__device__ void compensated_add(float value,float& sum,float& correction) {
    float term=__fsub_rn(value,correction), next=__fadd_rn(sum,term);
    correction=__fsub_rn(__fsub_rn(next,sum),term);
    sum=next;
}
// Stable two-pass attention over independently read-back FP32 tape values.
// Each CTA has one query head/row and processes all of its causal context.
__global__ void reference_attention(const B* q,const float* k,const float* v,
    unsigned start,unsigned context,unsigned first_query,float* out) {
    unsigned row=blockIdx.x+first_query*16, qi=row/16, kh=(row%16)/4, d=threadIdx.x;
    unsigned limit=start+qi+1;
    extern __shared__ float scores[];
    __shared__ float peaks[256], weights_sum;
    float local_peak=-INFINITY;
    for (unsigned pos=d/32;pos<limit;pos+=8) {
        float score=0;
        for (unsigned j=d%32;j<256;j+=32) {
            score=fmaf(__bfloat162float(q[Size(row)*256+j]),k[(Size(pos)*4+kh)*256+j],score);
        }
        for (int stride=16;stride;stride/=2) score+=__shfl_down_sync(0xffffffff,score,stride);
        if (d%32==0) {
            scores[pos]=score*0.0625f;
            local_peak=fmaxf(local_peak,scores[pos]);
        }
    }
    peaks[d]=local_peak;
    __syncthreads();
    if (!d) {
        float peak=-INFINITY, sum=0, correction=0;
        for (int i=0;i<256;i+=32) peak=fmaxf(peak,peaks[i]);
        for (unsigned pos=0;pos<limit;++pos) {
            scores[pos]=expf(scores[pos]-peak);
            compensated_add(scores[pos],sum,correction);
        }
        weights_sum=sum;
    }
    __syncthreads();
    float sum=0, correction=0;
    for (unsigned pos=0;pos<limit && pos<context;++pos)
        compensated_add(scores[pos]*v[(Size(pos)*4+kh)*256+d],sum,correction);
    out[Size(blockIdx.x)*256+d]=sum/weights_sum;
}
void attention_checks(const tp::abi::DeviceSpec& dev) {
    TapeInputs tape_data(5563,1);
    Buffer<float> keys(Size(tape_data.cap)*1024),values(keys.size);
    check(tape::tape_read_kv_fp32(tape_data.view,0,0,tape_data.cap,keys.ptr,values.ptr,nullptr));
    for (auto cfg:{std::pair{923u,0u},std::pair{923u,257u},std::pair{1u,922u},
                   std::pair{1u,5562u},std::pair{1u,62u},std::pair{7u,915u}}) {
        auto [n,start]=cfg;
        unsigned context=n+start;
        Buffer<B> q(Size(n)*4096),out(q.size);
        Buffer<float> ref(q.size);
        Buffer<unsigned char> ws(tape::tape_gqa_workspace_bytes(dev,n,context));
        fill(q,71,1.3f);
        check(tape::tape_gqa_attention_bf16(tape_data.view,dev,{ws.ptr,ws.size},0,q.ptr,out.ptr,n,start,context,nullptr));
        reference_attention<<<n*16,256,context*sizeof(float)>>>(q.ptr,keys.ptr,values.ptr,start,context,0,ref.ptr);
        check(cudaGetLastError());
        const auto result=out.read();
        std::vector<float> fp32(result.size());
        std::transform(result.begin(),result.end(),fp32.begin(),[](B x){ return __bfloat162float(x); });
        metric("FP8 q="+std::to_string(n)+" start="+std::to_string(start),fp32,ref.read(),.004,.004,false,true);
    }
    // The larger query tile is benchmarked at full length. Check selected
    // rows at the beginning, middle and ragged end against the same reference.
    constexpr unsigned long_query=5306,long_start=257;
    Buffer<B> q(Size(long_query)*4096),out(q.size);
    Buffer<unsigned char> ws(tape::tape_gqa_workspace_bytes(dev,long_query,tape_data.cap));
    Buffer<float> ref(4096);
    fill(q,72,1.3f);
    check(tape::tape_gqa_attention_bf16(tape_data.view,dev,{ws.ptr,ws.size},0,q.ptr,out.ptr,
                                        long_query,long_start,tape_data.cap,nullptr));
    for (unsigned qi:{0u,long_query/2,long_query-1}) {
        reference_attention<<<16,256,tape_data.cap*sizeof(float)>>>(q.ptr,keys.ptr,values.ptr,
                                                                    long_start,tape_data.cap,qi,ref.ptr);
        check(cudaGetLastError());
        std::vector<B> result(4096);
        check(cudaMemcpy(result.data(),out.at(Size(qi)*4096),4096*sizeof(B),cudaMemcpyDeviceToHost));
        std::vector<float> fp32(4096);
        std::transform(result.begin(),result.end(),fp32.begin(),[](B x){ return __bfloat162float(x); });
        metric("FP8 long prefill row "+std::to_string(qi),fp32,ref.read(),.004,.004,false,true);
    }
}

std::size_t free_memory() {
    std::size_t free=0,total=0;
    check(cudaMemGetInfo(&free,&total));
    return free;
}

template<class Run> void benchmark(const std::string& name,int iterations,double limit,Run run,bool stretch=false) {
    cudaEvent_t begin{},end{};
    check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
    for (int i=0;i<3;++i) run();
    check(cudaDeviceSynchronize());
    const auto before=free_memory();
    check(cudaEventRecord(begin));
    for (int i=0;i<iterations;++i) run();
    check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
    const auto after=free_memory();
    float elapsed=0;
    check(cudaEventElapsedTime(&elapsed,begin,end));
    check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
    const double average=elapsed/iterations;
    bool within_limit=limit==0 || average<=limit;
    bool ok=before==after && (stretch || within_limit);
    passed &= ok;
    std::cout<<std::left<<std::setw(36)<<name<<std::right<<std::fixed<<std::setprecision(4)
             <<std::setw(12)<<average<<std::setw(12)<<limit<<std::setw(12)
             <<(static_cast<long long>(after)-static_cast<long long>(before))<<"  "
             <<(!ok ? "FAIL" : !within_limit ? "STRETCH MISS" : "PASS")<<'\n';
}

void bench_gdn(const tp::abi::DeviceSpec& dev,int T,double limit) {
    GdnInputs inputs(T,gdn_layers);
    gdn::Shape shape{T,16,heads,width,width,channels,channels,channels};
    Buffer<unsigned char> work(T>8 ? scan::workspace_bytes(shape,32) : gdn::workspace_bytes(shape));
    Buffer<float> conv(Size(T)*channels),core(Size(T)*core_size),
                  output(core.size*gdn_layers),state(state_size*gdn_layers),tail(tail_size*gdn_layers);
    for (bool past:{false,true}) {
        auto run=[&] {
            for (int l=0;l<gdn_layers;++l) {
                auto x=inputs.island(l,past,tail.at(l*tail_size),state.at(l*state_size),
                                     output.at(Size(l)*T*core_size),true);
                if (T==1) {
                    check(tp::islands::gdn_state_island(x,tp::islands::select_gdn_island_tile(dev)));
                } else {
                    check(gdn::causal_conv1d_bf16_boundary(x.qkv,x.conv_weight,x.initial_tail,
                                                           conv.ptr,x.final_tail,T,channels));
                    gdn::Sequence seq{shape,conv.ptr,conv.at(2048),conv.at(4096),x.a,x.b,x.A_log,x.dt_bias,x.initial_state};
                    if (T<=8) check(gdn::sequential(seq,core.ptr,x.final_state,work.ptr,work.size));
                    else check(scan::chunkwise(seq,core.ptr,x.final_state,work.ptr,work.size,32));
                    check(gdn::gated_rmsnorm(core.ptr,x.z,x.norm_weight,x.output,T*heads,width,x.eps));
                }
            }
        };
        benchmark("24L GDN T="+std::to_string(T)+(past?" past":" zero"),T>8?5:30,limit,run);
    }
}

void bench_attention(const tp::abi::DeviceSpec& dev,unsigned n,unsigned context,unsigned past,double limit,bool stretch=false) {
    TapeInputs inputs(context,attn_layers);
    Buffer<B> q(Size(n)*4096*attn_layers),out(q.size);
    Buffer<unsigned char> ws(tape::tape_gqa_workspace_bytes(dev,n,context));
    fill(q,81,1.1f);
    auto run=[&] {
        for (unsigned l=0;l<attn_layers;++l)
            check(tape::tape_gqa_attention_bf16(inputs.view,dev,{ws.ptr,ws.size},l,
                q.at(Size(l)*n*4096),out.at(Size(l)*n*4096),n,past,context,nullptr));
    };
    benchmark("8L FP8 q="+std::to_string(n)+" ctx="+std::to_string(context)+" past="+std::to_string(past),
              n>=5000?3:n>=8?8:30,limit,run,stretch);
}
}

int main() {
    try {
        cudaDeviceProp gpu{};
        int ordinal=0;
        check(cudaGetDevice(&ordinal)); check(cudaGetDeviceProperties(&gpu,ordinal));
        tp::abi::DeviceSpec dev{};
        dev.sm_arch=gpu.major*10+gpu.minor;
        dev.sm_count=gpu.multiProcessorCount;
        dev.max_smem_per_block=gpu.sharedMemPerBlock;
        std::cout<<gpu.name<<" | "<<dev.sm_count<<" SMs\n"
                 <<"Numerical case                              rel_l2         max_abs  Gate\n";
        convolution_checks();
        recurrence_checks();
        island_checks(dev);
        attention_checks(dev);
        std::cout<<"Latency case                             Mean ms    Limit ms  VRAM delta  Gate\n";
        bench_gdn(dev,1,2);
        bench_gdn(dev,8,4);
        bench_gdn(dev,923,45);
        bench_attention(dev,923,923,0,15);
        bench_attention(dev,923,1180,257,15);
        bench_attention(dev,5563,5563,0,130,true);
        bench_attention(dev,5563,5820,257,130,true);
        bench_attention(dev,1,923,922,0);
        bench_attention(dev,1,5563,5562,0);
        bench_attention(dev,1,1,0,0);
        return passed ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr<<"M6 sequence benchmark: "<<e.what()<<'\n';
        return 1;
    }
}
