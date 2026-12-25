#include "cortex/tape/fp8_tape.hpp"
#include "core/host/device_probe.hpp"
#include "oracle/fixture/fixture_reader.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using U = std::uint64_t;
namespace tape = tp::cortex::tape;
constexpr U capacity=262144, payload_bytes=U{1}<<32, scale_bytes=U{1}<<25;
constexpr std::array<unsigned,6> positions={0,1,131071,131072,262142,262143};
constexpr unsigned causal_positions[]={2040,2043,2047,4088,4091,4095,8184,8187,8191,
    16376,16379,16383,32760,32763,32767};
void require(bool yes, const std::string& message) { if (!yes) throw std::runtime_error(message); }
void check(cudaError_t s) { require(s==cudaSuccess,cudaGetErrorString(s)); }
void check(const tp::host::Status& s) { require(s.ok(),s.message()); }
void sync() { check(cudaDeviceSynchronize()); }
struct Buffer {
    void* data=nullptr; U bytes;
    explicit Buffer(U n):bytes(n) { check(cudaMalloc(&data,static_cast<std::size_t>(n))); }
    ~Buffer() { if (data) cudaFree(data); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    template<class T> T* ptr(U offset=0) const { return reinterpret_cast<T*>(static_cast<unsigned char*>(data)+offset); }
};
template<class T> void upload(T* dst,const std::vector<T>& src) {
    check(cudaMemcpy(dst,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> std::vector<T> download(const T* src,U n) {
    std::vector<T> result(n); check(cudaMemcpy(result.data(),src,n*sizeof(T),cudaMemcpyDeviceToHost)); return result;
}
std::size_t free_memory() { sync(); std::size_t f=0,total=0; check(cudaMemGetInfo(&f,&total)); return f; }
U allocation_checks=0;
void unchanged(std::size_t before) { require(free_memory()==before,"GPU memory changed across runtime calls"); ++allocation_checks; }
float decode(unsigned b) {
    const unsigned e=(b>>3)&15,m=b&7;
    const float x=(b&127)==127 ? std::numeric_limits<float>::quiet_NaN() : e==0 ? float(m)/512.0f : std::ldexp(1.0f+float(m)/8.0f,int(e)-7);
    return std::copysign(x,(b&128) ? -1.0f : 1.0f);
}
unsigned char encode(float x) {
    const float a=std::min(std::fabs(x),448.0f); unsigned best=0; float distance=std::numeric_limits<float>::infinity();
    for (unsigned b=0;b<127;++b) {
        const float d=std::fabs(a-decode(b));
        if (d<distance || (d==distance && !(b&1))) { best=b; distance=d; }
    }
    return static_cast<unsigned char>(best | (std::signbit(x) ? 128 : 0));
}
struct Quantized { std::vector<unsigned char> raw; std::vector<__half> scales; std::vector<float> values; };
Quantized quantize(const std::vector<float>& input) {
    Quantized r; r.raw.resize(input.size()); r.values.resize(input.size()); r.scales.resize(input.size()/256);
    for (U row=0;row<r.scales.size();++row) {
        float amax=0; for (U d=0;d<256;++d) amax=std::max(amax,std::fabs(input[row*256+d]));
        r.scales[row]=__float2half_rn(amax==0 ? 1.0f : std::max(amax/448.0f,0x1p-24f));
        const float scale=__half2float(r.scales[row]);
        for (U d=0;d<256;++d) {
            const U i=row*256+d; r.raw[i]=encode(input[i]/scale); r.values[i]=decode(r.raw[i])*scale;
        }
    }
    return r;
}
std::vector<float> floats(const std::vector<__nv_bfloat16>& a) {
    std::vector<float> r(a.size()); for (U i=0;i<a.size();++i) r[i]=__bfloat162float(a[i]); return r;
}
U bit_checks=0;
template<class T> void exact(const std::vector<T>& actual,const void* expected,U bytes,const std::string& label) {
    require(actual.size()*sizeof(T)==bytes,"size mismatch: "+label);
    const auto* a=reinterpret_cast<const unsigned char*>(actual.data());
    const auto* b=static_cast<const unsigned char*>(expected);
    for (U i=0;i<bytes;++i) require(a[i]==b[i],label+" mismatch byte "+std::to_string(i));
    bit_checks+=bytes*8;
}
void check_rows(const tp::abi::TapeView& t,unsigned layer,unsigned start,unsigned n,
    const Quantized& expected,Buffer& k,Buffer& v) {
    for (unsigned which=0;which<2;++which) {
        for (U row=0;row<U{n}*4;++row) {
            const U s=(U{layer}*4+row%4)*U{t.capacity}+U{start}+row/4;
            const auto bytes=download(reinterpret_cast<const unsigned char*>(which ? t.values : t.keys)+s*256,256);
            exact(bytes,expected.raw.data()+row*256,256,"FP8 bytes");
            const auto scales=download(reinterpret_cast<const __half*>(which ? t.value_scales : t.key_scales)+s,1);
            exact(scales,expected.scales.data()+row,2,"FP16 scale");
        }
    }
    check(tape::tape_read_kv_fp32(t,layer,start,n,k.ptr<float>(),v.ptr<float>(),nullptr));
    for (const Buffer* b:{&k,&v}) exact(download(b->ptr<float>(),U{n}*1024),expected.values.data(),U{n}*1024*4,"FP32 read");
    check(tape::tape_read_kv_bf16(t,layer,start,n,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),nullptr));
    std::vector<__nv_bfloat16> bf(expected.values.size());
    for (U i=0;i<bf.size();++i) bf[i]=__float2bfloat16_rn(expected.values[i]);
    for (const Buffer* b:{&k,&v}) exact(download(b->ptr<__nv_bfloat16>(),bf.size()),bf.data(),bf.size()*2,"BF16 read");
}
void fixture_test(const tp::abi::TapeView& t,const std::filesystem::path& path,Buffer& k,Buffer& v) {
    tp::oracle::FixtureReader fixture(path);
    const auto input=fixture.payload("input");
    require(fixture.tensor("input").dims==std::array<U,4>{3,4,256,0},"unexpected fixture shape");
    check(cudaMemcpy(k.data,input.data(),input.size(),cudaMemcpyHostToDevice));
    check(tape::tape_append_kv_fp32(t,0,0,3,k.ptr<float>(),k.ptr<float>(),nullptr));
    for (unsigned which=0;which<2;++which) {
        for (U row=0;row<12;++row) {
            const U s=(row%4)*U{t.capacity}+row/4;
            auto raw=download(reinterpret_cast<const unsigned char*>(which ? t.values : t.keys)+s*256,256);
            exact(raw,fixture.payload("quantized").data()+row*256,256,"fixture quantized");
            auto scales=download(reinterpret_cast<const __half*>(which ? t.value_scales : t.key_scales)+s,1);
            exact(scales,fixture.payload("scales").data()+row*2,2,"fixture scales");
        }
    }
    check(tape::tape_read_kv_fp32(t,0,0,3,k.ptr<float>(),v.ptr<float>(),nullptr));
    for (const Buffer* b:{&k,&v}) exact(download(b->ptr<float>(),3072),fixture.payload("dequantized").data(),12288,"fixture dequantized");
    check(tape::tape_read_kv_bf16(t,0,0,3,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),nullptr));
    // NumPy fixture stores BF16-rounded values in FP32 containers.
    const auto expected=fixture.payload("dequantized_bf16");
    require(expected.size()==12288,"unexpected BF16 fixture representation");
    for (const Buffer* b:{&k,&v}) {
        const auto actual=floats(download(b->ptr<__nv_bfloat16>(),3072));
        exact(actual,expected.data(),expected.size(),"fixture dequantized_bf16");
    }
    std::cout<<"O3 fixture: quantized/scales/FP32/BF16 0-bit difference (K and V)\n";
}
// Per-row anchor 448 keeps scale exactly 1; exhaust every FP8 midpoint,
// adjacent FP32 values, signs, signed zero, underflow, and saturation.
void rounding_test(const tp::abi::TapeView& t,Buffer& k,Buffer& v) {
    std::vector<float> cases={0.0f,-0.0f,1.e-30f,-1.e-30f,448.0f,-448.0f};
    for (unsigned b=0;b<126;++b) {
        const float mid=(decode(b)+decode(b+1))*0.5f;
        for (float x:{std::nextafter(mid,0.0f),mid,std::nextafter(mid,448.0f)}) { cases.push_back(x); cases.push_back(-x); }
    }
    const U n=(cases.size()+254)/255;
    std::vector<float> input(n*4*256,0.0f);
    for (U row=0;row<n*4;++row) {
        input[row*256+255]=448.0f;
        for (U d=0;d<255;++d) input[row*256+d]=cases[(row*255+d)%cases.size()];
    }
    // Extra rows exercise the minimum scale, rounded scale, and saturation
    // caused by a rounded-down FP16 scale (without changing the anchor rows).
    for (float factor:{0x1p-24f,0.001f,1.0001f}) {
        for (U i=0;i<input.size();++i) input[i]=cases[i%cases.size()]*factor;
        upload(k.ptr<float>(),input);
        check(tape::tape_append_kv_fp32(t,1,0,static_cast<unsigned>(n),k.ptr<float>(),k.ptr<float>(),nullptr));
        check_rows(t,1,0,static_cast<unsigned>(n),quantize(input),k,v);
    }
    for (U row=0;row<n*4;++row) {
        input[row*256+255]=448.0f;
        for (U d=0;d<255;++d) input[row*256+d]=cases[(row*255+d)%cases.size()];
    }
    upload(k.ptr<float>(),input);
    check(tape::tape_append_kv_fp32(t,1,0,static_cast<unsigned>(n),k.ptr<float>(),k.ptr<float>(),nullptr));
    check_rows(t,1,0,static_cast<unsigned>(n),quantize(input),k,v);
    std::cout<<"FP8 midpoint/sign/subnormal/scale rounding: exact\n";
}
__global__ void initialize_scales(__half* p,U count) {
    for (U i=U{blockIdx.x}*U{blockDim.x}+U{threadIdx.x};i<count;i+=U{gridDim.x}*U{blockDim.x}) p[i]=__float2half_rn(1.0f);
}
__global__ void initialize_values(unsigned char* p,U count,U cap) {
    for (U i=U{blockIdx.x}*U{blockDim.x}+U{threadIdx.x};i<count;i+=U{gridDim.x}*U{blockDim.x}) {
        const U d=i%256, head=(i/256/cap)%4, layer=i/256/cap/4;
        p[i]=static_cast<unsigned char>(32+(d+head*3+layer*5)%16);
    }
}
void initialize(const tp::abi::TapeView& t,const tp::abi::DeviceSpec& dev) {
    check(cudaMemset(reinterpret_cast<void*>(t.keys),0,payload_bytes/2));
    initialize_values<<<dev.sm_count*4,256>>>(reinterpret_cast<unsigned char*>(t.values),payload_bytes/2,t.capacity);
    initialize_scales<<<dev.sm_count*4,256>>>(reinterpret_cast<__half*>(t.key_scales),scale_bytes/4);
    initialize_scales<<<dev.sm_count*4,256>>>(reinterpret_cast<__half*>(t.value_scales),scale_bytes/4);
    check(cudaGetLastError()); sync();
}
std::vector<__nv_bfloat16> signal(unsigned layer,unsigned pi) {
    std::vector<__nv_bfloat16> r(1024);
    for (U h=0;h<4;++h) for (U d=0;d<256;++d) {
        // Unique BF16 rows across all 192 (layer, head, position) tuples.
        float x=d==0 ? 32.0f+float(layer)*2+float(h)*0.5f+float(pi)*0.25f :
            float(int((d*13+U{layer}*31+h*7+U{pi}*17)%127)-63)/64.0f;
        r[h*256+d]=__float2bfloat16_rn(x);
    }
    return r;
}
void write_signals(const tp::abi::TapeView& t,Buffer& k,bool verify,Buffer& v) {
    const U before_bits=bit_checks;
    for (unsigned layer=0;layer<8;++layer) for (unsigned pi=0;pi<positions.size();++pi) {
        const auto input=signal(layer,pi); upload(k.ptr<__nv_bfloat16>(),input);
        check(tape::tape_append_kv_bf16(t,layer,positions[pi],1,k.ptr<__nv_bfloat16>(),k.ptr<__nv_bfloat16>(),nullptr));
    }
    // Read only after *all* writes: catches aliasing between any rows/layers.
    if (verify) for (unsigned layer=0;layer<8;++layer) for (unsigned pi=0;pi<positions.size();++pi)
        check_rows(t,layer,positions[pi],1,quantize(floats(signal(layer,pi))),k,v);
    if (verify) std::cout<<"256K boundary stress: 8 layers x 4 heads x 6 positions x K/V = 384 rows; "
        <<(bit_checks-before_bits)<<" bits compared, 0 differences\n";
}
void guards(const Buffer& payload,const Buffer& scales) {
    U count=0;
    for (const Buffer* b:{&payload,&scales}) for (U off:{U{0},b->bytes-256}) {
        auto data=download(b->ptr<unsigned char>(off),256);
        for (unsigned char x:data) { require(x==0xa5,"canary corrupted"); ++count; }
    }
    require(count==1024,"guard coverage");
    std::cout<<"Canaries: "<<count<<"/1024 bytes intact\n";
}
void rejection_tests(const tp::abi::TapeView& t,Buffer& k,Buffer& v,const tp::abi::DeviceSpec& dev) {
    U rejects=0;
    for (const auto args:std::array<std::array<unsigned,3>,4>{{{0,262144,1},{0,262143,2},{0,0xffffffffu,2},{8,0,1}}}) {
        const auto [l,s,n]=args;
        for (auto status:{tape::tape_append_kv_bf16(t,l,s,n,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),nullptr),
                          tape::tape_append_kv_fp32(t,l,s,n,k.ptr<float>(),v.ptr<float>(),nullptr),
                          tape::tape_read_kv_bf16(t,l,s,n,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),nullptr),
                          tape::tape_read_kv_fp32(t,l,s,n,k.ptr<float>(),v.ptr<float>(),nullptr)}) {
            require(status.code()==tp::host::StatusCode::kInvalidArgument,"IO bounds accepted"); ++rejects;
        }
    }
    const tape::TapeAttentionWorkspace w{k.data,k.bytes};
    for (const auto args:std::array<std::array<unsigned,4>,6>{{{0,1,0,0},{0,1,0,262145},{0,4,31,32},{8,1,0,1},{0,2,0xffffffffu,32},{0,0,0,1}}}) {
        const auto [l,n,s,c]=args;
        require(tape::tape_gqa_attention_bf16(t,dev,w,l,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),n,s,c,nullptr).code()==tp::host::StatusCode::kInvalidArgument,"attention bounds accepted"); ++rejects;
    }
    auto bad=t; bad.layer_stride=0; require(!tape::validate_tape_view(bad).ok(),"bad stride accepted");
    bad=t; bad.capacity=262145; require(!tape::validate_tape_view(bad).ok(),"bad capacity accepted");
    bad=t; bad.values=bad.keys; require(!tape::validate_tape_view(bad).ok(),"overlap accepted");
    std::cout<<"Bounds rejection: "<<rejects<<"/22 calls rejected; invalid view checks passed\n";
}
void workspace_tests(const tp::abi::DeviceSpec& dev) {
    for (unsigned ctx:{1u,32u,64u,256u,257u,131080u,262144u}) for (unsigned maxq:{1u,4u,8u,16u,32u,64u}) {
        if (maxq>ctx) continue;
        const U size=tape::tape_gqa_workspace_bytes(dev,maxq,ctx);
        for (U q=1;q<=maxq;++q) for (U c:{q,U{ctx}}) {
            const U legacy=std::min((c+255)/256,std::max(U{1},(U{dev.sm_count}*8+q*16-1)/(q*16)));
            const U split=q<=8 && c>128?std::min((c+63)/64,(U{dev.sm_count}*24+q*4-1)/(q*4)):1;
            require(size>=q*16*std::max(legacy,split)*258*sizeof(float),"workspace bound underestimated");
        }
    }
    require(tape::tape_gqa_workspace_bytes(dev,16,64)>=U{16}*16*258*4,"small-context workspace regression");
    std::cout<<"Workspace bounds: decode/prefill through q_len=64 verified\n";
}
struct Metrics { double max_abs=0,rel_l2=0,cosine=0; };
Metrics metrics(const std::vector<float>& a,const std::vector<float>& b) {
    double aa=0,bb=0,ab=0,err=0; Metrics r;
    for (U i=0;i<a.size();++i) { const double x=a[i],y=b[i],d=x-y; r.max_abs=std::max(r.max_abs,std::fabs(d)); aa+=x*x; bb+=y*y; ab+=x*y; err+=d*d; }
    r.rel_l2=std::sqrt(err/bb); r.cosine=ab/std::sqrt(aa*bb); return r;
}
// Independent CPU stable two-pass FP32 softmax over dequantized host rows.
// Long contexts aggregate identical background rows by their multiplicity,
// avoiding a multi-GB CPU copy without omitting their softmax contribution.
std::vector<float> reference(const std::vector<float>& q,unsigned qlen,unsigned start,unsigned ctx,
    unsigned layer,const Quantized* dense) {
    std::vector<unsigned> sparse_positions(positions.begin(),positions.end());
    sparse_positions.insert(sparse_positions.end(),std::begin(causal_positions),std::end(causal_positions));
    std::vector<Quantized> signals;
    if (!dense) for (unsigned pi=0;pi<sparse_positions.size();++pi)
        signals.push_back(quantize(floats(signal(layer,pi))));
    std::vector<float> out(U{qlen}*16*256);
    for (U qi=0;qi<qlen;++qi) for (U head=0;head<16;++head) {
        const U limit=std::min(U{ctx},U{start}+qi+1),kh=head/4;
        std::vector<float> logits,weights;
        std::vector<const float*> rows;
        float m=0; U background=limit;
        for (U pos=0;pos<(dense ? limit : sparse_positions.size());++pos) {
            if (!dense && sparse_positions[pos]>=limit) continue;
            const float* key=dense ? dense->values.data()+(pos*4+kh)*256 : signals[pos].values.data()+kh*256;
            float dot=0; for (U d=0;d<256;++d) dot+=q[(qi*16+head)*256+d]*key[d];
            logits.push_back(dot*0.0625f); rows.push_back(key); m=std::max(m,logits.back());
            if (!dense) --background;
        }
        const float bg_weight=dense ? 0.0f : std::exp(-m)*float(background);
        float l=bg_weight;
        for (float dot:logits) { weights.push_back(std::exp(dot-m)); l+=weights.back(); }
        for (U d=0;d<256;++d) {
            float acc=bg_weight*decode(32+(d+kh*3+U{layer}*5)%16);
            for (U row=0;row<rows.size();++row) acc+=weights[row]*rows[row][d];
            out[(qi*16+head)*256+d]=acc/l;
        }
    }
    return out;
}
void attention_test(const tp::abi::TapeView& t,const tp::abi::DeviceSpec& dev,
    Buffer& k,Buffer& v,unsigned ctx,unsigned qlen,unsigned layer,bool long_context,unsigned future=0) {
    Quantized dense;
    if (!long_context) {
        std::vector<__nv_bfloat16> input(U{ctx}*1024);
        for (U pos=0;pos<ctx;++pos) for (U h=0;h<4;++h) for (U d=0;d<256;++d) {
            float x=std::sin(float(pos*31+h*17+d*3)*0.013f)*0.7f+float(h)*0.04f;
            input[(pos*4+h)*256+d]=__float2bfloat16_rn(x);
        }
        dense=quantize(floats(input)); upload(k.ptr<__nv_bfloat16>(),input);
        check(tape::tape_append_kv_bf16(t,layer,0,ctx,k.ptr<__nv_bfloat16>(),k.ptr<__nv_bfloat16>(),nullptr));
    }
    const unsigned start=ctx-qlen-future;
    std::vector<__nv_bfloat16> q(U{qlen}*16*256);
    for (U qi=0;qi<qlen;++qi) for (U h=0;h<16;++h) for (U d=0;d<256;++d) {
        const float x=long_context ? (d==0 ? 5.0f+float(h)*0.03125f : float(int((d+h+qi)%7)-3)*0.015625f) : std::cos(float(qi*7+h*13+d)*0.031f);
        q[(qi*16+h)*256+d]=__float2bfloat16_rn(x);
    }
    require(q.size()*sizeof(__nv_bfloat16)<=k.bytes && q.size()*sizeof(__nv_bfloat16)<=v.bytes,"query/output buffer capacity");
    upload(k.ptr<__nv_bfloat16>(),q);
    Buffer workspace(tape::tape_gqa_workspace_bytes(dev,qlen,ctx)+512);
    check(cudaMemset(workspace.data,0xa5,workspace.bytes));
    tape::TapeAttentionWorkspace w{workspace.ptr<unsigned char>(256),workspace.bytes-512};
    // Warm lazy CUDA module loading before recording free VRAM.
    check(tape::tape_gqa_attention_bf16(t,dev,w,layer,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),qlen,start,ctx,nullptr)); sync();
    const auto before=free_memory();
    check(tape::tape_gqa_attention_bf16(t,dev,w,layer,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),qlen,start,ctx,nullptr));
    unchanged(before);
    const auto result=floats(download(v.ptr<__nv_bfloat16>(),q.size()));
    const auto expected=reference(floats(q),qlen,start,ctx,layer,long_context ? nullptr : &dense);
    const auto m=metrics(result,expected);
    float reference_peak=0; unsigned max_bf16_ulp=0;
    auto ordered_bf16=[](float x) {
        const auto bf=__float2bfloat16_rn(x); std::uint16_t bits=0;
        std::memcpy(&bits,&bf,sizeof(bits));
        return (bits&0x8000) ? 0x8000-int(bits&0x7fff) : 0x8000+int(bits);
    };
    for (U i=0;i<expected.size();++i) {
        reference_peak=std::max(reference_peak,std::fabs(expected[i]));
        max_bf16_ulp=std::max(max_bf16_ulp,static_cast<unsigned>(std::abs(ordered_bf16(result[i])-ordered_bf16(expected[i]))));
    }
    for (U i=0;i<expected.size();++i) {
        // Cancellation near zero can magnify FP32 dot-product differences in
        // ULP units. Include a 1e-6-of-peak FP32 floor in the per-element check.
        const auto bf=__float2bfloat16_rn(expected[i]); std::uint16_t bits=0;
        std::memcpy(&bits,&bf,sizeof(bits));
        const float ulp=std::ldexp(1.0f,std::max(-126,int((bits>>7)&255)-127)-7);
        require(std::fabs(result[i]-__bfloat162float(bf))<=ulp+1.e-6f*reference_peak,"BF16 component accuracy index="+std::to_string(i)+" actual="+std::to_string(result[i])+" reference="+std::to_string(expected[i]));
    }
    std::cout<<"Attention ctx="<<ctx<<" q_len="<<qlen<<" start="<<start<<" layer="<<layer
        <<" max_abs="<<m.max_abs<<" rel_l2="<<m.rel_l2<<" cosine="<<m.cosine
        <<" max_bf16_ulp="<<max_bf16_ulp<<" allocation_delta=0 B\n";
    // BF16 output has a relative rounding floor; use a stricter-than-O2
    // magnitude-scaled bound and additionally check every rounded component.
    require(m.max_abs<=0.004*reference_peak && m.rel_l2<=0.004 && m.cosine>=0.99999,"attention accuracy");
    for (U off:{U{0},workspace.bytes-256}) for (auto byte:download(workspace.ptr<unsigned char>(off),256)) require(byte==0xa5,"workspace canary corrupted");
    if (qlen==8 && (ctx==4096 || ctx==16384 || ctx==32768)) {
        cudaEvent_t begin{},end{};
        check(cudaEventCreate(&begin)); check(cudaEventCreate(&end));
        auto tiled=w; tiled.split8_from=ctx+1;
        auto run=[&](tape::TapeAttentionWorkspace workspace) {
            check(tape::tape_gqa_attention_bf16(t,dev,workspace,layer,k.ptr<__nv_bfloat16>(),
                v.ptr<__nv_bfloat16>(),qlen,start,ctx,nullptr));
        };
        run(tiled); sync();
        const auto benchmark_before=free_memory();
        std::array<float,5> tiled_times{},split_times{};
        for (unsigned trial=0;trial<tiled_times.size();++trial) {
            for (bool split:{false,true}) {
                check(cudaEventRecord(begin));
                for (unsigned i=0;i<20;++i) run(split?w:tiled);
                check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
                auto& ms=split?split_times[trial]:tiled_times[trial];
                check(cudaEventElapsedTime(&ms,begin,end));
            }
        }
        unchanged(benchmark_before);
        std::sort(tiled_times.begin(),tiled_times.end());
        std::sort(split_times.begin(),split_times.end());
        std::cout<<"M14 q_len=8 ctx="<<ctx<<" tiled_us="<<tiled_times[2]*50<<" split_us="<<split_times[2]*50<<'\n';
        check(cudaEventDestroy(begin)); check(cudaEventDestroy(end));
    }
    auto insufficient=w; insufficient.bytes=0;
    require(!tape::tape_gqa_attention_bf16(t,dev,insufficient,layer,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),qlen,start,ctx,nullptr).ok(),"undersized workspace accepted");
}
}
int main(int argc,char** argv) {
    try {
        require(argc==2,"usage: m2_tape_stress /path/to/trap_fp8_kv.tpfixture");
        tp::abi::DeviceSpec dev{}; check(tp::host::probe_device(0,dev));
        std::cout<<std::setprecision(12)<<tp::host::format_device_spec(dev)<<'\n';
        require(dev.sm_arch>=80,"sm_80+ required");
        // The IO buffers also fit 256 dense BF16 KV rows for the short-context tests.
        constexpr U io_bytes=std::max(U{68}*4*256*sizeof(float),U{64}*16*256*sizeof(__nv_bfloat16));
        Buffer payload(payload_bytes+512),scales(scale_bytes+512),k(io_bytes),v(io_bytes);
        for (Buffer* b:{&payload,&scales}) {
            check(cudaMemset(b->data,0xa5,256)); check(cudaMemset(b->ptr<unsigned char>(b->bytes-256),0xa5,256));
        }
        const auto t=tape::make_tape_view(payload.ptr<unsigned char>(256),payload.ptr<unsigned char>(256+payload_bytes/2),
            scales.ptr<unsigned char>(256),scales.ptr<unsigned char>(256+scale_bytes/2),capacity);
        check(tape::validate_tape_view(t));
        std::cout<<"Full tape: capacity="<<capacity<<" K="<<payload_bytes/2<<" B V="<<payload_bytes/2
            <<" B scales="<<scale_bytes<<" B guards=1024 B\n";
        fixture_test(t,argv[1],k,v); rounding_test(t,k,v);
        initialize(t,dev); write_signals(t,k,true,v);
        rejection_tests(t,k,v,dev); workspace_tests(dev); guards(payload,scales);
        // All four IO template instantiations have now been warmed.
        const auto before=free_memory();
        const auto input=signal(7,5); upload(k.ptr<__nv_bfloat16>(),input);
        check(tape::tape_append_kv_bf16(t,7,262143,1,k.ptr<__nv_bfloat16>(),k.ptr<__nv_bfloat16>(),nullptr));
        check(tape::tape_read_kv_bf16(t,7,262143,1,k.ptr<__nv_bfloat16>(),v.ptr<__nv_bfloat16>(),nullptr));
        const auto f=floats(input); upload(k.ptr<float>(),f);
        check(tape::tape_append_kv_fp32(t,7,262143,1,k.ptr<float>(),k.ptr<float>(),nullptr));
        check(tape::tape_read_kv_fp32(t,7,262143,1,k.ptr<float>(),v.ptr<float>(),nullptr)); unchanged(before);
        attention_test(t,dev,k,v,64,1,2,false);
        attention_test(t,dev,k,v,68,4,2,false);
        attention_test(t,dev,k,v,32,16,2,false);
        attention_test(t,dev,k,v,64,32,2,false);
        attention_test(t,dev,k,v,68,64,2,false);
        for (unsigned qlen:{1u,2u,4u,7u,8u,9u,16u})
            for (unsigned ctx:{128u,256u}) attention_test(t,dev,k,v,ctx,qlen,2,false);
        initialize(t,dev); write_signals(t,k,false,v);
        for (unsigned i=0;i<std::size(causal_positions);++i) {
            upload(k.ptr<__nv_bfloat16>(),signal(7,positions.size()+i));
            check(tape::tape_append_kv_bf16(t,7,causal_positions[i],1,k.ptr<__nv_bfloat16>(),k.ptr<__nv_bfloat16>(),nullptr));
        }
        for (unsigned ctx:{2048u,4096u,8192u,16384u,32768u})
            attention_test(t,dev,k,v,ctx,8,7,true,2);
        for (unsigned ctx:{131080u,262144u}) for (unsigned qlen:{1u,4u}) attention_test(t,dev,k,v,ctx,qlen,7,true);
        attention_test(t,dev,k,v,262144,8,7,true);
        guards(payload,scales);
        std::cout<<"PASS: exact_bits_compared="<<bit_checks<<" allocation_checks="<<allocation_checks
            <<" (all 0 B delta), 29 attention cases, 256K tape and all canaries intact\n";
        return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
