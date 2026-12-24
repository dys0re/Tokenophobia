#include "cortex/mtp/mtp_head.hpp"
#include "cortex/ops/norm/norm_ops.hpp"
#include "cortex/ops/rope/rope_ops.hpp"
#include <array>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace tp::cortex {
namespace {
using host::Status;
using host::StatusCode;
// Strict small JSON parser: no dependencies, duplicate keys and malformed input
// rejected. Header sizes, tensor names, shapes, ranges and overlaps checked below.
struct Json {
    std::map<std::string,Json> object;
    std::vector<Json> array;
    std::string scalar;
    char kind{};
};
class Parser {
    std::string_view s; std::size_t p{};
    void ws() { while (p < s.size() && (s[p]==' ' || s[p]=='\n' || s[p]=='\r' || s[p]=='\t')) ++p; }
    char take() { if (p == s.size()) throw std::runtime_error("truncated JSON"); return s[p++]; }
    void expect(char c) { ws(); if (take()!=c) throw std::runtime_error("malformed JSON"); }
    std::string string() {
        expect('"'); std::string result;
        for (;;) {
            char c=take(); if (c=='"') return result;
            if (static_cast<unsigned char>(c)<32) throw std::runtime_error("JSON control character");
            if (c=='\\') { c=take(); if (c!='"' && c!='\\' && c!='/') throw std::runtime_error("unsupported JSON escape"); }
            result+=c;
        }
    }
    Json value(int depth) {
        if (depth>16) throw std::runtime_error("JSON nesting");
        ws(); if (p==s.size()) throw std::runtime_error("missing JSON value");
        Json j; j.kind=s[p];
        if (s[p]=='{') {
            ++p; ws(); if (p<s.size() && s[p]=='}') { ++p; return j; }
            for (;;) {
                auto key=string(); expect(':');
                if (!j.object.emplace(key,value(depth+1)).second) throw std::runtime_error("duplicate JSON key");
                ws(); char c=take(); if(c=='}') return j; if(c!=',') throw std::runtime_error("JSON object separator");
            }
        }
        if (s[p]=='[') {
            ++p; ws(); if(p<s.size() && s[p]==']') { ++p; return j; }
            for (;;) {
                j.array.push_back(value(depth+1)); ws(); char c=take();
                if(c==']') return j; if(c!=',') throw std::runtime_error("JSON array separator");
            }
        }
        if(s[p]=='"') { j.scalar=string(); return j; }
        auto begin=p;
        while(p<s.size() && s[p]>='0' && s[p]<='9') ++p;
        if(begin==p || (p-begin>1 && s[begin]=='0')) throw std::runtime_error("invalid JSON integer");
        j.scalar=std::string(s.substr(begin,p-begin)); j.kind='0'; return j;
    }
public:
    explicit Parser(std::string_view text):s(text) {}
    Json parse() { auto j=value(0); ws(); if(p!=s.size()) throw std::runtime_error("JSON trailing data"); return j; }
};
std::uint64_t number(const Json& j) {
    std::uint64_t v{}; auto r=std::from_chars(j.scalar.data(),j.scalar.data()+j.scalar.size(),v);
    if(j.kind!='0' || r.ec!=std::errc{} || r.ptr!=j.scalar.data()+j.scalar.size()) throw std::runtime_error("invalid tensor integer");
    return v;
}
const std::array<const char*,15> names = {{
    "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight", "mtp.fc.weight",
    "mtp.layers.0.input_layernorm.weight", "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight", "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight", "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.o_proj.weight", "mtp.layers.0.post_attention_layernorm.weight",
    "mtp.layers.0.mlp.gate_proj.weight", "mtp.layers.0.mlp.up_proj.weight",
    "mtp.layers.0.mlp.down_proj.weight", "mtp.norm.weight" }};
const std::array<std::vector<std::uint64_t>,15> shapes = {{
    {4096},{4096},{4096,8192},{4096},{8192,4096},{1024,4096},{1024,4096},
    {256},{256},{4096,4096},{4096},{12288,4096},{12288,4096},{4096,12288},{4096} }};
__device__ float warp_sum(float v) {
    for(int d=16;d;d/=2) v+=__shfl_down_sync(0xffffffffu,v,d);
    return v;
}
// Four rows/block; exact BF16 operands, FP32 accumulation and BF16 boundary.
__global__ void gemv(const __nv_bfloat16* x,const __nv_bfloat16* w,__nv_bfloat16* y,int rows,int cols) {
    int row=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    if(row>=rows) return;
    float v=0;
    for(int i=lane;i<cols;i+=32) v+=__bfloat162float(x[i])*__bfloat162float(w[std::size_t(row)*cols+i]);
    v=warp_sum(v); if(!lane) y[row]=__float2bfloat16(v);
}
__global__ void split_gate(const __nv_bfloat16* qg,__nv_bfloat16* q,__nv_bfloat16* g) {
    int i=blockIdx.x*256+threadIdx.x;
    q[i]=qg[(i/256)*512+i%256]; g[i]=qg[(i/256)*512+256+i%256];
}
__global__ void set_position(int* p,int position) { *p=position; }
__global__ void add(const __nv_bfloat16* a,const __nv_bfloat16* b,__nv_bfloat16* out) {
    int i=blockIdx.x*256+threadIdx.x; out[i]=__float2bfloat16(__bfloat162float(a[i])+__bfloat162float(b[i]));
}
__global__ void attention(const __nv_bfloat16* q,const __nv_bfloat16* k,const __nv_bfloat16* v,
    const __nv_bfloat16* gate,__nv_bfloat16* ctx,int past) {
    __shared__ float sums[8]; __shared__ float score;
    int h=blockIdx.x,d=threadIdx.x; float acc=0,denom=0,maxscore=-INFINITY;
    for(int t=0;t<=past;++t) {
        int i=t*1024+(h/4)*256+d;
        float dot=warp_sum(__bfloat162float(q[h*256+d])*__bfloat162float(k[i]));
        if(d%32==0) sums[d/32]=dot;
        __syncthreads();
        if(!d) { float s=0; for(int j=0;j<8;++j) s+=sums[j]; score=s/16.f; }
        __syncthreads();
        float next=fmaxf(maxscore,score),a=expf(maxscore-next),b=expf(score-next);
        acc=acc*a+b*__bfloat162float(v[i]); denom=denom*a+b; maxscore=next;
        __syncthreads();
    }
    // Attention context is rounded to BF16 before output gating, matching trunk.
    float rounded=__bfloat162float(__float2bfloat16(acc/denom));
    ctx[h*256+d]=__float2bfloat16(rounded/(1.f+expf(-__bfloat162float(gate[h*256+d]))));
}
}
struct MtpHead::Impl {
    std::array<__nv_bfloat16*,15> w{};
    __nv_bfloat16* scratch{};
    int* position{};
    bool ready{};
    ~Impl() { for(auto p:w) cudaFree(p); cudaFree(scratch); cudaFree(position); }
};
MtpHead::MtpHead():impl_(std::make_unique<Impl>()) {}
MtpHead::~MtpHead()=default;
std::size_t MtpHead::tensor_count() const { return impl_->ready ? 15 : 0; }
Status MtpHead::initialize(const std::string& path) {
    if(impl_->ready) return {StatusCode::kInvalidState,"MTP already initialized"};
    auto next=std::make_unique<Impl>();
    try {
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        if(!f) throw std::runtime_error("cannot open MTP safetensors");
        auto size=static_cast<std::uint64_t>(f.tellg()); f.seekg(0);
        unsigned char bytes[8]{}; f.read(reinterpret_cast<char*>(bytes),8);
        std::uint64_t n=0; for(int i=0;i<8;++i) n|=std::uint64_t(bytes[i])<<(8*i);
        if(size<8 || n>size-8 || n>1024*1024 || n<2) throw std::runtime_error("invalid safetensors header size");
        std::string header(n,' '); f.read(header.data(),n); if(!f) throw std::runtime_error("header read failed");
        auto root=Parser(header).parse();
        if(root.kind!='{' || root.object.size()!=(root.object.count("__metadata__") ? 16u:15u)) throw std::runtime_error("expected exactly 15 MTP tensors");
        std::vector<std::pair<std::uint64_t,std::uint64_t>> ranges;
        for(std::size_t i=0;i<names.size();++i) {
            const auto& t=root.object.at(names[i]); const auto& dims=t.object.at("shape");
            if(t.kind!='{' || t.object.size()!=3 || t.object.at("dtype").kind!='"' || t.object.at("dtype").scalar!="BF16" || dims.kind!='[' || dims.array.size()!=shapes[i].size()) throw std::runtime_error("invalid MTP tensor dtype/shape");
            std::uint64_t count=1;
            for(std::size_t j=0;j<shapes[i].size();++j) { if(number(dims.array[j])!=shapes[i][j]) throw std::runtime_error("MTP dimension mismatch"); count*=shapes[i][j]; }
            const auto& offsets=t.object.at("data_offsets");
            if(offsets.kind!='[' || offsets.array.size()!=2) throw std::runtime_error("invalid offsets");
            auto begin=number(offsets.array[0]),end=number(offsets.array[1]);
            if(begin%2 || end<begin || end-begin!=2*count || end>size-8-n) throw std::runtime_error("MTP byte range mismatch");
            ranges.emplace_back(begin,end);
        }
        auto sorted=ranges; std::sort(sorted.begin(),sorted.end());
        std::uint64_t end=0; for(auto r:sorted) { if(r.first!=end) throw std::runtime_error("tensor overlap/hole"); end=r.second; }
        if(end!=size-8-n) throw std::runtime_error("trailing tensor bytes");
        for(std::size_t i=0;i<names.size();++i) {
            auto [begin,end_offset]=ranges[i]; std::vector<char> data(end_offset-begin);
            f.seekg(8+n+begin); f.read(data.data(),data.size()); if(!f) throw std::runtime_error("tensor read failed");
            auto s=Status::cuda(cudaMalloc(&next->w[i],data.size()),"MTP weights"); if(!s) return s;
            s=Status::cuda(cudaMemcpy(next->w[i],data.data(),data.size(),cudaMemcpyHostToDevice),"MTP upload"); if(!s) return s;
        }
        auto s=Status::cuda(cudaMalloc(&next->scratch,131072*sizeof(__nv_bfloat16)),"MTP workspace"); if(!s) return s;
        s=Status::cuda(cudaMalloc(&next->position,sizeof(int)),"MTP position"); if(!s) return s;
        next->ready=true; impl_=std::move(next); return {};
    } catch(const std::exception& e) { return {StatusCode::kCorruptImage,e.what()}; }
}
Status MtpHead::predict_next_hidden(const __nv_bfloat16* hidden,const __nv_bfloat16* embed,
    int position,MtpKVCache cache,__nv_bfloat16* out,cudaStream_t stream) {
    if(!impl_->ready || !hidden || !embed || !out || position<0 ||
       ((cache.keys || cache.values) && (!cache.keys || !cache.values || cache.capacity<=0 || cache.past_len<0 || cache.past_len>=cache.capacity)) ||
       (!cache.keys && (cache.past_len || cache.capacity))) return {StatusCode::kInvalidArgument,"invalid MTP execution/cache"};
    auto& w=impl_->w; auto base=impl_->scratch;
    auto concat=base, x=concat+8192, nx=x+4096, qg=nx+4096, q=qg+8192, gate=q+4096;
    auto k=gate+4096, v=k+1024, ctx=v+1024, proj=ctx+4096, residual=proj+4096;
    auto mlpg=residual+4096, mlpu=mlpg+12288, act=mlpu+12288;
    auto singlek=act+12288, singlev=singlek+1024;
    auto norm=[&](const __nv_bfloat16* a,int wi,__nv_bfloat16* b,int rows=1,int dim=4096) {
        return norm::rmsnorm_bf16(a,w[wi],b,rows,dim,norm::NormWeightMode::WeightOffsetPlusOne,stream);
    };
    auto linear=[&](const __nv_bfloat16* a,int wi,__nv_bfloat16* b,int rows,int cols) {
        gemv<<<(rows+3)/4,128,0,stream>>>(a,w[wi],b,rows,cols);
        return Status::cuda(cudaGetLastError(),"MTP GEMV");
    };
    auto s=norm(embed,0,concat); if(!s) return s;
    s=norm(hidden,1,concat+4096); if(!s) return s;
    s=linear(concat,2,x,4096,8192); if(!s) return s;
    s=norm(x,3,nx); if(!s) return s;
    s=linear(nx,4,qg,8192,4096); if(!s) return s;
    s=linear(nx,5,k,1024,4096); if(!s) return s;
    s=linear(nx,6,v,1024,4096); if(!s) return s;
    split_gate<<<16,256,0,stream>>>(qg,q,gate);
    s=norm(q,7,q,16,256); if(!s) return s;
    s=norm(k,8,k,4,256); if(!s) return s;
    set_position<<<1,1,0,stream>>>(impl_->position,position);
    auto addr=reinterpret_cast<abi::DeviceAddr>(impl_->position);
    abi::PositionPlan positions{addr,addr,addr,1,0};
    s=rope::mrope_bf16(q,q,1,16,positions,stream); if(!s) return s;
    s=rope::mrope_bf16(k,k,1,4,positions,stream); if(!s) return s;
    if(!cache.keys) cache={singlek,singlev,1,0};
    s=Status::cuda(cudaMemcpyAsync(cache.keys+cache.past_len*1024,k,2048,cudaMemcpyDeviceToDevice,stream),"MTP K append"); if(!s) return s;
    s=Status::cuda(cudaMemcpyAsync(cache.values+cache.past_len*1024,v,2048,cudaMemcpyDeviceToDevice,stream),"MTP V append"); if(!s) return s;
    attention<<<16,256,0,stream>>>(q,cache.keys,cache.values,gate,ctx,cache.past_len);
    s=linear(ctx,9,proj,4096,4096); if(!s) return s;
    add<<<16,256,0,stream>>>(x,proj,residual);
    s=norm(residual,10,nx); if(!s) return s;
    s=linear(nx,11,mlpg,12288,4096); if(!s) return s;
    s=linear(nx,12,mlpu,12288,4096); if(!s) return s;
    s=norm::swiglu_bf16(mlpg,mlpu,act,12288,stream); if(!s) return s;
    s=linear(act,13,proj,4096,12288); if(!s) return s;
    add<<<16,256,0,stream>>>(residual,proj,x);
    return norm(x,14,out);
}
}
