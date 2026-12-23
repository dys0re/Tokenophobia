#include "cortex/ops/norm/norm_ops.hpp"
#include "cortex/ops/rope/rope_ops.hpp"
#include "cortex/attention/full_attention.hpp"
#include "core/device/numeric.cuh"
#include "oracle/fixture/fixture_reader.hpp"
#include <algorithm>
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
using B = __nv_bfloat16;
using tp::oracle::FixtureReader;
namespace norm = tp::cortex::norm;
namespace rope = tp::cortex::rope;
namespace attn = tp::cortex::attention;
void require(bool value, const std::string& msg) { if (!value) throw std::runtime_error(msg); }
void check(cudaError_t e) { require(e == cudaSuccess,cudaGetErrorString(e)); }
void check(const tp::host::Status& s) { require(s.ok(),s.message()); }
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreate(&value)); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Blas {
    cublasHandle_t value{};
    Blas() { require(cublasCreate(&value) == CUBLAS_STATUS_SUCCESS,"cublasCreate"); }
    ~Blas() { cublasDestroy(value); }
};
template<class T> struct Buffer {
    T* p = nullptr;
    std::size_t n;
    explicit Buffer(std::size_t count) : n(count) { check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    explicit Buffer(const std::vector<T>& x) : Buffer(x.size()) { check(cudaMemcpy(p,x.data(),n*sizeof(T),cudaMemcpyHostToDevice)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
    std::vector<T> get(cudaStream_t s) const {
        std::vector<T> x(n);
        check(cudaMemcpyAsync(x.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost,s));
        check(cudaStreamSynchronize(s)); return x;
    }
};
std::vector<B> bf16(const std::vector<float>& x) {
    std::vector<B> y(x.size());
    for (std::size_t i=0;i<x.size();++i) y[i]=tp::device::to_bf16(x[i]);
    return y;
}
std::vector<float> fp32(const std::vector<B>& x) {
    std::vector<float> y(x.size());
    for (std::size_t i=0;i<x.size();++i) y[i]=tp::device::to_fp32(x[i]);
    return y;
}
std::vector<float> load(const FixtureReader& f, const std::string& name) {
    auto bytes=f.payload(name); const auto& r=f.tensor(name);
    require(r.dtype == 0 || r.dtype == 2,"expected BF16 or FP32: "+name);
    std::size_t size = r.dtype == 0 ? 2 : 4;
    std::vector<float> out(bytes.size()/size);
    for (std::size_t i=0;i<out.size();++i) {
        if (r.dtype == 0) { B v; std::memcpy(&v,bytes.data()+i*2,2); out[i]=tp::device::to_fp32(v); }
        else std::memcpy(&out[i],bytes.data()+i*4,4);
    }
    return out;
}
std::vector<std::int32_t> positions(const FixtureReader& f, const std::string& name) {
    require(f.tensor(name).dtype == 5,"expected I32 positions");
    auto bytes=f.payload(name); std::vector<std::int32_t> out(bytes.size()/4);
    std::memcpy(out.data(),bytes.data(),bytes.size()); return out;
}
struct Positions {
    Buffer<std::int32_t> t,h,w;
    tp::abi::PositionPlan plan;
    explicit Positions(const FixtureReader& f) : t(positions(f,"positions_t")),
        h(positions(f,"positions_h")),w(positions(f,"positions_w")),
        plan{reinterpret_cast<std::uint64_t>(t.p),reinterpret_cast<std::uint64_t>(h.p),
             reinterpret_cast<std::uint64_t>(w.p),static_cast<std::uint32_t>(t.n),0} {}
};
int failures=0;
bool metrics(const std::string& name, const std::vector<float>& actual,
    const std::vector<float>& ref, int level=1, bool exact=false, bool fp=false) {
    require(actual.size()==ref.size() && !ref.empty(),"metric shape "+name);
    double ma=0,R=1,err=0,aa=0,rr=0,dot=0; bool finite=true;
    for (std::size_t i=0;i<ref.size();++i) {
        double a=actual[i],r=ref[i],e=a-r;
        finite = finite && std::isfinite(a) && std::isfinite(r);
        ma=std::max(ma,std::abs(e)); R=std::max(R,std::abs(r));
        err+=e*e; aa+=a*a; rr+=r*r; dot+=a*r;
    }
    double rel=rr ? std::sqrt(err/rr) : (err ? std::numeric_limits<double>::infinity() : 0);
    double cos=aa && rr ? std::clamp(dot/std::sqrt(aa*rr),-1.,1.) : (aa == rr ? 1. : 0.);
    bool pass=finite && (exact ? ma==0 : (ma <= (level==2 ? .04 : (fp ? 3e-5 : .016))*R &&
        rel <= (level==2 ? .015 : (fp ? 1e-5 : .006)) && (level!=2 || cos>=.9998)));
    std::cout << name << " O" << level << " max_abs=" << ma << " R=" << R
        << " max_abs/R=" << ma/R << " rel_l2=" << rel << " cos=" << cos << ' ' << (pass?"PASS":"FAIL") << '\n';
    if (!pass) ++failures;
    return pass;
}
void invariant(const std::string& name, bool pass) {
    std::cout << name << ' ' << (pass ? "PASS" : "FAIL") << '\n'; if (!pass) ++failures;
}
std::vector<float> cpu_norm(const std::vector<float>& x, const std::vector<float>& w,
    int dim, float offset) {
    std::vector<float> y(x.size());
    for (std::size_t row=0;row<x.size()/dim;++row) {
        float sum=0;
        for (int d=0;d<dim;++d) sum+=x[row*dim+d]*x[row*dim+d];
        float inv=1.f/std::sqrt(sum/dim+1e-6f);
        for (int d=0;d<dim;++d) y[row*dim+d]=x[row*dim+d]*inv*(w[d]+offset);
    }
    return y;
}
void norm_suite(const std::filesystem::path& dir, cudaStream_t s) {
    FixtureReader f(dir/"trap_rmsnorm.tpfixture");
    auto x=load(f,"input"); Buffer<B> dx(bf16(x)), out(x.size());
    Buffer<B> w(bf16(load(f,"real_weight")));
    check(norm::rmsnorm_bf16(dx.p,w.p,out.p,2,4096,1e-6f,norm::NormWeightMode::WeightOffsetPlusOne,s));
    metrics("norm.real_weight",fp32(out.get(s)),load(f,"real_output"));
    std::vector<float> zero_direct,zero_offset;
    for (int value=0;value<=1;++value) for (int offset=0;offset<=1;++offset) {
        Buffer<B> weight(bf16(std::vector<float>(4096,static_cast<float>(value))));
        tp::abi::NormContract c{tp::abi::NormKind::RMSNorm,1e-6f,static_cast<float>(offset),0};
        auto mode=offset ? norm::NormWeightMode::WeightOffsetPlusOne : norm::NormWeightMode::DirectWeight;
        check(norm::rmsnorm_bf16(dx.p,weight.p,out.p,2,4096,mode,s));
        std::string name="weight"+std::to_string(value)+"_offset"+std::to_string(offset);
        auto y=fp32(out.get(s)); metrics("norm."+name,y,load(f,name));
        check(norm::rmsnorm_bf16(dx.p,weight.p,out.p,2,4096,c,s));
        invariant("norm.contract_equivalent."+name,fp32(out.get(s))==y);
        if (!value) { if (offset) zero_offset=y; else zero_direct=y; }
    }
    invariant("norm.weight_modes_distinct",std::all_of(zero_direct.begin(),zero_direct.end(),[](float v){return v==0;}) &&
        std::any_of(zero_offset.begin(),zero_offset.end(),[](float v){return std::abs(v)>.5f;}));
    for (int dim : {128,256,4096,137}) {
        std::size_t count=std::size_t(3)*dim;
        std::vector<float> cx(count),cz(count),cw(dim);
        for (std::size_t i=0;i<count;++i) { cx[i]=std::sin(float(i)*.17f); cz[i]=std::cos(float(i)*.31f)*4; }
        for (int i=0;i<dim;++i) cw[i]=.3f+float(i%13)*.05f;
        cx=fp32(bf16(cx));cz=fp32(bf16(cz));cw=fp32(bf16(cw));
        Buffer<B> bx(bf16(cx)),bz(bf16(cz)),bw(bf16(cw)),by(count);
        auto ref=cpu_norm(cx,cw,dim,0);
        for (std::size_t i=0;i<count;++i) ref[i]*=cz[i]*tp::device::sigmoid(cz[i]);
        check(norm::gated_rmsnorm_bf16(bx.p,bw.p,bz.p,by.p,3,dim,1e-6f,s));
        metrics("norm.gated.dim"+std::to_string(dim),fp32(by.get(s)),ref);
        check(norm::swiglu_bf16(bz.p,bx.p,by.p,count,s));
        for (std::size_t i=0;i<count;++i) ref[i]=cz[i]*tp::device::sigmoid(cz[i])*cx[i];
        metrics("norm.swiglu.dim"+std::to_string(dim),fp32(by.get(s)),ref);
    }
}
void rope_suite(const std::filesystem::path& dir, cudaStream_t s) {
    FixtureReader f(dir/"trap_mrope.tpfixture"); Positions pos(f);
    auto x=load(f,"input"),ref=load(f,"output"); auto rounded=bf16(x);
    Buffer<B> bx(rounded),by(x.size());
    check(rope::mrope_bf16(bx.p,by.p,3,2,pos.plan,s));
    auto result=by.get(s); metrics("mrope.bf16",fp32(result),ref);
    bool passthrough=true;
    for (std::size_t i=0;i<x.size();++i) if (i%256>=64)
        passthrough=passthrough && std::memcmp(&result[i],&rounded[i],sizeof(B))==0;
    invariant("mrope.bf16.passthrough_bit_exact",passthrough);
    check(rope::mrope_bf16(bx.p,bx.p,3,2,pos.plan,s));
    metrics("mrope.bf16.inplace",fp32(bx.get(s)),fp32(result),1,true);
    Buffer<float> fx(x),fy(x.size());
    check(rope::mrope_fp32(fx.p,fy.p,3,2,pos.plan,s));
    auto float_result=fy.get(s); metrics("mrope.fp32",float_result,ref,1,false,true);
    passthrough=true;
    for (std::size_t i=0;i<x.size();++i) if (i%256>=64)
        passthrough=passthrough && std::memcmp(&float_result[i],&x[i],sizeof(float))==0;
    invariant("mrope.fp32.passthrough_bit_exact",passthrough);
}
std::vector<float> cpu_attention(const std::vector<float>& q,const std::vector<float>& k,
    const std::vector<float>& v,int tokens) {
    std::vector<float> out(std::size_t(tokens)*4096),scores(tokens);
    for (int t=0;t<tokens;++t) for (int h=0;h<16;++h) {
        float m=-std::numeric_limits<float>::infinity(),l=0;
        for (int s=0;s<=t;++s) {
            float sum=0;
            for (int d=0;d<256;++d) sum+=q[(t*16+h)*256+d]*k[(s*4+h/4)*256+d];
            scores[s]=sum/16; m=std::max(m,scores[s]);
        }
        for (int s=0;s<=t;++s) { scores[s]=std::exp(scores[s]-m); l+=scores[s]; }
        for (int d=0;d<256;++d) {
            float sum=0;
            for (int s=0;s<=t;++s) sum+=scores[s]/l*v[(s*4+h/4)*256+d];
            out[(t*16+h)*256+d]=sum;
        }
    }
    return out;
}
void marker_suite(cublasHandle_t handle, cudaStream_t s) {
    constexpr int width=4096;
    std::vector<float> qg(width*2),qref(width),gref(width),context(width);
    for (int h=0;h<16;++h) for (int d=0;d<256;++d) {
        float q=float(8+h)+float(d%4)*.25f, g=float(h-8)*.5f+float(d%4)*.0625f;
        qg[h*512+d]=q; qg[h*512+256+d]=g;
        qref[h*256+d]=q;gref[h*256+d]=g;
        context[h*256+d]=float((d+3*h)%17-8)*.125f;
    }
    Buffer<B> bqg(bf16(qg)),q(width),g(width),c(bf16(context)),gated(width);
    check(attn::split_q_gate_bf16(bqg.p,q.p,g.p,1,16,256,s));
    metrics("marker.split.Q",fp32(q.get(s)),qref,1,true);
    metrics("marker.split.Gate",fp32(g.get(s)),gref,1,true);
    check(attn::apply_output_gate_bf16(c.p,g.p,gated.p,width,s));
    std::vector<float> ref(width);
    for (int i=0;i<width;++i) ref[i]=context[i]*tp::device::sigmoid(gref[i]);
    metrics("marker.pre_Wo_gate",fp32(gated.get(s)),ref);
    constexpr int rows=8;
    std::vector<float> weight(rows*width),projected(rows),wrong(rows);
    // Mix every head into each output without a near-zero cancellation that
    // would measure BF16 conditioning rather than output-gating placement.
    for (int r=0;r<rows;++r) for (int d=0;d<width;++d)
        weight[r*width+d]=std::copysign(float(1+(d*7+r*3)%19)*.015625f,context[d]);
    for (int r=0;r<rows;++r) {
        float sum=0,un=0;
        for (int d=0;d<width;++d) { sum+=weight[r*width+d]*ref[d]; un+=weight[r*width+d]*context[d]; }
        projected[r]=sum; wrong[r]=un*tp::device::sigmoid(gref[r]);
    }
    Buffer<B> bw(bf16(weight)),out(rows);
    check(attn::linear_bf16(handle,gated.p,bw.p,out.p,1,width,rows,width,s));
    metrics("marker.Wo_pre_gate",fp32(out.get(s)),projected);
    double difference=0;
    for (int r=0;r<rows;++r) difference=std::max(difference,double(std::abs(projected[r]-wrong[r])));
    std::cout << "marker.wrong_post_gate.max_abs_difference=" << difference << '\n';
    invariant("marker.wrong_post_gate_distinct",difference>.1);

    std::vector<float> aq(3*4096),ak(3*1024),av(3*1024);
    for (std::size_t i=0;i<aq.size();++i) aq[i]=std::sin(float(i)*.039f)*.5f;
    for (std::size_t i=0;i<ak.size();++i) { ak[i]=std::cos(float(i)*.027f)*.5f; av[i]=std::sin(float(i)*.071f); }
    aq=fp32(bf16(aq));ak=fp32(bf16(ak));av=fp32(bf16(av));
    Buffer<B> bq(bf16(aq)),bk(bf16(ak)),bv(bf16(av)),all(3*4096),decode(3*4096);
    Buffer<B> cachek(3*1024),cachev(3*1024),stepk(3*1024),stepv(3*1024);
    check(attn::causal_gqa_bf16(bq.p,bk.p,bv.p,all.p,3,0,{cachek.p,cachev.p,3},s));
    metrics("cache.prefill.cpu",fp32(all.get(s)),cpu_attention(aq,ak,av,3));
    check(attn::causal_gqa_bf16(bq.p,bk.p,bv.p,decode.p,2,0,{stepk.p,stepv.p,3},s));
    check(attn::causal_gqa_bf16(bq.p+8192,bk.p+2048,bv.p+2048,decode.p+8192,1,2,{stepk.p,stepv.p,3},s));
    auto a=fp32(all.get(s)),b=fp32(decode.get(s));
    metrics("cache.decode.token3",std::vector<float>(b.begin()+8192,b.end()),std::vector<float>(a.begin()+8192,a.end()),1,true);
    metrics("cache.append.K",fp32(stepk.get(s)),ak,1,true);
    metrics("cache.append.V",fp32(stepv.get(s)),av,1,true);
    invariant("cache.out_of_bounds_rejected",!attn::causal_gqa_bf16(bq.p,bk.p,bv.p,decode.p,1,3,{stepk.p,stepv.p,3},s));
}
void layer_suite(const std::filesystem::path& dir,cublasHandle_t handle,cudaStream_t s) {
    FixtureReader f(dir/"layer3_full_attn.tpfixture"); Positions pos(f);
    Buffer<B> input(bf16(load(f,"input_hidden"))),nw(bf16(load(f,"input_layernorm.weight"))),
        qw(bf16(load(f,"self_attn.q_proj.weight"))),kw(bf16(load(f,"self_attn.k_proj.weight"))),
        vw(bf16(load(f,"self_attn.v_proj.weight"))),qn(bf16(load(f,"self_attn.q_norm.weight"))),
        kn(bf16(load(f,"self_attn.k_norm.weight"))),ow(bf16(load(f,"self_attn.o_proj.weight")));
    attn::FullAttnLayerWeights w{nw.p,qw.p,kw.p,vw.p,qn.p,kn.p,ow.p,4096,64,32,1e-6f};
    auto bytes=attn::full_attn_workspace_bytes(3);
    Buffer<unsigned char> ws(bytes); Buffer<B> kc(3*1024),vc(3*1024),projection(3*32),residual(3*32);
    attn::FullAttnDiagnostics diag;
    check(attn::full_attn_layer_forward({ws.p,bytes},handle,w,pos.plan,{kc.p,vc.p,3},
        input.p,projection.p,residual.p,3,0,s,&diag));
    check(cudaStreamSynchronize(s));
    auto view=[&](const B* p,std::size_t n) {
        std::vector<B> x(n); check(cudaMemcpy(x.data(),p,n*sizeof(B),cudaMemcpyDeviceToHost)); return fp32(x);
    };
    metrics("layer3.normalized",view(diag.normalized,3*4096),load(f,"normalized"),2);
    metrics("layer3.query_rope",view(diag.query_rope,3*4096),load(f,"query_rope"),2);
    metrics("layer3.key_rope",view(diag.key_rope,3*1024),load(f,"key_rope"),2);
    metrics("layer3.context",view(diag.context,3*4096),load(f,"context"),2);
    metrics("layer3.gated_context",view(diag.gated_context,3*4096),load(f,"gated_context"),2);
    metrics("layer3.output_projection",fp32(projection.get(s)),load(f,"output_projection"),2);
    metrics("layer3.residual_output",fp32(residual.get(s)),load(f,"residual_output"),2);
    invariant("layer3.insufficient_workspace_rejected",!attn::full_attn_layer_forward({ws.p,bytes-1},handle,w,
        pos.plan,{kc.p,vc.p,3},input.p,projection.p,residual.p,3,0,s));
}
}
int main(int argc,char** argv) {
    try {
        std::cout << std::scientific << std::setprecision(12);
        std::filesystem::path dir=argc>1 ? argv[1] : "/tmp/tp_m1_b_goldens";
        Stream stream; Blas blas;
        norm_suite(dir,stream.value); rope_suite(dir,stream.value);
        marker_suite(blas.value,stream.value); layer_suite(dir,blas.value,stream.value);
        check(cudaStreamSynchronize(stream.value));
        std::cout << "m1_attn_e2e " << (failures ? "FAIL" : "100% PASS") << " failures=" << failures << '\n';
        return failures ? 1 : 0;
    } catch (const std::exception& e) { std::cerr << "m1_attn_e2e ERROR: " << e.what() << '\n'; return 1; }
}
