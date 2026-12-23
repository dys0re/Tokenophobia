#include "cortex/gdn/gdn_ops.hpp"
#include "cortex/scan/gdn_scan.hpp"
#include "oracle/fixture/fixture_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace gdn=tp::cortex::gdn;
namespace scan=tp::cortex::scan;
using tp::oracle::FixtureReader;
namespace {
void require(bool b,const std::string& s) { if (!b) throw std::runtime_error(s); }
void check(cudaError_t e) { require(e==cudaSuccess,cudaGetErrorString(e)); }
void check(const tp::host::Status& s) { require(s.ok(),s.message()); }
struct Device {
    void* data{};
    std::size_t bytes{};
    explicit Device(std::size_t n):bytes(n) { check(cudaMalloc(&data,std::max<std::size_t>(n,4))); }
    explicit Device(const std::vector<float>& x):Device(x.size()*4) { check(cudaMemcpy(data,x.data(),bytes,cudaMemcpyHostToDevice)); }
    ~Device() { cudaFree(data); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
    float* f() const { return static_cast<float*>(data); }
    std::vector<float> read() const {
        require(bytes%4==0,"non-float device read"); std::vector<float> v(bytes/4);
        check(cudaMemcpy(v.data(),data,bytes,cudaMemcpyDeviceToHost)); return v;
    }
};
struct Fixture {
    FixtureReader reader;
    std::map<std::string,Device*> gpu;
    explicit Fixture(const std::filesystem::path& path):reader(path) {}
    ~Fixture() { for (auto& [name,p]:gpu) delete p; }
    Device& get(const std::string& name) {
        auto it=gpu.find(name); if (it!=gpu.end()) return *it->second;
        auto p=reader.payload(name); auto* d=new Device(p.size());
        check(cudaMemcpy(d->data,p.data(),p.size(),cudaMemcpyHostToDevice)); gpu[name]=d; return *d;
    }
    std::vector<float> cpu(const std::string& name) {
        auto p=reader.payload(name); auto type=reader.tensor(name).dtype;
        require(type==0 || type==2,"expected BF16/FP32 fixture: "+name);
        std::vector<float> v(p.size()/(type==0 ? 2 : 4));
        if (type==2) std::memcpy(v.data(),p.data(),p.size());
        else for (std::size_t i=0;i<v.size();++i) {
            std::uint16_t b; std::memcpy(&b,p.data()+2*i,2); std::uint32_t bits=std::uint32_t(b)<<16; std::memcpy(&v[i],&bits,4);
        }
        return v;
    }
    float* f(const std::string& name) { require(reader.tensor(name).dtype==2,"FP32 tensor expected: "+name); return get(name).f(); }
    gdn::Weight weight(const std::string& name) {
        auto type=reader.tensor(name).dtype; require(type==0 || type==2,"invalid weight type");
        return {get(name).data,type==0 ? gdn::WeightType::BF16 : gdn::WeightType::FP32};
    }
    scan::NVFP4Weight nv(const std::string& name) {
        auto& r=reader.tensor(name+".weight_packed");
        return {static_cast<const std::uint8_t*>(get(name+".weight_packed").data),
                static_cast<const std::uint8_t*>(get(name+".weight_scale").data),f(name+".weight_scale_2"),int(r.dims[0]),int(r.dims[1]*2)};
    }
};
// All metrics use FP64 accumulation and reject non-finite values, including the
// zero-reference case. R follows ARCHITECTURE §10.3 exactly.
void metrics(const std::string& name,const std::vector<float>& a,const std::vector<float>& r,
             double abs_limit=5e-5,double rel_limit=2e-5,double cos_limit=-1) {
    require(a.size()==r.size() && !a.empty(),"metric shape: "+name);
    double ma=0,R=1,diff=0,aa=0,rr=0,ar=0;
    for (std::size_t i=0;i<a.size();++i) {
        require(std::isfinite(a[i]) && std::isfinite(r[i]),"nonfinite: "+name);
        double x=a[i],y=r[i],d=x-y;
        ma=std::max(ma,std::abs(d)); R=std::max(R,std::abs(y)); diff+=d*d; aa+=x*x; rr+=y*y; ar+=x*y;
    }
    double rel=rr ? std::sqrt(diff/rr) : (diff ? INFINITY : 0);
    double cos=aa && rr ? std::clamp(ar/std::sqrt(aa*rr),-1.,1.) : (aa==rr ? 1 : 0);
    std::cout << name << ',' << ma << ',' << R << ',' << ma/R << ',' << rel << ',' << cos << '\n';
    require(ma<=abs_limit*R && rel<=rel_limit && cos>=cos_limit,"numerical gate: "+name);
}
void compare(Fixture& f,const std::string& prefix,const std::string& name,Device& actual,bool o2=false) {
    metrics(prefix+name,actual.read(),f.cpu(name),o2 ? .04 : 5e-5,o2 ? .015 : 2e-5,o2 ? .9998 : -1);
}
void invariants(Device& g,Device& a,Device& b) {
    auto gv=g.read(),av=a.read(),bv=b.read();
    for (std::size_t i=0;i<gv.size();++i)
        require(std::isfinite(gv[i]) && gv[i]<=0 && std::isfinite(av[i]) && av[i]>=0 && av[i]<=1 &&
                std::isfinite(bv[i]) && bv[i]>=0 && bv[i]<=1,"Trap4 invariants");
}
gdn::Sequence trap_sequence(Fixture& f) {
    return {{9,16,32,128,128},f.f("q"),f.f("k"),f.f("v"),f.f("a"),f.f("b"),f.f("A_log"),f.f("dt_bias"),f.f("initial_state")};
}
void traps(Fixture& f) {
    Device conv(f.reader.payload("conv_output").size()),tail(3*4*4);
    check(gdn::causal_conv1d(f.f("conv_input"),f.weight("conv_weight"),nullptr,conv.f(),tail.f(),7,4,false));
    compare(f,"trap3/","conv_output",conv); compare(f,"trap3/","conv_tail",tail);
    auto x=trap_sequence(f);
    Device out(9*32*128*4),state(32*128*128*4),g(9*32*4),a(9*32*4),b(9*32*4);
    Device work(scan::workspace_bytes(x.shape,64));
    for (int mode=0;mode<3;++mode) {
        std::string prefix=mode==0 ? "trap4/seq/" : (mode==1 ? "trap4/scan32/" : "trap4/scan64/");
        if (!mode) check(gdn::sequential(x,out.f(),state.f(),work.data,work.bytes,{g.f(),a.f(),b.f()}));
        else check(scan::chunkwise(x,out.f(),state.f(),work.data,work.bytes,mode==1 ? 32 : 64,{g.f(),a.f(),b.f()}));
        check(cudaDeviceSynchronize()); invariants(g,a,b);
        compare(f,prefix,"outputs",out); compare(f,prefix,"final_state",state);
        compare(f,prefix,"log_decay",g); compare(f,prefix,"alpha",a); compare(f,prefix,"beta",b);
    }
    // Direct independent head-broadcast check with distinguishable head vectors.
    std::vector<float> q(16*128),k(q.size());
    for (int h=0;h<16;++h) for (int d=0;d<128;++d) { q[h*128+d]=float((h+d)%17-8); k[h*128+d]=float((h*3+d)%11-5); }
    Device dq(q),dk(k),nq(32*128*4),nk(32*128*4);
    gdn::Sequence marked{{1,16,32,128,128},dq.f(),dk.f()};
    check(gdn::normalize_qk(marked,nq.f(),nk.f()));
    std::vector<float> qr(32*128),kr(qr.size());
    for (int h=0;h<32;++h) {
        float qs=0,ks=0;
        for (int d=0;d<128;++d) { float qv=q[h/2*128+d],kv=k[h/2*128+d]; qs+=qv*qv; ks+=kv*kv; }
        for (int d=0;d<128;++d) { qr[h*128+d]=q[h/2*128+d]/std::sqrt(qs+1e-6f)/std::sqrt(128.f); kr[h*128+d]=k[h/2*128+d]/std::sqrt(ks+1e-6f); }
    }
    metrics("trap3/q_head_broadcast",nq.read(),qr); metrics("trap3/k_head_broadcast",nk.read(),kr);
}
void convolution_edges() {
    // Exercise chronological nonzero tails, short sequences, both weight types,
    // activation modes, and the full model channel count. Tail aliases its input.
    std::vector<float> all,ref,all_tail,ref_tail;
    for (int C:{1,4,8192}) for (int T:{0,1,2,4,7}) for (bool bf:{false,true}) for (bool act:{false,true}) {
        std::vector<float> x(std::size_t(T)*C),w(std::size_t(C)*4),tail(std::size_t(C)*3);
        for (std::size_t i=0;i<x.size();++i) x[i]=float(int(i%13)-6)/8;
        for (std::size_t i=0;i<w.size();++i) w[i]=float(int(i%7)-3)/8;
        for (std::size_t i=0;i<tail.size();++i) tail[i]=float(int(i%11)-5)/8;
        Device dx(x),dw(w),dt(tail),out(x.size()*4);
        std::vector<std::uint16_t> bw(w.size());
        for (std::size_t i=0;i<w.size();++i) { std::uint32_t bits; std::memcpy(&bits,&w[i],4); bw[i]=bits>>16; }
        Device dbw(bw.size()*2); check(cudaMemcpy(dbw.data,bw.data(),dbw.bytes,cudaMemcpyHostToDevice));
        check(gdn::causal_conv1d(dx.f(),{bf ? dbw.data : dw.data,bf ? gdn::WeightType::BF16 : gdn::WeightType::FP32},dt.f(),out.f(),dt.f(),T,C,act));
        std::vector<float> joined=tail; joined.insert(joined.end(),x.begin(),x.end());
        for (int t=0;t<T;++t) for (int c=0;c<C;++c) {
            float sum=0; for (int j=0;j<4;++j) sum+=joined[std::size_t(t+j)*C+c]*w[std::size_t(c)*4+j];
            float z=std::exp(-std::abs(sum)); float sig=sum>=0 ? 1/(1+z) : z/(1+z);
            ref.push_back(act ? sum*sig : sum);
        }
        auto y=out.read(),next=dt.read(); all.insert(all.end(),y.begin(),y.end()); all_tail.insert(all_tail.end(),next.begin(),next.end());
        ref_tail.insert(ref_tail.end(),joined.end()-3ull*C,joined.end());
    }
    metrics("conv_edges/output",all,ref); metrics("conv_edges/tail",all_tail,ref_tail,0,0);
}
void multi_chunk() {
    std::mt19937 rng(20261224); std::normal_distribution<float> normal;
    for (int T:{96,131}) for (bool extreme:{false,true}) {
        auto random=[&](std::size_t n,float scale) { std::vector<float> x(n); for (float& v:x) v=normal(rng)*scale; return x; };
        auto q=random(std::size_t(T)*16*128,1), k=random(q.size(),1),v=random(std::size_t(T)*32*128,1);
        auto a=random(std::size_t(T)*32,1),b=random(a.size(),1),al=random(32,.3f),dt=random(32,.4f),s0=random(32*128*128,.01f);
        // Include near-unit alpha/beta, moderate decay and rapid forgetting.
        if (extreme) for (int t=0;t<T;++t) for (int h=0;h<32;++h) {
            a[std::size_t(t)*32+h]=float(((t/9+h)%3)-1)*20;
            b[std::size_t(t)*32+h]=float(((t+h)%3)-1)*20;
        }
        Device dq(q),dk(k),dv(v),da(a),db(b),dal(al),ddt(dt),ds0(s0);
        gdn::Sequence x{{T,16,32,128,128},dq.f(),dk.f(),dv.f(),da.f(),db.f(),dal.f(),ddt.f(),ds0.f()};
        Device seq(v.size()*4),ss(s0.size()*4),scanout(v.size()*4),st(s0.size()*4),work(scan::workspace_bytes(x.shape,64));
        check(gdn::sequential(x,seq.f(),ss.f(),work.data,work.bytes)); auto yr=seq.read(),sr=ss.read();
        for (int C:{32,64}) {
            check(scan::chunkwise(x,scanout.f(),st.f(),work.data,work.bytes,C));
            std::string pre="align/T"+std::to_string(T)+(extreme ? "/extreme/" : "/realistic/")+std::to_string(C)+"/";
            metrics(pre+"outputs",scanout.read(),yr,INFINITY,1e-4);
            metrics(pre+"final_state",st.read(),sr,INFINITY,1e-4);
        }
        // State aliasing and empty-sequence behavior are part of the public contract.
        gdn::Sequence empty=x; empty.shape.tokens=0;
        check(gdn::sequential(empty,nullptr,ds0.f(),nullptr,0)); metrics("empty/seq",ds0.read(),s0,0,0);
        check(scan::chunkwise(empty,nullptr,ds0.f(),work.data,work.bytes)); metrics("empty/scan",ds0.read(),s0,0,0);
        x.initial_state=ds0.f();
        check(scan::chunkwise(x,scanout.f(),ds0.f(),work.data,work.bytes));
        metrics("alias/T"+std::to_string(T)+(extreme ? "/extreme" : "/realistic"),ds0.read(),sr,INFINITY,1e-4);
    }
}
void layer(Fixture& f) {
    const int T=int(f.reader.tensor("input_hidden").dims[0]);
    const int hidden=int(f.reader.tensor("input_hidden").dims[1]);
    scan::Layer0Weights w{f.weight("input_layernorm.weight"),f.weight("linear_attn.conv1d.weight"),
        f.weight("linear_attn.norm.weight"),f.weight("linear_attn.A_log"),f.weight("linear_attn.dt_bias"),
        f.nv("linear_attn.in_proj_qkv"),f.nv("linear_attn.in_proj_z"),f.nv("linear_attn.out_proj"),
        f.weight("linear_attn.in_proj_a.weight"),f.weight("linear_attn.in_proj_b.weight")};
    std::map<std::string,Device*> outputs;
    const std::vector<std::string> names={"normalized","qkv_projection","z_projection","a","b","conv_output","conv_tail",
                                         "core_output","final_state","gated_output","output_projection","residual_output"};
    // Test outputs have separate ownership from golden fixture uploads.
    std::vector<Device*> allocations;
    for (const auto& name:names) { auto* d=new Device(f.reader.payload(name).size()); outputs[name]=d; allocations.push_back(d); }
    scan::Layer0Output y{outputs["normalized"]->f(),outputs["qkv_projection"]->f(),outputs["z_projection"]->f(),
        outputs["a"]->f(),outputs["b"]->f(),outputs["conv_output"]->f(),outputs["conv_tail"]->f(),
        outputs["core_output"]->f(),outputs["final_state"]->f(),outputs["gated_output"]->f(),
        outputs["output_projection"]->f(),outputs["residual_output"]->f()};
    scan::Layer0Input x{f.f("input_hidden"),f.f("initial_state"),nullptr,T,hidden};
    Device work(scan::layer0_workspace_bytes(T,64));
    for (int mode=0;mode<3;++mode) {
        check(scan::layer0(x,w,y,mode==0 ? scan::Mode::Sequential : scan::Mode::Chunkwise,work.data,work.bytes,mode==2 ? 64 : 32));
        check(cudaDeviceSynchronize());
        std::string prefix=mode==0 ? "layer0/seq/" : (mode==1 ? "layer0/scan32/" : "layer0/scan64/");
        for (const auto& name:names) compare(f,prefix,name,*outputs[name],true);
    }
    for (auto* p:allocations) delete p;
}
}  // namespace
int main(int argc,char** argv) {
    try {
        const char* directory=argc>1 ? argv[1] : std::getenv("TP_FIXTURE_DIR");
        require(directory,"usage: m1_gdn_e2e FIXTURE_DIR (or TP_FIXTURE_DIR)");
        std::cout << std::scientific << std::setprecision(12);
        std::cout << "case,max_abs,R,max_abs/R,rel_l2,cos\n";
        Fixture trap(std::filesystem::path(directory)/"trap_gdn.tpfixture");
        Fixture decoder(std::filesystem::path(directory)/"layer0_gdn.tpfixture");
        traps(trap); convolution_edges(); multi_chunk(); layer(decoder);
        check(cudaDeviceSynchronize()); std::cout << "PASS: all M1-C numerical gates and invariants\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
