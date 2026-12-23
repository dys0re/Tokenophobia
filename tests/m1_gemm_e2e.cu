#include "tests/m1_test_utils.hpp"
#include "core/host/device_probe.hpp"
#include "cortex/ops/dispatch/dispatch.hpp"
#include "oracle/fixture/fixture_reader.hpp"
#include <cublas_v2.h>
#include <array>
#include <bit>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <span>

using namespace m1;
using tp::ops::Nvfp4Weight;
namespace {
void blas(cublasStatus_t s) { require(s==CUBLAS_STATUS_SUCCESS,"FP32 reference cuBLAS failure"); }
struct ReferenceBlas {
    cublasHandle_t h{};
    ReferenceBlas() { blas(cublasCreate(&h)); blas(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH)); }
    ~ReferenceBlas() { cublasDestroy(h); }
};
// Independent host decode (does not call production numeric/dequant helpers).
float scale_ref(unsigned b) {
    unsigned exp=(b>>3)&15, mant=b&7;
    float v=exp==0?float(mant)/512.0f:std::ldexp(float(8+mant),int(exp)-10);
    if ((b&127)==127) v=std::numeric_limits<float>::quiet_NaN();
    return (b&128)?-v:v;
}
float value_ref(unsigned code,unsigned scale,float s2) {
    constexpr std::array<float,16> lut{0,.5,1,1.5,2,3,4,6,-0.0f,-.5,-1,-1.5,-2,-3,-4,-6};
    return lut.at(code)*(scale_ref(scale)*s2);
}
std::vector<float> cpu_decode(std::span<const std::uint8_t> p,std::span<const std::uint8_t> s,float s2) {
    std::vector<float> out(p.size()*2);
    for (std::size_t i=0;i<out.size();++i)
        out[i]=value_ref((p[i/2]>>((i%2)*4))&15,s[i/16],s2);
    return out;
}
void exact(std::span<const std::uint8_t> packed,std::span<const std::uint8_t> scales,float s2,
           int n,int k,std::span<const std::uint8_t> expected,tp::ops::KernelDispatchTable& table) {
    Buffer<std::uint8_t> p(packed.size()),s(scales.size()); Buffer<float> scale2(1),out(std::size_t(n)*k);
    Buffer<__nv_bfloat16> b(std::size_t(n)*k);
    p.upload(packed.data(),packed.size()); s.upload(scales.data(),scales.size()); scale2.upload(&s2,1);
    Nvfp4Weight w{p.p,s.p,scale2.p,n,k};
    check(table.nvfp4_dequant(w,out.p,tp::abi::DType::FP32,nullptr));
    auto got=out.download();
    require(expected.size()==got.size()*4,"fixture decode bytes");
    require(std::memcmp(expected.data(),got.data(),expected.size())==0,"fixture FP32 dequant not bit-exact");
    auto independent=cpu_decode(packed,scales,s2);
    require(std::memcmp(independent.data(),got.data(),expected.size())==0,"independent CPU dequant not bit-exact");
    check(table.nvfp4_dequant(w,b.p,tp::abi::DType::BF16,nullptr)); auto bf=b.download();
    for (std::size_t i=0;i<got.size();++i)
        require(std::bit_cast<std::uint16_t>(bf[i])==std::bit_cast<std::uint16_t>(__float2bfloat16_rn(got[i])),"BF16 dequant rounding");
    AllocationGuard guard;
    check(table.nvfp4_dequant(w,out.p,tp::abi::DType::FP32,nullptr));
    check(table.nvfp4_dequant(w,b.p,tp::abi::DType::BF16,nullptr)); guard.finish();
}
float scalar(const tp::oracle::FixtureReader& f,const char* name) {
    float s{}; auto bytes=f.payload(name); require(bytes.size()==4,"fixture scalar"); std::memcpy(&s,bytes.data(),4); return s;
}
void traps(const std::filesystem::path& dir,tp::ops::KernelDispatchTable& table) {
    tp::oracle::FixtureReader f(dir/"trap_nvfp4.tpfixture");
    exact(f.payload("packed"),f.payload("scales"),scalar(f,"scale_2"),16,32,f.payload("decoded"),table);
    exact(f.payload("boundary_packed"),f.payload("boundary_scale"),3,1,32,f.payload("boundary_decoded"),table);
    exact(f.payload("weight_packed"),f.payload("weight_scale"),scalar(f,"weight_scale_2"),4,64,f.payload("real_decoded"),table);
    // All 256 raw E4M3 bytes, including subnormals, signs, finite max, and NaN.
    std::vector<std::uint8_t> p(256*8,0x22),s(256);
    for (unsigned i=0;i<256;++i) s[i]=static_cast<std::uint8_t>(i);
    Buffer<std::uint8_t> dp(p.size()),ds(s.size()); Buffer<float> d2(1),out(4096);
    float one=1; dp.upload(p); ds.upload(s); d2.upload(&one,1);
    check(table.nvfp4_dequant({dp.p,ds.p,d2.p,256,16},out.p,tp::abi::DType::FP32,nullptr)); auto got=out.download();
    for (unsigned i=0;i<256;++i) {
        float ref=scale_ref(i),v=got[i*16];
        require(std::isnan(ref)?std::isnan(v):std::bit_cast<unsigned>(ref)==std::bit_cast<unsigned>(v),"E4M3 exhaustive decode");
    }
    std::cout<<"PASS: fixture bit-exact (16 E2M1, 256 packed bytes, group-16 boundary, scale_2=3, real slice); 256 E4M3 codes\n";
}
struct Matrix {
    int n{},k{}; float s2{}; std::vector<std::uint8_t> packed,scales;
};
Matrix load(const std::filesystem::path& path) {
    auto bytes=read<std::uint8_t>(path); require(bytes.size()>=20,"NVFP4 header");
    std::array<std::uint32_t,4> h{}; std::memcpy(h.data(),bytes.data(),16);
    require(h[0] && h[0]<=(1u<<20) && h[1] && h[1]<=(1u<<20) && h[1]%16==0 && h[2]==16 && h[3]==1,"NVFP4 format");
    Matrix w; w.n=int(h[0]); w.k=int(h[1]); auto np=std::size_t(w.n)*w.k/2, ns=np/8;
    require(bytes.size()==16+np+ns+4,"NVFP4 file length");
    w.packed.assign(bytes.begin()+16,bytes.begin()+16+np);
    w.scales.assign(bytes.begin()+16+np,bytes.end()-4); std::memcpy(&w.s2,bytes.data()+bytes.size()-4,4); return w;
}
struct Error { double max_abs{},limit{},rel_l2{}; bool pass{}; };
Error errors(const std::vector<__nv_bfloat16>& actual,const std::vector<float>& ref) {
    require(actual.size()==ref.size(),"result size");
    double r=0,sq=0,delta=0,abs=0;
    for (std::size_t i=0;i<ref.size();++i) {
        double a=__bfloat162float(actual[i]), b=ref[i], d=a-b;
        require(std::isfinite(a) && std::isfinite(b),"non-finite GEMM output");
        r=std::max(r,std::abs(b)); abs=std::max(abs,std::abs(d)); sq+=b*b; delta+=d*d;
    }
    double rel=std::sqrt(delta/std::max(sq,1e-30));
    return {abs,.02*r,rel,abs<=.02*r && rel<=.008};
}
void matrix_tests(const Matrix& host,tp::ops::KernelDispatchTable& table,const tp::abi::DeviceSpec& spec,
                  const tp::abi::TargetProfile& profile,ReferenceBlas& ref,Buffer<std::uint8_t>& workspace,
                  const std::vector<int>& batches,const char* label) {
    int k=host.k,n=host.n;
    Buffer<std::uint8_t> p(host.packed.size()),s(host.scales.size()); Buffer<float> s2(1);
    p.upload(host.packed); s.upload(host.scales); s2.upload(&host.s2,1);
    Nvfp4Weight w{p.p,s.p,s2.p,n,k};
    auto decoded=cpu_decode(host.packed,host.scales,host.s2);
    Buffer<float> wf(decoded.size()); wf.upload(decoded);
    // Verify every real weight, not just the small golden slice.
    Buffer<float> decoded_gpu(decoded.size());
    check(table.nvfp4_dequant(w,decoded_gpu.p,tp::abi::DType::FP32,nullptr));
    auto gpu=decoded_gpu.download(); require(std::memcmp(gpu.data(),decoded.data(),decoded.size()*4)==0,"real weights dequant mismatch");
    for (int m:batches) {
        auto hx=activations(m,k); std::vector<float> hxf(hx.size());
        std::transform(hx.begin(),hx.end(),hxf.begin(),[](__nv_bfloat16 b){return __bfloat162float(b);});
        Buffer<__nv_bfloat16> x(hx.size()),y(std::size_t(m)*n); Buffer<float> xf(hxf.size()),yr(std::size_t(m)*n);
        x.upload(hx); xf.upload(hxf);
        float alpha=1,beta=0;
        blas(cublasSgemm(ref.h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,&alpha,wf.p,k,xf.p,k,&beta,yr.p,n));
        tp::ops::Nvfp4PrefillPlan plan;
        if (m>8) check(plan.prepare(spec,profile,w,m,x.p,y.p,workspace.p,workspace.count));
        auto run=[&](cudaStream_t stream) {
            if (m<=8) check(table.nvfp4_gemv_decode(w,x.p,y.p,m,stream));
            else check(table.nvfp4_gemm_prefill(plan,w,x.p,y.p,stream));
        };
        run(nullptr); sync();
        { AllocationGuard guard; run(nullptr); run(nullptr); guard.finish(); }
        auto actual=y.download(); auto golden=yr.download(); auto e=errors(actual,golden);
        graph_check(run); auto replay=y.download();
        require(std::memcmp(replay.data(),actual.data(),actual.size()*2)==0,"graph replay differs from eager");
        std::cout<<label<<' '<<k<<'x'<<n<<' '<<m<<' '<<std::scientific<<std::setprecision(8)
                 <<e.max_abs<<' '<<e.limit<<' '<<e.rel_l2<<' '<<(e.pass?"PASS":"FAIL")<<'\n';
        require(e.pass,"O1 GEMM threshold failed");
    }
}
void bf16_test(const tp::abi::DeviceSpec& spec,const tp::abi::TargetProfile& profile,
               tp::ops::KernelDispatchTable& table,Buffer<std::uint8_t>& workspace) {
    constexpr int m=17,n=129,k=64;
    auto hx=activations(m,k),hw=activations(n,k);
    Buffer<__nv_bfloat16> x(hx.size()),w(hw.size()),y(m*n); x.upload(hx); w.upload(hw);
    tp::ops::Bf16GemmPlan plan;
    check(plan.prepare(spec,profile,{m,n,k},x.p,w.p,y.p,workspace.p,workspace.count));
    require(!plan.run(x.p+1,w.p,y.p).ok(),"alignment drift accepted");
    { AllocationGuard guard; check(table.bf16_gemm(plan,x.p,w.p,y.p,nullptr)); guard.finish(); }
    auto got=y.download(); double max_abs=0,r=0,d2=0,r2=0;
    for(int row=0;row<m;++row) for(int col=0;col<n;++col) {
        double sum=0;
        for(int j=0;j<k;++j) sum+=double(__bfloat162float(hx[row*k+j]))*__bfloat162float(hw[col*k+j]);
        double d=__bfloat162float(got[row*n+col])-sum;
        max_abs=std::max(max_abs,std::abs(d)); r=std::max(r,std::abs(sum)); d2+=d*d; r2+=sum*sum;
    }
    require(max_abs<=.016*r && std::sqrt(d2/r2)<=.006,"BF16 O1 failed");
    std::cout<<"BF16 "<<k<<'x'<<n<<' '<<m<<' '<<std::scientific<<std::setprecision(8)<<max_abs<<' '<<.016*r<<' '<<std::sqrt(d2/r2)<<" PASS\n";
}
}
int main(int argc,char** argv) {
    try {
        require(argc==2,"usage: m1_gemm_e2e /tmp/tp_m1a_artifacts");
        audit_self_test();
        std::filesystem::path dir=argv[1]; tp::abi::DeviceSpec spec{}; check(tp::host::probe_device(0,spec));
        std::cout<<tp::host::format_device_spec(spec)<<'\n';
        tp::ops::KernelDispatchTable table; check(tp::ops::bind_dispatch_table(spec,table));
        require(table.bound && table.bf16_gemm && table.nvfp4_dequant && table.nvfp4_gemv_decode && table.nvfp4_gemm_prefill,"dispatch entries");
        require(!tp::ops::bind_dispatch_table(spec,table).ok(),"dispatch rebound");
        tp::ops::KernelDispatchTable invalid; auto caps=table.caps; caps.bf16=0;
        require(!tp::ops::bind_dispatch_table(spec,caps,invalid).ok(),"unsupported caps accepted");
        traps(dir,table);
        tp::abi::TargetProfile profile{}; profile.workspace_bytes=32u<<20;
        Buffer<std::uint8_t> workspace(profile.workspace_bytes); ReferenceBlas ref;
        std::cout<<"kind KxN M max_abs limit rel_l2 result\n";
        bf16_test(spec,profile,table,workspace);
        std::vector<int> batches{1,2,3,4,5,6,7,8,63,64,65,255,256,257,880,1024};
        for(auto [k,n]:std::array<std::pair<int,int>,4>{{{4096,12288},{12288,4096},{4096,8192},{4096,4096}}}) {
            auto host=load(dir/("real_"+std::to_string(k)+"_"+std::to_string(n)+".nvfp4"));
            require(host.k==k && host.n==n,"real projection shape mismatch");
            matrix_tests(host,table,spec,profile,ref,workspace,batches,"NVFP4");
        }
        Matrix small; small.n=259; small.k=32; small.s2=0.731f;
        small.packed.resize(std::size_t(small.n)*small.k/2); small.scales.resize(std::size_t(small.n)*small.k/16);
        for (std::size_t i=0;i<small.packed.size();++i) small.packed[i]=static_cast<std::uint8_t>(i);
        for (std::size_t i=0;i<small.scales.size();++i) small.scales[i]=static_cast<std::uint8_t>(0x30+i%16);
        matrix_tests(small,table,spec,profile,ref,workspace,{1,8,9,63},"TAIL");
        std::cout<<"PASS: 64/64 real-shape NVFP4 O1 cases; BF16 O1; tail/general-M; dispatch; zero observed post-warmup allocations; bit-exact CUDA Graph replay\n";
        return 0;
    } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
