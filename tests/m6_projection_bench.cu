#include "tests/m1_test_utils.hpp"
#include "core/host/device_probe.hpp"
#include "cortex/ops/nvfp4/nvfp4_ops.hpp"

#include <cublas_v2.h>
#include <array>
#include <bit>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>

namespace {
using namespace m1;
using tp::ops::Nvfp4Weight;
using Bf16=__nv_bfloat16;
using tp::abi::DType;

struct Shape { int k, n, count; };
constexpr Shape shapes[]={{4096,12288,64},{12288,4096,32},{4096,8192,24},{4096,4096,48}};
constexpr int batches[]={1,2,4,8,64,256,923};

struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(s); }
};
struct Event {
    cudaEvent_t e{};
    Event() { check(cudaEventCreate(&e)); }
    ~Event() { cudaEventDestroy(e); }
};
struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t exec{};
    template<class Run> Graph(cudaStream_t stream,Run run) {
        check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
        run(stream);
        check(cudaStreamEndCapture(stream,&graph));
        check(cudaGraphInstantiate(&exec,graph,0));
    }
    ~Graph() {
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
    }
    void launch(cudaStream_t stream) const { check(cudaGraphLaunch(exec,stream)); }
};
void blas(cublasStatus_t status) { require(status==CUBLAS_STATUS_SUCCESS,"FP32 cuBLAS reference"); }
struct ReferenceBlas {
    cublasHandle_t h{};
    ReferenceBlas() {
        blas(cublasCreate(&h));
        blas(cublasSetMathMode(h,CUBLAS_PEDANTIC_MATH));
    }
    ~ReferenceBlas() { cublasDestroy(h); }
};

__host__ __device__ float scale_ref(unsigned code) {
    unsigned exp=(code>>3)&15, mant=code&7;
    float value=exp ? ldexpf(float(8+mant),int(exp)-10) : float(mant)/512;
    if ((code&127)==127) value=NAN;
    return copysignf(value,(code&128) ? -1.0f : 1.0f);
}
constexpr float fp4_ref[]={0,.5,1,1.5,2,3,4,6,-0.0f,-.5,-1,-1.5,-2,-3,-4,-6};

__global__ void conversions(float* out) {
    const unsigned code=threadIdx.x;
    out[code]=tp::ops::e4m3_to_fp32(code);
    out[256+code]=scale_ref(code);
    if (code<16) out[512+code]=tp::ops::e2m1_to_fp32(code);
}
bool float_equal(float a,float b) { return std::bit_cast<unsigned>(a)==std::bit_cast<unsigned>(b); }
void verify_conversions() {
    Buffer<float> out(528);
    conversions<<<1,256>>>(out.p);
    check(cudaGetLastError());
    auto got=out.download();
    for (unsigned i=0;i<256;++i) {
        require(float_equal(got[i],got[256+i]),"E4M3 device bit pattern differs from legacy conversion");
        require(float_equal(tp::ops::e4m3_to_fp32(i),scale_ref(i)),"E4M3 host bit pattern");
    }
    for (unsigned i=0;i<16;++i) {
        require(float_equal(got[512+i],fp4_ref[i]),"E2M1 device bit pattern");
        require(float_equal(tp::ops::e2m1_to_fp32(i),fp4_ref[i]),"E2M1 host bit pattern");
    }
    std::cout<<"PASS 256 E4M3 and 16 E2M1 codes, including signed zeros and NaN bits\n";
}

struct Matrix {
    Shape shape;
    std::vector<std::uint8_t> packed, scales;
    float s2{};
    explicit Matrix(Shape dims)
        :shape(dims),packed(std::size_t(dims.k)*dims.n/2),scales(packed.size()/8) {}
    std::vector<float> reconstruct() const {
        std::vector<float> decoded(packed.size()*2);
        for (std::size_t group=0;group<scales.size();++group) {
            const float scale=scale_ref(scales[group])*s2;
            for (unsigned i=0;i<16;++i) {
                const unsigned code=(packed[group*8+i/2]>>(4*(i%2)))&15;
                decoded[group*16+i]=fp4_ref[code]*scale;
            }
        }
        return decoded;
    }
};
Matrix load(const std::filesystem::path& dir,Shape shape) {
    Matrix result(shape);
    const int k=shape.k,n=shape.n;
    auto bytes=read<std::uint8_t>(dir/("real_"+std::to_string(k)+"_"+std::to_string(n)+".nvfp4"));
    require(bytes.size()==20+result.packed.size()+result.scales.size(),"fixture bytes");
    std::array<std::uint32_t,4> header{};
    std::memcpy(header.data(),bytes.data(),16);
    require(header==std::array<std::uint32_t,4>{unsigned(n),unsigned(k),16,1},"fixture shape or encoding");
    std::memcpy(result.packed.data(),bytes.data()+16,result.packed.size());
    std::memcpy(result.scales.data(),bytes.data()+16+result.packed.size(),result.scales.size());
    std::memcpy(&result.s2,bytes.data()+bytes.size()-4,4);
    return result;
}
Matrix tail() {
    Matrix result({32,259,1});
    result.s2=0.731f;
    for (std::size_t i=0;i<result.packed.size();++i) result.packed[i]=std::uint8_t(i);
    for (std::size_t i=0;i<result.scales.size();++i) {
        unsigned code=i%256;
        result.scales[i]=std::uint8_t((code&127)==127 ? code-1 : code);
    }
    return result;
}

struct Pool {
    const Shape shape;
    const std::size_t packed_bytes,scale_bytes,projection_bytes;
    Buffer<std::uint8_t> weights;
    Buffer<float> scale2;

    Pool(const Matrix& host,int count)
        :shape(host.shape),packed_bytes(host.packed.size()),scale_bytes(host.scales.size()),
         projection_bytes(packed_bytes+scale_bytes),weights(projection_bytes*count),scale2(1) {
        scale2.upload(&host.s2,1);
        weights.upload(host.packed);
        check(cudaMemcpy(weights.p+packed_bytes,host.scales.data(),scale_bytes,cudaMemcpyHostToDevice));
        for (int i=1;i<count;++i)
            check(cudaMemcpy(weights.p+i*projection_bytes,weights.p,projection_bytes,cudaMemcpyDeviceToDevice));
    }
    Nvfp4Weight view(int index) const {
        const auto* p=weights.p+index*projection_bytes;
        return {p,p+packed_bytes,scale2.p,shape.n,shape.k};
    }
};

void verify_dequant(Nvfp4Weight w,const std::vector<float>& ref,int offset) {
    Buffer<std::uint8_t> fp(ref.size()*sizeof(float)+offset),bf(ref.size()*sizeof(Bf16)+offset);
    auto run=[&](cudaStream_t stream) {
        check(tp::ops::nvfp4_dequant(w,fp.p+offset,DType::FP32,stream));
        check(tp::ops::nvfp4_dequant(w,bf.p+offset,DType::BF16,stream));
    };
    check(cudaMemset(fp.p,0,fp.count));
    check(cudaMemset(bf.p,0,bf.count));
    run(nullptr);
    const auto fp_out=fp.download();
    const auto bf_out=bf.download();
    require(std::memcmp(fp_out.data()+offset,ref.data(),ref.size()*sizeof(float))==0,"FP32 dequant bits");
    for (std::size_t i=0;i<ref.size();++i) {
        const auto expected=__float2bfloat16_rn(ref[i]);
        require(std::memcmp(bf_out.data()+offset+i*sizeof(Bf16),&expected,sizeof(Bf16))==0,"BF16 dequant bits");
    }
    { AllocationGuard guard; run(nullptr); guard.finish(); }
    check(cudaMemset(fp.p,0,fp.count));
    check(cudaMemset(bf.p,0,bf.count));
    graph_check(run);
    require(fp.download()==fp_out,"FP32 dequant graph bits");
    require(bf.download()==bf_out,"BF16 dequant graph bits");
}

void verify_projection(const Matrix& host,Nvfp4Weight weight,const tp::abi::DeviceSpec& spec,
                       const tp::abi::TargetProfile& profile,Buffer<std::uint8_t>& workspace,
                       ReferenceBlas& reference,int offset) {
    const int k=weight.k, n=weight.n;
    const auto decoded=host.reconstruct();
    verify_dequant(weight,decoded,offset);
    Buffer<float> wf(decoded.size());
    wf.upload(decoded);
    for (int m:batches) {
        auto hx=activations(m,k);
        std::vector<float> hxf(hx.size());
        std::transform(hx.begin(),hx.end(),hxf.begin(),[](Bf16 x){return __bfloat162float(x);});
        Buffer<Bf16> x(hx.size()+offset),y(std::size_t(m)*n);
        check(cudaMemcpy(x.p+offset,hx.data(),hx.size()*sizeof(Bf16),cudaMemcpyHostToDevice));
        Buffer<float> xf(hxf.size()), ref(y.count);
        xf.upload(hxf);
        const float alpha=1, beta=0;
        blas(cublasSgemm(reference.h,CUBLAS_OP_T,CUBLAS_OP_N,n,m,k,
                         &alpha,wf.p,k,xf.p,k,&beta,ref.p,n));
        tp::ops::Nvfp4PrefillPlan plan;
        if (m>8) {
            const int tile_rows=n==259 ? 128 : 0;
            check(plan.prepare(spec,profile,weight,m,x.p+offset,y.p,workspace.p,workspace.count,tile_rows));
        }
        auto run=[&](cudaStream_t stream) {
            if (m<=8) check(tp::ops::nvfp4_gemv_decode(weight,x.p+offset,y.p,m,stream));
            else check(plan.run(weight,x.p+offset,y.p,stream));
        };
        run(nullptr);
        { AllocationGuard guard; run(nullptr); guard.finish(); }
        const auto golden=ref.download();
        const auto eager=y.download();
        check(cudaMemset(y.p,0,y.count*sizeof(Bf16)));
        graph_check(run);
        require(std::memcmp(eager.data(),y.download().data(),y.count*sizeof(Bf16))==0,"projection graph bits");
        double r=0,max_abs=0,ref_sq=0,error_sq=0;
        for (std::size_t i=0;i<golden.size();++i) {
            const double a=__bfloat162float(eager[i]),b=golden[i],d=a-b;
            require(std::isfinite(a) && std::isfinite(b),"non-finite projection");
            r=std::max(r,std::abs(b)); max_abs=std::max(max_abs,std::abs(d));
            ref_sq+=b*b; error_sq+=d*d;
        }
        const double rel=std::sqrt(error_sq/std::max(ref_sq,1e-30));
        const bool pass=max_abs<=.02*r && rel<=.008;
        std::cout<<k<<'x'<<n<<" M="<<m<<" max_abs="<<std::scientific<<max_abs
                 <<" limit="<<.02*r<<" rel_l2="<<rel<<' '<<(pass?"PASS":"FAIL")<<'\n';
        require(pass,"O1 gate");
    }
}

template<class Run> float timed(Run run,cudaStream_t stream) {
    Graph graph(stream,run);
    graph.launch(stream);
    check(cudaStreamSynchronize(stream));
    { AllocationGuard guard; graph.launch(stream); guard.finish(); }
    std::array<float,5> runs{};
    Event start, end;
    for (auto& ms:runs) {
        check(cudaEventRecord(start.e,stream));
        graph.launch(stream);
        check(cudaEventRecord(end.e,stream));
        check(cudaEventSynchronize(end.e));
        check(cudaEventElapsedTime(&ms,start.e,end.e));
    }
    std::sort(runs.begin(),runs.end());
    return runs[runs.size()/2];
}

void print_timing(int m,const std::string& label,int count,float ms,std::size_t weights,std::size_t bytes) {
    std::cout<<std::fixed<<std::setprecision(6)<<m<<' '<<label<<' '<<count<<' '<<ms<<' '<<ms/count<<' '
             <<bytes/(ms*1e6)<<' '<<(2.0*m*weights)/(ms*1e9)<<'\n';
}
bool benchmark(const std::vector<std::unique_ptr<Pool>>& pools,const tp::abi::DeviceSpec& spec,
               const tp::abi::TargetProfile& profile,Buffer<std::uint8_t>& workspace) {
    Stream stream;
    bool passed=true;
    int projection_count=0;
    std::size_t total_bytes=0,total_weights=0;
    for (const auto& pool:pools) {
        projection_count+=pool->shape.count;
        total_bytes+=pool->weights.count;
        total_weights+=pool->packed_bytes*2*pool->shape.count;
        // Even across repeated per-shape sweeps, a given buffer is revisited
        // only after reading the other distinct buffers in this shape.
        require(pool->weights.count-pool->projection_bytes>spec.l2_bytes,"weight reuse distance fits in L2");
    }
    require(projection_count==168,"weighted projection count");
    std::cout<<"Cold pool bytes "<<total_bytes<<" L2 bytes "<<spec.l2_bytes<<'\n'
             <<"M KxN count sweep_ms ms_per_projection packed_and_scale_GB/s TFLOP/s\n";
    for (auto [m,limit]:std::array<std::pair<int,float>,3>{{{1,19},{8,28},{923,360}}}) {
        std::vector<std::unique_ptr<Buffer<Bf16>>> xs,ys;
        std::vector<std::unique_ptr<tp::ops::Nvfp4PrefillPlan>> plans;
        for (const auto& pool:pools) {
            const int k=pool->shape.k,n=pool->shape.n;
            xs.push_back(std::make_unique<Buffer<Bf16>>(std::size_t(m)*k));
            ys.push_back(std::make_unique<Buffer<Bf16>>(std::size_t(m)*n));
            xs.back()->upload(activations(m,k));
            plans.push_back(std::make_unique<tp::ops::Nvfp4PrefillPlan>());
            if (m>8) check(plans.back()->prepare(spec,profile,pool->view(0),m,xs.back()->p,ys.back()->p,
                                                 workspace.p,workspace.count,0,stream.s));
        }
        auto sweep=[&](std::size_t i,cudaStream_t s) {
            const auto& pool=*pools[i];
            for (int j=0;j<pool.shape.count;++j) {
                auto w=pool.view(j);
                if (m<=8) check(tp::ops::nvfp4_gemv_decode(w,xs[i]->p,ys[i]->p,m,s));
                else check(plans[i]->run(w,xs[i]->p,ys[i]->p,s));
            }
        };
        for (std::size_t i=0;i<pools.size();++i) {
            const auto& pool=*pools[i];
            const float ms=timed([&](cudaStream_t s){sweep(i,s);},stream.s);
            print_timing(m,std::to_string(pool.shape.k)+"x"+std::to_string(pool.shape.n),pool.shape.count,
                         ms,pool.packed_bytes*2*pool.shape.count,pool.weights.count);
        }
        const float ms=timed([&](cudaStream_t s){
            for (std::size_t i=0;i<pools.size();++i) sweep(i,s);
        },stream.s);
        print_timing(m,"weighted",projection_count,ms,total_weights,total_bytes);
        std::cout<<"Gate <= "<<limit<<" ms "<<(ms<=limit?"PASS":"FAIL")<<std::endl;
        passed &= ms<=limit;
    }
    return passed;
}
}

int main(int argc,char** argv) {
    try {
        require(argc==2 || (argc==3 && std::string(argv[2])=="--timing-only"),
                "usage: m6_projection_bench FIXTURE_DIR [--timing-only]");
        tp::abi::DeviceSpec spec{};
        check(tp::host::probe_device(0,spec));
        std::cout<<tp::host::format_device_spec(spec)<<std::endl;
        tp::abi::TargetProfile profile{};
        profile.workspace_bytes=32u<<20;
        Buffer<std::uint8_t> workspace(profile.workspace_bytes);
        const bool verify=argc==2;
        std::vector<std::unique_ptr<Pool>> pools;
        if (verify) {
            audit_self_test();
            verify_conversions();
            ReferenceBlas reference;
            for (const auto shape:shapes) {
                const auto host=load(argv[1],shape);
                Pool single(host,1);
                verify_projection(host,single.view(0),spec,profile,workspace,reference,0);
            }
            const auto host=tail();
            Buffer<std::uint8_t> packed(host.packed.size()+4),scales(host.scales.size());
            Buffer<float> scale2(1);
            check(cudaMemcpy(packed.p+4,host.packed.data(),host.packed.size(),cudaMemcpyHostToDevice));
            scales.upload(host.scales);
            scale2.upload(&host.s2,1);
            verify_projection(host,{packed.p+4,scales.p,scale2.p,host.shape.n,host.shape.k},
                              spec,profile,workspace,reference,1);
            std::cout<<"PASS all 35 O1 cases, bit-exact dequantization and graph replay, and allocation audit\n";
        }
        for (const auto shape:shapes) pools.push_back(std::make_unique<Pool>(load(argv[1],shape),shape.count));
        return benchmark(pools,spec,profile,workspace) ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr<<"FAIL "<<e.what()<<'\n';
        return 1;
    }
}
