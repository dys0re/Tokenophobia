#include "retina/vit/vit_encoder.hpp"
#include "core/host/device_probe.hpp"
#include <mma.h>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace tp::retina {
namespace {
using B=Bf16;
__device__ float f(float v) { return v; }
__device__ float f(B v) { return __bfloat162float(v); }
__device__ B b(float v) { return __float2bfloat16_rn(v); }
struct Moments { float mean, m2, count; };
__device__ Moments combine(Moments a,Moments c) {
    float total=a.count+c.count,delta=c.mean-a.mean;
    if(a.count==0) return c;
    if(c.count==0) return a;
    float ratio=c.count/total;
    return {a.mean+delta*ratio,a.m2+c.m2+delta*delta*a.count*ratio,total};
}
template<class T,class U> __global__ void norm_kernel(const T* x,U* y,const B* w,const B* bias) {
    __shared__ Moments partial[4];
    int row=blockIdx.x,tid=threadIdx.x;
    Moments m{0,0,0};
    for(int base=tid*4;base<1152;base+=128*4) {
        for(int j=0;j<4;++j) {
            float v=f(x[row*1152+base+j]),delta=v-m.mean;
            m.count+=1; m.mean+=delta/m.count; m.m2+=delta*(v-m.mean);
        }
    }
    for(int delta=16;delta;delta/=2) {
        Moments other{__shfl_down_sync(0xffffffff,m.mean,delta),__shfl_down_sync(0xffffffff,m.m2,delta),__shfl_down_sync(0xffffffff,m.count,delta)};
        if((tid%32)+delta<32) m=combine(m,other);
    }
    if(tid%32==0) partial[tid/32]=m;
    __syncthreads();
    if(tid<32) {
        m=tid<4 ? partial[tid]:Moments{0,0,0};
        for(int delta=16;delta;delta/=2) {
            Moments other{__shfl_down_sync(0xffffffff,m.mean,delta),__shfl_down_sync(0xffffffff,m.m2,delta),__shfl_down_sync(0xffffffff,m.count,delta)};
            if(tid+delta<32) m=combine(m,other);
        }
        if(tid==0) partial[0]=m;
    }
    __syncthreads(); m=partial[0];
    float inv=rsqrtf(m.m2/1152+1e-6f);
    for(int d=tid;d<1152;d+=128) y[row*1152+d]=static_cast<U>((f(x[row*1152+d])-m.mean)*inv*f(w[d])+f(bias[d]));
}
// Merger linears have BF16 boundaries, with exact (erf) GELU after fc1.
__global__ void finish_kernel(const float* x,B* y,const B* bias,int size,int cols,bool gelu) {
    int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=size) return;
    float v=f(b(x[i]+f(bias[i%cols])));
    if(gelu) v=.5f*v*(1+erff(v*.7071067811865475f));
    y[i]=b(v);
}
__global__ void position_kernel(const B* table,const int* indices,const float* coefficients,float* positions) {
    int i=blockIdx.x*256+threadIdx.x; if(i>=3520*1152) return;
    int t=i/1152,d=i%1152;
    float v=__fmul_rn(f(table[indices[t*4]*1152+d]),coefficients[t*4]);
    for(int j=1;j<4;++j) v=__fadd_rn(v,__fmul_rn(f(table[indices[t*4+j]*1152+d]),coefficients[t*4+j]));
    positions[i]=v;
}
__global__ void initialize_hidden(const float* patch,const float* pos,float* hidden) {
    int i=blockIdx.x*256+threadIdx.x; if(i<3520*1152) hidden[i]=patch[i]+pos[i];
}
__global__ void residual_kernel(float* hidden,const float* branch) {
    int i=blockIdx.x*256+threadIdx.x; if(i<3520*1152) hidden[i]+=branch[i];
}
__global__ void output_kernel(const float* hidden,B* output) {
    int i=blockIdx.x*256+threadIdx.x; if(i<3520*1152) output[i]=b(hidden[i]);
}
__global__ void split_kernel(const float* x,B* hi,B* lo,int size) {
    int i=blockIdx.x*256+threadIdx.x; if(i>=size) return;
    hi[i]=b(x[i]); lo[i]=b(x[i]-f(hi[i]));
}
__global__ void finish_fp32_kernel(const float* hi,const float* lo,float* y,const B* bias,int size,int cols,bool gelu) {
    int i=blockIdx.x*256+threadIdx.x; if(i>=size) return;
    float x=(hi[i]+(lo ? lo[i]:0.0f))+f(bias[i%cols]);
    if(gelu) x=.5f*x*(1+tanhf(.7978845608028654f*(x+.044715f*x*x*x)));
    y[i]=x;
}
// Q/K/V head-major, padded head dimension 80 for generic sm_80 WMMA.
__global__ void rope_kernel(const float* qkv,B* q,B* k,B* v,B* qlo,B* klo,B* vlo) {
    int i=blockIdx.x*256+threadIdx.x; if(i>=16*3520*80) return;
    int d=i%80,t=(i/80)%3520,h=i/(80*3520);
    if(d>=72) { q[i]=k[i]=v[i]=qlo[i]=klo[i]=vlo[i]=b(0); return; }
    int block=t/4,row=block/40*2+(t%4)/2,col=block%40*2+t%2;
    int j=d%36,axis=j/18,fr=j%18;
    float freq=1.0f/powf(10000.0f,float(2*fr)/36.0f);
    float phase=(axis ? col : row)*freq,c=cosf(phase),s=sinf(phase);
    int other=d<36 ? d+36 : d-36,base=t*3456+h*72;
    float qf=__fadd_rn(__fmul_rn(qkv[base+d],c),__fmul_rn(qkv[base+other],d<36 ? -s:s));
    float kf=__fadd_rn(__fmul_rn(qkv[base+1152+d],c),__fmul_rn(qkv[base+1152+other],d<36 ? -s:s));
    float vf=qkv[base+2304+d];
    q[i]=b(qf); qlo[i]=b(qf-f(q[i])); k[i]=b(kf); klo[i]=b(kf-f(k[i])); v[i]=b(vf); vlo[i]=b(vf-f(v[i]));
}
// Flash-style 32x64 tiles. FP32 QK/PV accumulators and online softmax;
// High/low BF16 Q/K/V and probability components retain approximately 14
// mantissa bits. All four cross-products accumulate in FP32, including low*low.
// No BF16 rounding occurs between encoder blocks.
// Storage is O(N*D), never O(N*N). No architecture-specific instructions.
__global__ void attention_kernel(const B* q,const B* k,const B* v,const B* qlo,const B* klo,const B* vlo,float* out) {
    using namespace nvcuda;
    __shared__ __align__(32) B qs[32*80],ks[64*80],vs[64*80];
    // Alias score and probability storage, row by row, after QK is consumed.
    __shared__ __align__(32) unsigned char tile_storage[32*64*sizeof(float)];
    float* scores=reinterpret_cast<float*>(tile_storage);
    B* ps=reinterpret_cast<B*>(tile_storage); B* ps_low=ps+64;
    __shared__ __align__(32) float acc[32*80],mx[32],den[32],alpha[32];
    int tid=threadIdx.x,warp=tid/32,h=blockIdx.y,start=blockIdx.x*32;
    for(int i=tid;i<32*80;i+=256) { qs[i]=q[(h*3520+start+i/80)*80+i%80]; acc[i]=0; }
    if(tid<32) { mx[tid]=-INFINITY; den[tid]=0; }
    __syncthreads();
    for(int kb=0;kb<3520;kb+=64) {
        for(int i=tid;i<64*80;i+=256) {
            int t=kb+i/80,d=i%80;
            ks[i]=t<3520 ? k[(h*3520+t)*80+d]:b(0);
            vs[i]=t<3520 ? v[(h*3520+t)*80+d]:b(0);
        }
        __syncthreads();
        if(warp<8) {
            wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::col_major> bb;
            wmma::fragment<wmma::accumulator,16,16,16,float> c;
            wmma::fill_fragment(c,0.0f);
            for(int d=0;d<80;d+=16) {
                wmma::load_matrix_sync(a,qs+(warp/4)*16*80+d,80); wmma::load_matrix_sync(bb,ks+(warp%4)*16*80+d,80);
                wmma::mma_sync(c,a,bb,c);
                wmma::load_matrix_sync(a,qlo+(h*3520+start+(warp/4)*16)*80+d,80);
                wmma::mma_sync(c,a,bb,c);
                wmma::load_matrix_sync(bb,klo+(h*3520+kb+(warp%4)*16)*80+d,80);
                wmma::mma_sync(c,a,bb,c);
                wmma::load_matrix_sync(a,qs+(warp/4)*16*80+d,80);
                wmma::mma_sync(c,a,bb,c);
            }
            wmma::store_matrix_sync(scores+(warp/4)*16*64+(warp%4)*16,c,64,wmma::mem_row_major);
        }
        __syncthreads();
        // One warp per softmax row; four rows per warp. No serial 64-exp loop.
        for(int r=warp;r<32;r+=8) {
            int lane=tid%32;
            float s0=kb+lane<3520 ? scores[r*64+lane]*.11785113019775792f : -INFINITY;
            float s1=kb+lane+32<3520 ? scores[r*64+lane+32]*.11785113019775792f : -INFINITY;
            float m=fmaxf(mx[r],fmaxf(s0,s1));
            for(int delta=16;delta;delta/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,delta));
            float p0=expf(s0-m),p1=expf(s1-m),sum=p0+p1;
            for(int delta=16;delta;delta/=2) sum+=__shfl_xor_sync(0xffffffff,sum,delta);
            ps[r*128+lane]=b(p0); ps[r*128+lane+32]=b(p1);
            ps_low[r*128+lane]=b(p0-f(ps[r*128+lane]));
            ps_low[r*128+lane+32]=b(p1-f(ps[r*128+lane+32]));
            if(lane==0) {
                float a=expf(mx[r]-m);
                alpha[r]=a; den[r]=den[r]*a+sum; mx[r]=m;
            }
        }
        __syncthreads();
        for(int i=tid;i<32*80;i+=256) acc[i]*=alpha[i/80];
        __syncthreads();
        for(int output_tile=warp;output_tile<10;output_tile+=8) {
            int row_offset=(output_tile/5)*16,col_offset=(output_tile%5)*16;
            wmma::fragment<wmma::matrix_a,16,16,16,B,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,B,wmma::row_major> bb;
            wmma::fragment<wmma::accumulator,16,16,16,float> c;
            wmma::load_matrix_sync(c,acc+row_offset*80+col_offset,80,wmma::mem_row_major);
            for(int j=0;j<64;j+=16) {
                wmma::load_matrix_sync(a,ps+row_offset*128+j,128); wmma::load_matrix_sync(bb,vs+j*80+col_offset,80);
                wmma::mma_sync(c,a,bb,c);
                wmma::load_matrix_sync(a,ps_low+row_offset*128+j,128);
                wmma::mma_sync(c,a,bb,c);
                wmma::load_matrix_sync(bb,vlo+(h*3520+kb+j)*80+col_offset,80);
                wmma::mma_sync(c,a,bb,c);
                wmma::load_matrix_sync(a,ps+row_offset*128+j,128);
                wmma::mma_sync(c,a,bb,c);
            }
            wmma::store_matrix_sync(acc+row_offset*80+col_offset,c,80,wmma::mem_row_major);
        }
        __syncthreads();
    }
    for(int i=tid;i<32*80;i+=256) {
        int r=i/80,d=i%80;
        if(d<72) out[(start+r)*1152+h*72+d]=acc[i]/den[r];
    }
}
}
namespace detail {
void check(host::Status s) { if(!s) throw std::runtime_error(s.message()); }
void check(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
void layer_norm(const B* x,B* y,VitLinear w,int rows,cudaStream_t s) { norm_kernel<<<rows,128,0,s>>>(x,y,w.weight,w.bias); }
void finish_linear(const float* x,B* y,const B* bias,int rows,int cols,bool gelu,cudaStream_t s) {
    finish_kernel<<<(rows*cols+255)/256,256,0,s>>>(x,y,bias,rows*cols,cols,gelu);
}
}
struct VitEncoder::Impl {
    VitWeights w{}; void* storage{}; std::size_t bytes{};
    B *input{},*xhi{},*xlo{},*q{},*k{},*v{},*qlo{},*klo{},*vlo{};
    float *hidden{},*pos{},*norm{},*qkv{},*context{},*mlp{},*projected{},*projected_low{};
    void* gemm_workspace{};
    ops::Bf16GemmPlan patch,qkv_plan,proj,fc1,fc2;
    ~Impl() { if(storage) cudaFree(storage); }
};
VitEncoder::VitEncoder() = default;
VitEncoder::~VitEncoder() = default;
std::size_t VitEncoder::workspace_bytes() const { return impl_ ? impl_->bytes : 0; }
void VitEncoder::initialize(const VitWeights& weights) {
    if(impl_) throw std::runtime_error("ViT already initialized");
    auto p=std::make_unique<Impl>(); p->w=weights;
    constexpr std::size_t gemm_bytes=32ull<<20;
    std::size_t offset=0;
    auto reserve=[&](std::size_t n) { auto o=offset; offset=(offset+n+255)&~std::size_t(255); return o; };
    auto in=reserve(3520ull*1536*2),hi=reserve(3520ull*1152*4),no=reserve(3520ull*1152*4);
    auto qkv=reserve(3520ull*3456*4),ctx=reserve(3520ull*1152*4),mlp=reserve(3520ull*4304*4);
    auto q=reserve(16ull*3520*80*2),k=reserve(16ull*3520*80*2),v=reserve(16ull*3520*80*2);
    auto po=reserve(3520ull*1152*4),fp=reserve(3520ull*4304*4),ws=reserve(gemm_bytes);
    auto xhi=reserve(3520ull*4304*2),xlo=reserve(3520ull*4304*2),flo=reserve(3520ull*4304*4);
    auto qlo=reserve(16ull*3520*80*2),klo=reserve(16ull*3520*80*2),vlo=reserve(16ull*3520*80*2);
    detail::check(cudaMalloc(&p->storage,offset)); p->bytes=offset;
    auto ptr=[&](std::size_t o) { return static_cast<char*>(p->storage)+o; };
    p->input=reinterpret_cast<B*>(ptr(in)); p->hidden=reinterpret_cast<float*>(ptr(hi)); p->norm=reinterpret_cast<float*>(ptr(no));
    p->qkv=reinterpret_cast<float*>(ptr(qkv)); p->context=reinterpret_cast<float*>(ptr(ctx)); p->mlp=reinterpret_cast<float*>(ptr(mlp));
    p->q=reinterpret_cast<B*>(ptr(q)); p->k=reinterpret_cast<B*>(ptr(k)); p->v=reinterpret_cast<B*>(ptr(v));
    p->pos=reinterpret_cast<float*>(ptr(po)); p->projected=reinterpret_cast<float*>(ptr(fp)); p->gemm_workspace=ptr(ws);
    p->xhi=reinterpret_cast<B*>(ptr(xhi)); p->xlo=reinterpret_cast<B*>(ptr(xlo));
    p->qlo=reinterpret_cast<B*>(ptr(qlo)); p->klo=reinterpret_cast<B*>(ptr(klo)); p->vlo=reinterpret_cast<B*>(ptr(vlo));
    p->projected_low=reinterpret_cast<float*>(ptr(flo));
    abi::DeviceSpec spec{}; int device{}; detail::check(cudaGetDevice(&device)); detail::check(host::probe_device(device,spec));
    abi::TargetProfile profile{}; profile.workspace_bytes=gemm_bytes;
    auto prepare=[&](ops::Bf16GemmPlan& plan,int n,int kdim,const B* x,const B* w) {
        detail::check(plan.prepare(spec,profile,{3520,n,kdim,kdim,kdim,n,true},x,w,p->projected,p->gemm_workspace,gemm_bytes));
    };
    prepare(p->patch,1152,1536,p->input,weights.patch.weight);
    prepare(p->qkv_plan,3456,1152,p->xhi,weights.blocks[0].qkv.weight);
    prepare(p->proj,1152,1152,p->xhi,weights.blocks[0].proj.weight);
    prepare(p->fc1,4304,1152,p->xhi,weights.blocks[0].fc1.weight);
    prepare(p->fc2,1152,4304,p->xhi,weights.blocks[0].fc2.weight);
    std::vector<int> indices(3520*4); std::vector<float> coefficients(3520*4);
    // torch.linspace on CPU computes the second half from the endpoint.
    auto lin=[](int i,int n) { float step=47.0f/float(n-1); return i<n/2 ? float(i)*step : std::fma(-float(n-i-1),step,47.0f); };
    for(int t=0;t<3520;++t) {
        int r=t/4/40*2+t%4/2,c=t/4%40*2+t%2;
        float y=lin(r,44),x=lin(c,80),dy=y-int(y),dx=x-int(x);
        int yl=int(y),yh=std::min(yl+1,47),xl=int(x),xh=std::min(xl+1,47);
        int ix[4]={yl*48+xl,yl*48+xh,yh*48+xl,yh*48+xh};
        float cs[4]={(1-dy)*(1-dx),(1-dy)*dx,dy*(1-dx),dy*dx};
        for(int j=0;j<4;++j) { indices[t*4+j]=ix[j]; coefficients[t*4+j]=cs[j]; }
    }
    int* di{}; float* dc{};
    try {
        detail::check(cudaMalloc(&di,indices.size()*sizeof(int))); detail::check(cudaMalloc(&dc,coefficients.size()*sizeof(float)));
        detail::check(cudaMemcpy(di,indices.data(),indices.size()*sizeof(int),cudaMemcpyHostToDevice));
        detail::check(cudaMemcpy(dc,coefficients.data(),coefficients.size()*sizeof(float),cudaMemcpyHostToDevice));
        position_kernel<<<(3520*1152+255)/256,256>>>(weights.pos_embed,di,dc,p->pos);
        detail::check(cudaDeviceSynchronize());
    } catch(...) { cudaFree(di); cudaFree(dc); throw; }
    detail::check(cudaFree(di)); detail::check(cudaFree(dc));
    impl_=std::move(p);
}
host::Status VitEncoder::forward(const B* patches,B* output,cudaStream_t s) {
    if(!impl_ || !patches || !output) return {host::StatusCode::kInvalidArgument,"ViT requires initialized weights and nonnull fixed-grid tensors"};
    auto& p=*impl_;
    auto linear=[&](ops::Bf16GemmPlan& plan,const float* x,VitLinear w,float* y,bool gelu) {
        int kdim=plan.shape().k,n=plan.shape().n;
        split_kernel<<<(3520*kdim+255)/256,256,0,s>>>(x,p.xhi,p.xlo,3520*kdim);
        auto status=plan.run(p.xhi,w.weight,p.projected,s); if(!status) return status;
        status=plan.run(p.xlo,w.weight,p.projected_low,s); if(!status) return status;
        finish_fp32_kernel<<<(3520*n+255)/256,256,0,s>>>(p.projected,p.projected_low,y,w.bias,3520*n,n,gelu);
        return status;
    };
    auto st=cudaMemcpyAsync(p.input,patches,3520ull*1536*2,cudaMemcpyDeviceToDevice,s);
    if(st!=cudaSuccess) return host::Status::cuda(st,"patch copy");
    auto status=p.patch.run(p.input,p.w.patch.weight,p.projected,s); if(!status) return status;
    finish_fp32_kernel<<<(3520*1152+255)/256,256,0,s>>>(p.projected,nullptr,p.norm,p.w.patch.bias,3520*1152,1152,false);
    initialize_hidden<<<(3520*1152+255)/256,256,0,s>>>(p.norm,p.pos,p.hidden);
    for(const auto& w:p.w.blocks) {
        norm_kernel<<<3520,128,0,s>>>(p.hidden,p.norm,w.norm1.weight,w.norm1.bias);
        status=linear(p.qkv_plan,p.norm,w.qkv,p.qkv,false); if(!status) return status;
        rope_kernel<<<(16*3520*80+255)/256,256,0,s>>>(p.qkv,p.q,p.k,p.v,p.qlo,p.klo,p.vlo);
        attention_kernel<<<dim3(110,16),256,0,s>>>(p.q,p.k,p.v,p.qlo,p.klo,p.vlo,p.context);
        status=linear(p.proj,p.context,w.proj,p.context,false); if(!status) return status;
        residual_kernel<<<(3520*1152+255)/256,256,0,s>>>(p.hidden,p.context);
        norm_kernel<<<3520,128,0,s>>>(p.hidden,p.norm,w.norm2.weight,w.norm2.bias);
        status=linear(p.fc1,p.norm,w.fc1,p.mlp,true); if(!status) return status;
        status=linear(p.fc2,p.mlp,w.fc2,p.context,false); if(!status) return status;
        residual_kernel<<<(3520*1152+255)/256,256,0,s>>>(p.hidden,p.context);
    }
    output_kernel<<<(3520*1152+255)/256,256,0,s>>>(p.hidden,output);
    return host::Status::cuda(cudaGetLastError(),"ViT output");
}
}
