#include "islands/gdn_island/gdn_state_island.hpp"
#include "core/device/numeric.cuh"

namespace tp::islands {
namespace {
__device__ float weight(cortex::gdn::Weight w, int i) {
    return w.type==cortex::gdn::WeightType::BF16
        ? __bfloat162float(static_cast<const __nv_bfloat16*>(w.data)[i])
        : static_cast<const float*>(w.data)[i];
}
__device__ float conv(const GdnStateIsland& x,int c,bool write) {
    float w[3];
    for(int j=0;j<3;++j) w[j]=x.initial_tail?x.initial_tail[j*8192+c]:0;
    float current=x.qkv[c], sum=0;
    for(int j=0;j<3;++j) sum=__fadd_rn(sum,__fmul_rn(w[j],weight(x.conv_weight,4*c+j)));
    sum=__fadd_rn(sum,__fmul_rn(current,weight(x.conv_weight,4*c+3)));
    if(write) {
        x.final_tail[c]=x.bf16_conv_boundary ? __bfloat162float(__float2bfloat16_rn(w[1])) : w[1];
        x.final_tail[8192+c]=x.bf16_conv_boundary ? __bfloat162float(__float2bfloat16_rn(w[2])) : w[2];
        x.final_tail[16384+c]=x.bf16_conv_boundary ? __bfloat162float(__float2bfloat16_rn(current)) : current;
    }
    float activated=sum*device::sigmoid(sum);
    return x.bf16_conv_boundary ? __bfloat162float(__float2bfloat16_rn(activated)) : activated;
}
template<int Rows> __global__ void state_kernel(GdnStateIsland x) {
    __shared__ float q[128],k[128],v[128],o[128],tile[128*Rows];
    __shared__ float qn,kn,alpha,beta,rms;
    int h=blockIdx.x,t=threadIdx.x,kh=h/2;
    q[t]=conv(x,kh*128+t,h%2==0);
    k[t]=conv(x,2048+kh*128+t,h%2==0);
    v[t]=conv(x,4096+h*128+t,true);
    __syncthreads();
    if(t==0) {
        float qs=0,ks=0;
        for(int d=0;d<128;++d) { qs=__fadd_rn(qs,__fmul_rn(q[d],q[d])); ks=__fadd_rn(ks,__fmul_rn(k[d],k[d])); }
        qn=sqrtf(qs+1e-6f); kn=sqrtf(ks+1e-6f);
        alpha=expf(-expf(x.A_log[h])*device::softplus(x.a[h]+x.dt_bias[h])); beta=device::sigmoid(x.b[h]);
    }
    __syncthreads();
    q[t]=(q[t]/qn)/sqrtf(128.f); k[t]=k[t]/kn;
    __syncthreads();
    for(int base=0;base<128;base+=Rows) {
        // A real Rows x 128 state tile; coalesced key-major global transfers.
        for(int i=t;i<128*Rows;i+=128) {
            int d=i/Rows,r=i%Rows;
            tile[i]=x.initial_state?x.initial_state[h*16384+d*128+base+r]*alpha:0;
        }
        __syncthreads();
        if(t<Rows) {
            float prediction=0;
            for(int d=0;d<128;++d) prediction=__fadd_rn(prediction,__fmul_rn(tile[d*Rows+t],k[d]));
            float delta=(v[base+t]-prediction)*beta, y=0;
            for(int d=0;d<128;++d) {
                float s=__fadd_rn(tile[d*Rows+t],__fmul_rn(k[d],delta)); tile[d*Rows+t]=s;
                y=__fadd_rn(y,__fmul_rn(s,q[d]));
            }
            o[base+t]=y;
        }
        __syncthreads();
        for(int i=t;i<128*Rows;i+=128) x.final_state[h*16384+(i/Rows)*128+base+i%Rows]=tile[i];
        __syncthreads();
    }
    if(t==0) {
        float sum=0;
        for(int d=0;d<128;++d) sum=__fadd_rn(sum,__fmul_rn(o[d],o[d]));
        rms=sqrtf(sum/128+x.eps);
    }
    __syncthreads();
    float z=x.z[h*128+t];
    x.output[h*128+t]=(o[t]/rms)*weight(x.norm_weight,t)*(z*device::sigmoid(z));
}
}
GdnIslandTileConfig select_gdn_island_tile(const abi::DeviceSpec& s) {
    // Reserve space for Q/K/V/O and scalars. Larger tiles amortize passes when
    // there are enough SMs for the 32 independent full-head CTAs.
    unsigned budget=s.max_smem_per_block/(s.sm_count<32?2u:1u);
    return {budget>=64*128*4+2080?64:(budget>=32*128*4+2080?32:16)};
}
host::Status gdn_state_island(const GdnStateIsland& x,GdnIslandTileConfig tile,cudaStream_t stream) {
    if(!x.qkv || !x.a || !x.b || !x.A_log || !x.dt_bias || !x.z || !x.conv_weight.data ||
       !x.norm_weight.data || !x.final_tail || !x.final_state || !x.output ||
       !(x.eps>0) || !std::isfinite(x.eps) || x.initial_tail==x.final_tail ||
       (x.conv_weight.type!=cortex::gdn::WeightType::FP32 && x.conv_weight.type!=cortex::gdn::WeightType::BF16) ||
       (x.norm_weight.type!=cortex::gdn::WeightType::FP32 && x.norm_weight.type!=cortex::gdn::WeightType::BF16))
        return {host::StatusCode::kInvalidArgument,"invalid GDN state island buffers/weights/epsilon"};
    switch(tile.tile_rows) {
    case 16: state_kernel<16><<<32,128,0,stream>>>(x); break;
    case 32: state_kernel<32><<<32,128,0,stream>>>(x); break;
    case 64: state_kernel<64><<<32,128,0,stream>>>(x); break;
    default: return {host::StatusCode::kInvalidArgument,"GDN tile rows must be 16,32,64"};
    }
    return host::Status::cuda(cudaGetLastError(),"GDN state island");
}
}
