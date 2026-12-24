#include "retina/merger/spatial_merger.hpp"
#include "core/host/device_probe.hpp"
#include <stdexcept>
namespace tp::retina {
namespace {
__global__ void positions_kernel(std::int32_t* positions,abi::PositionPlan* plan,int origin) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<880) { positions[i]=origin; positions[880+i]=origin+i/40; positions[1760+i]=origin+i%40; }
    if(i==0) *plan={reinterpret_cast<std::uint64_t>(positions),reinterpret_cast<std::uint64_t>(positions+880),
                   reinterpret_cast<std::uint64_t>(positions+1760),880,0};
}
}
struct SpatialMerger::Impl {
    VitWeights w{}; void* storage{}; std::size_t bytes{};
    Bf16* activation{}; float* projected{}; void* workspace{};
    std::int32_t* positions{}; abi::PositionPlan* device_plan{};
    ops::Bf16GemmPlan fc1,fc2;
    ~Impl() { if(storage) cudaFree(storage); }
};
SpatialMerger::SpatialMerger()=default;
SpatialMerger::~SpatialMerger()=default;
std::size_t SpatialMerger::workspace_bytes() const { return impl_ ? impl_->bytes : 0; }
void SpatialMerger::initialize(const VitWeights& w) {
    if(impl_) throw std::runtime_error("merger already initialized");
    auto p=std::make_unique<Impl>(); p->w=w;
    constexpr std::size_t n=880ull*4608,ws=32ull<<20;
    p->bytes=n*(sizeof(Bf16)+sizeof(float))+ws+10752+256;
    detail::check(cudaMalloc(&p->storage,p->bytes));
    auto base=static_cast<char*>(p->storage);
    p->activation=reinterpret_cast<Bf16*>(base);
    p->projected=reinterpret_cast<float*>(p->activation+n);
    p->workspace=p->projected+n; p->positions=reinterpret_cast<std::int32_t*>(static_cast<char*>(p->workspace)+ws);
    p->device_plan=reinterpret_cast<abi::PositionPlan*>(reinterpret_cast<char*>(p->positions)+10752);
    abi::DeviceSpec spec{}; int device{}; detail::check(cudaGetDevice(&device)); detail::check(host::probe_device(device,spec));
    abi::TargetProfile profile{}; profile.workspace_bytes=ws;
    detail::check(p->fc1.prepare(spec,profile,{880,4608,4608,4608,4608,4608,true},p->activation,w.merger_fc1.weight,p->projected,p->workspace,ws));
    detail::check(p->fc2.prepare(spec,profile,{880,4096,4608,4608,4608,4096,true},p->activation,w.merger_fc2.weight,p->projected,p->workspace,ws));
    impl_=std::move(p);
}
host::Status SpatialMerger::forward(const Bf16* hidden,Bf16* output,abi::VisualTokenPlan& visual,
                                   abi::PositionPlan& pos,std::uint64_t frame_id,std::int32_t origin,cudaStream_t s) {
    if(!impl_ || !hidden || !output || origin<0 || origin>2147483607)
        return {host::StatusCode::kInvalidArgument,"invalid dense merger input/origin"};
    auto& p=*impl_;
    // The normalized input is dead after fc1, so its buffer holds the GELU output.
    detail::layer_norm(hidden,p.activation,p.w.merger_norm,3520,s);
    auto st=p.fc1.run(p.activation,p.w.merger_fc1.weight,p.projected,s); if(!st) return st;
    detail::finish_linear(p.projected,p.activation,p.w.merger_fc1.bias,880,4608,true,s);
    st=p.fc2.run(p.activation,p.w.merger_fc2.weight,p.projected,s); if(!st) return st;
    detail::finish_linear(p.projected,output,p.w.merger_fc2.bias,880,4096,false,s);
    positions_kernel<<<4,256,0,s>>>(p.positions,p.device_plan,origin);
    pos={reinterpret_cast<std::uint64_t>(p.positions),reinterpret_cast<std::uint64_t>(p.positions+880),
         reinterpret_cast<std::uint64_t>(p.positions+1760),880,0};
    visual={reinterpret_cast<std::uint64_t>(output),reinterpret_cast<std::uint64_t>(p.device_plan),frame_id,880,0,880,4096,0,0};
    return host::Status::cuda(cudaGetLastError(),"spatial merger");
}
}
