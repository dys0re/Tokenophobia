#include "motor/decision/decision_probe.hpp"
#include <cmath>

namespace tp::motor {
namespace {
__global__ void probe(const __nv_bfloat16* hidden, const float* weights,
    const float* bias, DecisionProbeConfig c, abi::DecisionResult* decisions,
    HeadResult* heads, float* diagnostics) {
    __shared__ float logits[64];
    int lane = threadIdx.x % 32, channel = threadIdx.x / 32;
    float sum = 0;
    if (channel < c.dimension) {
        for (int d = lane; d < 4096; d += 32)
            sum += __bfloat162float(hidden[blockIdx.x*4096+d])*weights[channel*4096+d];
        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffffu,sum,offset);
        if (lane == 0) logits[channel] = sum+bias[channel];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        abi::DecisionResult r{};
        float probs[64];
        for (int i = 0; i < c.dimension; ++i) probs[i] = logits[i];
        for (int i = 0; i < 3; ++i) {
            probs[i] = 1.f/(1.f+expf(-logits[i]/c.temperature));
            if (probs[i] >= c.thresholds[i]) r.flags |= 1u << i;
        }
        float largest = -INFINITY;
        for (int i = 7; i < c.dimension; ++i) largest = fmaxf(largest,logits[i]/c.temperature);
        float denom = 0;
        for (int i = 7; i < c.dimension; ++i) { probs[i] = expf(logits[i]/c.temperature-largest); denom += probs[i]; }
        float second = 0;
        for (int i = 7; i < c.dimension; ++i) {
            probs[i] /= denom;
            if (probs[i] > r.confidence) { second = r.confidence; r.confidence = probs[i]; r.action_class = i-7; }
            else second = fmaxf(second,probs[i]);
        }
        r.margin = r.confidence-second;
        r.cursor_dx = logits[3]; r.cursor_dy = logits[4];
        r.urgency = logits[5]; r.uncertainty = logits[6];
        if (decisions) decisions[blockIdx.x] = r;
        if (heads) heads[blockIdx.x] = {r.action_class,r.action_class,r.confidence};
        if (diagnostics) for (int i = 0; i < c.dimension; ++i) {
            auto p = diagnostics+blockIdx.x*3*c.dimension;
            p[i] = logits[i]; p[c.dimension+i] = logits[i]/c.temperature; p[2*c.dimension+i] = probs[i];
        }
    }
}
}
DecisionProbeHead::DecisionProbeHead() = default;
DecisionProbeHead::~DecisionProbeHead() { cudaFree(weights_); cudaFree(bias_); }
host::Status DecisionProbeHead::initialize(const float* w, const float* b, DecisionProbeConfig c) {
    if (weights_ || !w || !b || c.dimension < 8 || c.dimension > 32 || c.max_m <= 0 ||
        !std::isfinite(c.temperature) || c.temperature <= 0 ||
        (c.semantics != abi::ScoreSemantics::PairwiseLogOdds && c.semantics != abi::ScoreSemantics::Regression))
        return {host::StatusCode::kInvalidArgument,"invalid decision configuration"};
    for (float t : c.thresholds) if (!std::isfinite(t) || t < 0 || t > 1)
        return {host::StatusCode::kInvalidArgument,"invalid decision threshold"};
    auto s = host::Status::cuda(cudaMalloc(&weights_,std::size_t(c.dimension)*4096*sizeof(float)),"probe weights");
    if (!s) return s;
    s = host::Status::cuda(cudaMalloc(&bias_,c.dimension*sizeof(float)),"probe bias"); if (!s) return s;
    s = host::Status::cuda(cudaMemcpy(weights_,w,std::size_t(c.dimension)*4096*sizeof(float),cudaMemcpyHostToDevice),"probe upload"); if (!s) return s;
    s = host::Status::cuda(cudaMemcpy(bias_,b,c.dimension*sizeof(float),cudaMemcpyHostToDevice),"probe bias upload");
    if (s) { config_ = c; ready_ = true; }
    return s;
}
abi::ReadoutDescriptor DecisionProbeHead::descriptor() const {
    abi::ReadoutDescriptor d{};
    d.weights = reinterpret_cast<abi::DeviceAddr>(weights_); d.bias = reinterpret_cast<abi::DeviceAddr>(bias_);
    d.output = reinterpret_cast<abi::DeviceAddr>(bound_);
    d.hidden_dim = 4096; d.output_dim = config_.dimension; d.row_stride = 4096;
    d.output_stride = sizeof(abi::DecisionResult); d.kind = kind(); d.semantics = config_.semantics;
    d.weight_dtype = abi::DType::FP32; d.output_dtype = abi::DType::FP32;
    return d;
}
host::Status DecisionProbeHead::launch(const __nv_bfloat16* x,int m,abi::DecisionResult* d,HeadResult* h,float* l,cudaStream_t s) {
    if (!ready_ || !x || m <= 0 || m > config_.max_m || (!d && !h && !l))
        return {host::StatusCode::kInvalidArgument,"invalid decision execution"};
    probe<<<m,1024,0,s>>>(x,weights_,bias_,config_,d,h,l);
    return host::Status::cuda(cudaGetLastError(),"decision probe");
}
host::Status DecisionProbeHead::execute_decision(const __nv_bfloat16* x,int m,abi::DecisionResult* d,float* l,cudaStream_t s) {
    if (!d) return {host::StatusCode::kInvalidArgument,"null decision output"};
    return launch(x,m,d,nullptr,l,s);
}
host::Status DecisionProbeHead::execute(const __nv_bfloat16* x,int m,const std::uint32_t* mask,HeadResult* h,float* l,cudaStream_t s) {
    if (mask) return {host::StatusCode::kInvalidArgument,"decision probes do not consume token legality masks"};
    return launch(x,m,bound_,h,l,s);
}
}
