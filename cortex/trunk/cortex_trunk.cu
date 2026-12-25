#include "cortex/trunk/cortex_trunk.hpp"
#include "cortex/trunk/embedding.hpp"
#include "core/host/device_probe.hpp"
#include "cortex/attention/full_attention.hpp"
#include "cortex/ops/norm/norm_ops.hpp"
#include "cortex/ops/rope/rope_ops.hpp"
#include "cortex/scan/gdn_scan.hpp"
#include <algorithm>
#include <stdexcept>

namespace tp::cortex::trunk {
namespace {
using B=__nv_bfloat16;
using host::Status;
constexpr std::size_t tile_bytes=(12288u*4096*2)+(8u<<20);
struct DecodeInput {
    std::uint32_t token;
    std::int32_t position;
};
struct Workspace {
    DecodeInput* decode;
    B *hidden, *next, *nx, *projection, *qkv, *z, *a, *b, *gate, *up;
    B *q, *k, *v, *context, *gated;
    float *fqkv, *conv, *fz, *fa, *fb, *core, *fgated, *tail, *gate_weights;
    void *scan, *blas, *tile;
    std::size_t scan_bytes{}, bytes{};
    Workspace(void* base,int t) {
        std::size_t offset=0;
        auto take=[&](std::size_t n) -> void* {
            offset=abi::align_up_u64(offset); auto old=offset; offset+=n;
            return base ? static_cast<char*>(base)+old : nullptr;
        };
        auto bf=[&](int width) { return static_cast<B*>(take(std::size_t(t)*width*2)); };
        auto fp=[&](int width) { return static_cast<float*>(take(std::size_t(t)*width*4)); };
        hidden=bf(4096); next=bf(4096); nx=bf(4096); projection=bf(4096);
        qkv=bf(8192); z=bf(4096); a=bf(32); b=bf(32); gate=bf(12288); up=bf(12288);
        q=bf(4096); k=bf(1024); v=bf(1024); context=bf(4096); gated=bf(4096);
        fqkv=fp(8192); conv=fp(8192); fz=fp(4096); fa=fp(32); fb=fp(32); core=fp(4096); fgated=fp(4096);
        tail=static_cast<float*>(take(3*8192*4)); gate_weights=static_cast<float*>(take(24*64*4));
        scan_bytes=scan::workspace_bytes({t,16,32,128,128,8192,8192,8192});
        scan=take(scan_bytes); blas=take(4<<20); tile=take(t>8 ? tile_bytes : 0);
        decode=static_cast<DecodeInput*>(take(sizeof(DecodeInput))); bytes=offset;
    }
};
template<class To,class From> __global__ void convert(const From* x,To* y,std::size_t n) {
    for (std::size_t i=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=std::size_t(gridDim.x)*blockDim.x)
        y[i]=To(float(x[i]));
}
constexpr unsigned convert_threads=256;
__host__ __device__ constexpr unsigned pair_blocks(unsigned elements) {
    return (elements+2*convert_threads-1)/(2*convert_threads);
}
struct GdnInput {
    const B* input;
    float* output;
    unsigned elements;
};
template<bool MayBeUnaligned=false>
__device__ bool convert_gdn_input(GdnInput buffer,unsigned& block) {
    const auto count=pair_blocks(buffer.elements);
    if (block>=count) {
        block-=count;
        return false;
    }
    const auto i=block*blockDim.x+threadIdx.x;
    if (i<buffer.elements/2) {
        float2 pair;
        if (MayBeUnaligned && reinterpret_cast<std::uintptr_t>(buffer.input)%alignof(__nv_bfloat162))
            pair=make_float2(__bfloat162float(buffer.input[2*i]),__bfloat162float(buffer.input[2*i+1]));
        else
            pair=__bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(buffer.input)[i]);
        reinterpret_cast<float2*>(buffer.output)[i]=pair;
    }
    return true;
}
__global__ void convert_gdn_inputs(GdnInput qkv,GdnInput z,GdnInput a,GdnInput b,GdnInput tail) {
    unsigned block=blockIdx.x;
    // A CTA stays within one aligned source and destination.
    if (convert_gdn_input(qkv,block) || convert_gdn_input(z,block) ||
        convert_gdn_input(a,block) || convert_gdn_input(b,block)) return;
    convert_gdn_input<true>(tail,block);
}
__global__ void convert_gdn_outputs(const float* history,B* tail,const float* activation,B* gated,
                                    unsigned elements) {
    constexpr unsigned history_elements=3*8192;
    const bool is_tail=blockIdx.x<pair_blocks(history_elements);
    const auto block=is_tail ? blockIdx.x : blockIdx.x-pair_blocks(history_elements);
    const auto i=block*blockDim.x+threadIdx.x;
    if (i<(is_tail ? history_elements : elements)/2) {
        const auto pair=reinterpret_cast<const float2*>(is_tail ? history : activation)[i];
        if (is_tail && reinterpret_cast<std::uintptr_t>(tail)%alignof(__nv_bfloat162)) {
            tail[2*i]=__float2bfloat16_rn(pair.x);
            tail[2*i+1]=__float2bfloat16_rn(pair.y);
        } else {
            reinterpret_cast<__nv_bfloat162*>(is_tail ? tail : gated)[i]=__float22bfloat162_rn(pair);
        }
    }
}
__global__ void prepare_decode(const abi::DeviceStepControlBlock* control,DecodeInput* input) {
    input->token=static_cast<std::uint32_t>(control->reserved[0]);
    const auto delta=static_cast<std::int32_t>(control->reserved[1]);
    input->position=static_cast<std::int32_t>(std::int64_t(control->tape_pos)+delta);
}
Status invalid(const char* s) { return {host::StatusCode::kInvalidArgument,s}; }
void check(cudaError_t e) { if (e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
Status dense(cublasHandle_t handle,const B* x,const B* w,B* y,int t,int in,int width) {
    // Configure stream/workspace once per forward. The shared attention helper
    // calls cublasSetStream per projection, which resets the user workspace.
    const float alpha=1, beta=0;
    auto e=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,width,t,in,&alpha,
        w,CUDA_R_16BF,in,x,CUDA_R_16BF,in,&beta,y,CUDA_R_16BF,width,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    return e==CUBLAS_STATUS_SUCCESS ? Status{} : Status{host::StatusCode::kCudaError,"trunk BF16 projection failed"};
}
}
Status contiguous_bf16_attention(const abi::TapeView& tape,unsigned layer,
    const B* q,const B* k,const B* v,B* out,int t,int past,const AttentionContext&,cudaStream_t stream) {
    if (tape.layout!=kContiguousBf16Tape || tape.layer_count!=8 || layer>=8 ||
        tape.kv_heads!=4 || tape.head_dim!=256 || tape.token_stride!=2048 ||
        std::uint64_t(tape.layer_stride)<std::uint64_t(tape.capacity)*2048 ||
        !tape.keys || !tape.values || tape.capacity>262144)
        return invalid("invalid contiguous BF16 TapeView");
    auto offset=std::uint64_t(layer)*tape.layer_stride;
    auto kp=reinterpret_cast<B*>(tape.keys+offset),vp=reinterpret_cast<B*>(tape.values+offset);
    return attention::causal_gqa_bf16(q,k,v,out,t,past,{kp,vp,int(tape.capacity)},stream);
}
Status fp8_tape_attention(const abi::TapeView& view,unsigned layer,
    const B* q,const B* k,const B* v,B* out,int t,int past,
    const AttentionContext& ctx,cudaStream_t stream) {
    if (t<=0 || past<0 || std::uint64_t(past)+unsigned(t)>view.capacity)
        return invalid("invalid FP8 attention range");
    auto st=tape::tape_append_kv_bf16(view,layer,unsigned(past),unsigned(t),k,v,stream);
    if (!st) return st;
    return tape::tape_gqa_attention_bf16(view,ctx.device,ctx.workspace,layer,q,out,
        unsigned(t),unsigned(past),unsigned(past)+unsigned(t),stream);
}
CortexTrunk::~CortexTrunk() { free(); }
void CortexTrunk::free() noexcept {
    buckets_.clear();
    if (blas_) cublasDestroy(blas_);
    if (workspace_) cudaFree(workspace_);
    attention_context_={};
    workspace_=nullptr; blas_=nullptr; workspace_bytes_=0; max_seq_len_=0; attention_=nullptr; weights_={};
}
void CortexTrunk::initialize(const TrunkWeights& w,int max_seq_len,KVAttention adapter) {
    if (workspace_ || max_seq_len<=0 || max_seq_len>262144 || !adapter || !w.embedding || !w.final_norm)
        throw std::runtime_error("invalid trunk initialization");
    try {
        weights_=w; max_seq_len_=max_seq_len; attention_=adapter;
        int ordinal=0; check(cudaGetDevice(&ordinal));
        auto probe=host::probe_device(ordinal,attention_context_.device);
        if (!probe) throw std::runtime_error(probe.message());
        const auto base_bytes=abi::align_up_u64(Workspace(nullptr,max_seq_len).bytes);
        const auto tape_bytes=adapter==fp8_tape_attention ?
            tape::tape_gqa_workspace_bytes(attention_context_.device,max_seq_len,262144) : 0;
        workspace_bytes_=base_bytes+tape_bytes;
        check(cudaMalloc(&workspace_,workspace_bytes_));
        attention_context_.workspace={static_cast<char*>(workspace_)+base_bytes,tape_bytes};
        if (cublasCreate(&blas_)!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
        // Reserve library workspace at startup; no changing shapes or handles in forward.
        Workspace ws(workspace_,max_seq_len);
        if (cublasSetWorkspace(blas_,ws.blas,4<<20)!=CUBLAS_STATUS_SUCCESS ||
            cublasSetPointerMode(blas_,CUBLAS_POINTER_MODE_HOST)!=CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cuBLAS workspace/pointer mode failed");
        // Trigger lazy library/module initialization outside the forward path.
        check(cudaMemset(ws.nx,0,std::size_t(max_seq_len)*4096*2));
        const auto& attn=w.layers[3];
        for (int t : {1,max_seq_len}) {
            const B* matrices[]={w.layers[0].a,attn.q_proj,attn.k_proj,attn.v_proj,attn.o_proj};
            const int widths[]={32,8192,1024,1024,4096};
            for (int i=0;i<5;++i) {
                auto status=dense(blas_,ws.nx,matrices[i],ws.qkv,t,4096,widths[i]);
                if (!status) throw std::runtime_error(status.message());
            }
        }
        for (int l=0;l<32;++l) if (l%4!=3) {
            auto gates=ws.gate_weights+(l-l/4)*64;
            convert<<<1,32>>>(w.layers[l].A_log,gates,std::size_t(32));
            convert<<<1,32>>>(w.layers[l].dt_bias,gates+32,std::size_t(32));
        }
        check(cudaGetLastError());
        if (max_seq_len>8) {
            if (adapter==fp8_tape_attention) {
                auto status=tape::tune_prefill(attention_context_.workspace,ws.tile,tile_bytes,
                                               ws.nx,ws.context,max_seq_len);
                if (!status) throw std::runtime_error(status.message());
            }
            abi::TargetProfile profile{};
            profile.workspace_bytes=tile_bytes;
            check(cudaMemset(ws.gate,0,std::size_t(max_seq_len)*12288*2));
            check(cudaMemset(ws.gated,0,std::size_t(max_seq_len)*4096*2));
            const auto& layer=w.layers[0];
            for (int rows=16;;rows=rows==512 ? 896 : rows==896 ? 1024 : rows*2) {
                auto& bucket=*buckets_.emplace_back(std::make_unique<PrefillBucket>());
                bucket.rows=std::min(rows,max_seq_len);
                auto prepare=[&](ops::Nvfp4PrefillPlan& plan,ops::Nvfp4Weight weight,B* x,B* y) {
                    auto st=plan.prepare(attention_context_.device,profile,weight,bucket.rows,x,y,ws.tile,tile_bytes);
                    if (!st) throw std::runtime_error(st.message());
                };
                prepare(bucket.qkv,layer.qkv,ws.nx,ws.qkv);
                prepare(bucket.square,layer.z,ws.nx,ws.z);
                prepare(bucket.down,layer.down,ws.gate,ws.projection);
                prepare(bucket.expand,layer.gate,ws.nx,ws.up);
                if (rows>=max_seq_len) break;
            }
        }
        check(cudaStreamSynchronize(nullptr));
    } catch (...) { free(); throw; }
}
#define TP_TRY(expr) do { auto tp_status=(expr); if (!tp_status) return tp_status; } while (false)
Status CortexTrunk::forward(const std::uint32_t* ids,const B* embedding,int t,
    const abi::PositionPlan& pos,const abi::TapeView& tape,abi::FrontierView& f,B* output,cudaStream_t s) {
    if (!workspace_ || t<=0 || t>max_seq_len_ || bool(ids)==bool(embedding) || !output ||
        !f.recurrent || !f.convolution || !f.last_hidden || pos.count<unsigned(t) ||
        !pos.positions_t || !pos.positions_h || !pos.positions_w || f.tape_pos>tape.capacity ||
        unsigned(t)>tape.capacity-f.tape_pos) return invalid("invalid trunk forward inputs/state");
    TP_TRY(prepare_forward_stream(s));
    TP_TRY(forward_impl(ids,embedding,t,pos,tape,f,output,nullptr,s));
    f.tape_pos+=unsigned(t);
    return {};
}
Status CortexTrunk::prepare_forward_stream(cudaStream_t s) {
    if (!workspace_) return invalid("trunk not initialized");
    Workspace ws(workspace_,max_seq_len_);
    // cublasSetStream resets its user workspace; install it after stream selection.
    if (cublasSetStream(blas_,s)!=CUBLAS_STATUS_SUCCESS ||
        cublasSetWorkspace(blas_,ws.blas,4<<20)!=CUBLAS_STATUS_SUCCESS) return invalid("cuBLAS stream/workspace");
    return {};
}
Status CortexTrunk::forward_decode1_indirect(const abi::DeviceStepControlBlock* control,
    const abi::TapeView& tape,const abi::FrontierView& f,B* output,cudaStream_t s) {
    if (!workspace_ || attention_!=fp8_tape_attention || !control || !output ||
        !f.recurrent || !f.convolution || !f.last_hidden)
        return invalid("invalid indirect trunk inputs/state");
    Workspace ws(workspace_,max_seq_len_);
    prepare_decode<<<1,1,0,s>>>(control,ws.decode);
    TP_TRY(Status::cuda(cudaGetLastError(),"prepare indirect decode"));
    const auto position=reinterpret_cast<abi::DeviceAddr>(&ws.decode->position);
    return forward_impl(&ws.decode->token,nullptr,1,{position,position,position,1,0},
                        tape,f,output,control,s);
}
Status CortexTrunk::forward_impl(const std::uint32_t* ids,const B* embedding,int t,
    const abi::PositionPlan& pos,const abi::TapeView& tape,const abi::FrontierView& f,
    B* output,const abi::DeviceStepControlBlock* control,cudaStream_t s) {
    Workspace ws(workspace_,max_seq_len_);
    auto hidden=ws.hidden,next=ws.next;
    if (ids) TP_TRY(embedding_lookup_bf16(weights_.embedding,ids,hidden,t,s));
    else TP_TRY(Status::cuda(cudaMemcpyAsync(hidden,embedding,std::size_t(t)*4096*2,cudaMemcpyDeviceToDevice,s),"input embeddings"));
    const auto n=std::size_t(t)*4096;
    auto norm=[&](const B* x,const B* weight,B* out,int rows,int dim) {
        return norm::rmsnorm_bf16(x,weight,out,rows,dim,norm::NormWeightMode::WeightOffsetPlusOne,s);
    };
    auto linear=[&](const B* x,const B* w,B* out,int in,int width) {
        return dense(blas_,x,w,out,t,in,width);
    };
    // All projection buffers have max_seq_len rows. Only independent GEMM
    // rows are padded. Convolution, scan, tape and Frontier see exactly t.
    const PrefillBucket* bucket=nullptr;
    if (t>8) {
        for (auto& b:buckets_) if (b->rows>=t) { bucket=b.get(); break; }
        if (!bucket) return invalid("missing trunk prefill bucket");
    }
    auto nv=[&](ops::Nvfp4Weight w,const B* x,B* y) {
        if (!bucket) return ops::nvfp4_gemv_decode(w,x,y,t,s);
        const auto& plan=w.k==12288 ? bucket->down : w.n==12288 ? bucket->expand :
                         w.n==8192 ? bucket->qkv : bucket->square;
        return plan.run(w,x,y,s);
    };
    TP_TRY(norm(hidden,weights_.layers[0].input_norm,ws.nx,t,4096));
    for (int l=0;l<32;++l) {
        const auto& w=weights_.layers[l];
        if (l%4==3) {
            TP_TRY(linear(ws.nx,w.q_proj,ws.qkv,4096,8192));
            TP_TRY(linear(ws.nx,w.k_proj,ws.k,4096,1024));
            TP_TRY(linear(ws.nx,w.v_proj,ws.v,4096,1024));
            TP_TRY(attention::split_q_gate_bf16(ws.qkv,ws.q,ws.z,t,16,256,s));
            TP_TRY(norm(ws.q,w.q_norm,ws.q,t*16,256)); TP_TRY(norm(ws.k,w.k_norm,ws.k,t*4,256));
            TP_TRY(rope::mrope_bf16(ws.q,ws.q,t,16,pos,s)); TP_TRY(rope::mrope_bf16(ws.k,ws.k,t,4,pos,s));
            if (control)
                TP_TRY(tape::tape_gqa_decode1_indirect_bf16(tape,attention_context_.device,
                    attention_context_.workspace,unsigned(l/4),ws.q,ws.k,ws.v,ws.context,control,s));
            else
                TP_TRY(attention_(tape,unsigned(l/4),ws.q,ws.k,ws.v,ws.context,t,int(f.tape_pos),attention_context_,s));
            TP_TRY(attention::apply_output_gate_bf16(ws.context,ws.z,ws.gated,n,s));
            TP_TRY(linear(ws.gated,w.o_proj,ws.projection,4096,4096));
        } else {
            const auto g=std::size_t(l-l/4);
            auto state=reinterpret_cast<float*>(f.recurrent)+g*32*128*128;
            auto tail=reinterpret_cast<B*>(f.convolution)+g*3*8192;
            TP_TRY(nv(w.qkv,ws.nx,ws.qkv)); TP_TRY(nv(w.z,ws.nx,ws.z));
            TP_TRY(linear(ws.nx,w.a,ws.a,4096,32)); TP_TRY(linear(ws.nx,w.b,ws.b,4096,32));
            constexpr unsigned history=3*8192;
            const unsigned qkv_elements=unsigned(t)*8192, z_elements=unsigned(t)*4096;
            const unsigned gate_elements=unsigned(t)*32;
            const unsigned input_blocks=pair_blocks(qkv_elements)+pair_blocks(z_elements)+
                                        2*pair_blocks(gate_elements)+pair_blocks(history);
            convert_gdn_inputs<<<input_blocks,convert_threads,0,s>>>(
                {ws.qkv,ws.fqkv,qkv_elements},{ws.z,ws.fz,z_elements},
                {ws.a,ws.fa,gate_elements},{ws.b,ws.fb,gate_elements},{tail,ws.tail,history});
            const auto gates=ws.gate_weights+g*64;
            TP_TRY(gdn::causal_conv1d_bf16_boundary(ws.fqkv,{w.conv,gdn::WeightType::BF16},ws.tail,ws.conv,ws.tail,t,8192,true,s));
            gdn::Sequence seq{{t,16,32,128,128,8192,8192,8192},ws.conv,ws.conv+2048,ws.conv+4096,
                              ws.fa,ws.fb,gates,gates+32,state};
            if (t<=8) TP_TRY(gdn::sequential(seq,ws.core,state,ws.scan,ws.scan_bytes,{},s));
            else TP_TRY(scan::chunkwise(seq,ws.core,state,ws.scan,ws.scan_bytes,32,{},s));
            TP_TRY(gdn::gated_rmsnorm(ws.core,ws.fz,{w.gated_norm,gdn::WeightType::BF16},ws.fgated,t*32,128,1e-6f,s));
            convert_gdn_outputs<<<pair_blocks(history)+pair_blocks(z_elements),convert_threads,0,s>>>(
                ws.tail,tail,ws.fgated,ws.gated,z_elements);
            TP_TRY(nv(w.out,ws.gated,ws.projection));
        }
        TP_TRY(norm::residual_add_rmsnorm_bf16(hidden,ws.projection,w.post_norm,next,ws.nx,t,s));
        TP_TRY(nv(w.gate,ws.nx,ws.gate)); TP_TRY(nv(w.up,ws.nx,ws.up));
        TP_TRY(norm::swiglu_bf16(ws.gate,ws.up,ws.gate,std::size_t(t)*12288,s));
        TP_TRY(nv(w.down,ws.gate,ws.projection));
        const bool last=l==31;
        const auto* weight=last ? weights_.final_norm : weights_.layers[l+1].input_norm;
        TP_TRY(norm::residual_add_rmsnorm_bf16(next,ws.projection,weight,hidden,last ? output : ws.nx,t,s));
    }
    TP_TRY(Status::cuda(cudaMemcpyAsync(reinterpret_cast<void*>(f.last_hidden),output+std::size_t(t-1)*4096,8192,cudaMemcpyDeviceToDevice,s),"last hidden"));
    return {};
}
#undef TP_TRY
}
