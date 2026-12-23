// Clean-room runtime composition: no oracle/framework headers or runtime calls.
#include "cortex/trunk/cortex_trunk.hpp"
#include "cortex/trunk/embedding.hpp"
#include "retina/merger/spatial_merger.hpp"
#include "retina/ring/frame_ring.hpp"
#include "retina/preprocess/frame_preprocess.hpp"
#include "clock/transaction/shadow_tx.hpp"
#include "clock/receipt/receipt_manager.hpp"
#include "motor/readout/readout_head.hpp"
#include "motor/codec/action_codec.hpp"
#include "tests/m1_test_utils.hpp"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <unistd.h>
namespace {
bool guarded=false;
std::uint64_t calls=0;
std::map<void*,std::size_t> live;
std::size_t bytes=0,peak=0;
using Time=std::chrono::steady_clock;
double elapsed(Time::time_point start) { return std::chrono::duration<double,std::milli>(Time::now()-start).count(); }
}
extern "C" cudaError_t __real_cudaMalloc(void**,std::size_t);
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaMalloc(void** p,std::size_t n) {
    if(guarded) ++calls;
    auto e=__real_cudaMalloc(p,n);
    if(e==cudaSuccess) { live[*p]=n; bytes+=n; peak=std::max(peak,bytes); }
    return e;
}
extern "C" cudaError_t __wrap_cudaFree(void* p) {
    if(guarded) ++calls;
    auto e=__real_cudaFree(p);
    if(e==cudaSuccess) { auto i=live.find(p); if(i!=live.end()) { bytes-=i->second; live.erase(i); } }
    return e;
}
int main(int argc,char** argv) {
  try {
    using namespace tp; using B=__nv_bfloat16; using m1::check; using m1::require;
    require(argc==4,"usage: tp_m3_closed_loop_e2e MODEL FIXTURES RAW_BGRX_1280x720");
    std::cout<<std::fixed<<std::setprecision(6);
    const std::filesystem::path model=argv[1],fixture=argv[2];
    auto raw=m1::read<unsigned char>(argv[3]); require(raw.size()==1280*720*4,"raw frame size");
    auto prompt=m1::read<std::uint32_t>(fixture/"multimodal_prompt.u32");
    require(prompt.size()>882 && prompt.size()<2048,"prompt size");
    constexpr std::uint32_t vision_start=248053,vision_end=248054,image_pad=248056;
    auto first=std::find(prompt.begin(),prompt.end(),image_pad);
    const auto begin=std::size_t(first-prompt.begin());
    require(begin>0 && begin+880<prompt.size(),"missing image span");
    require(prompt[begin-1]==vision_start && prompt[begin+880]==vision_end,"vision delimiters");
    require(std::count(prompt.begin(),prompt.end(),image_pad)==880 &&
      std::all_of(first,first+880,[](auto id){return id==image_pad;}),"880 exact image placeholders");
    for(auto id:prompt) require(id<248320,"prompt ID range");
    const auto reference_positions=m1::read<std::int32_t>(fixture/"multimodal_positions.i32");
    require(reference_positions.size()==3*prompt.size(),"independent position oracle size");
    void* probe{}; guarded=true; check(cudaMalloc(&probe,256)); check(cudaFree(probe)); guarded=false;
    require(calls==2 && bytes==0,"allocation audit inactive"); peak=0; m1::audit_self_test();
    retina::ShmTransport shm; retina::ShmConfig sc;
    sc.name="/tp_m3_loop_"+std::to_string(getpid()); check(shm.init(sc));
    retina::FrameRing ring; check(ring.init(shm));
    retina::VitGrid grid; check(retina::compute_vit_grid(1280,720,grid));
    require(grid.num_patches==3520 && grid.merged_tokens==880,"grid mismatch");
    retina::VitLoader visual_weights; visual_weights.load(model);
    require(visual_weights.weight_bytes()==912020960,"visual weight payload");
    retina::VitEncoder vit; retina::SpatialMerger merger;
    vit.initialize(visual_weights.weights()); merger.initialize(visual_weights.weights());
    cortex::trunk::CheckpointLoader checkpoint; checkpoint.load(model,abi::ResidencyPolicy::CompactOnly);
    for(const auto& [name,t]:checkpoint.tensors()) { (void)t; require(name.find("lm_head")==std::string::npos,"full head resident"); }
    motor::MotorLexicon lex; check(lex.load((fixture/"motor.tplexicon").string()));
    check(lex.load_tokenizer((model/"tokenizer.json").string()));
    motor::CompactLexiconReadout head; check(head.initialize(lex,1));
    constexpr unsigned cap=262144;
    m1::Buffer<unsigned char> keys(8ull*4*cap*256),values(keys.count),pixels(raw.size());
    m1::Buffer<__half> ks(8ull*4*cap),vs(ks.count);
    auto tape=cortex::tape::make_tape_view(keys.p,values.p,ks.p,vs.p,cap);
    m1::Buffer<float> rec0(24ull*32*128*128),rec1(rec0.count);
    m1::Buffer<B> conv0(24ull*3*8192),conv1(conv0.count),last0(4096),last1(4096);
    m1::Buffer<B> patches(grid.elements()),vh(3520ull*1152),ve(880ull*4096),embedding(prompt.size()*4096),out(prompt.size()*4096);
    m1::Buffer<std::uint32_t> ids(prompt.size()),mask(16);
    m1::Buffer<std::int32_t> pt(prompt.size()),ph(prompt.size()),pw(prompt.size());
    m1::Buffer<motor::HeadResult> result(1);
    cortex::trunk::CortexTrunk trunk; trunk.initialize(checkpoint.weights(),int(prompt.size()),cortex::trunk::fp8_tape_attention);
    clock::ShadowTransactionManager tx;
    auto addr=[](auto* p){return reinterpret_cast<std::uint64_t>(p);};
    auto reset=[&] {
      check(cudaMemset(rec0.p,0,rec0.count*4)); check(cudaMemset(conv0.p,0,conv0.count*2)); check(cudaMemset(last0.p,0,8192));
      check(tx.initialize({}, {addr(rec0.p),addr(conv0.p),addr(last0.p),0}, {addr(rec1.p),addr(conv1.p),addr(last1.p),0}, {}));
    };
    std::size_t observed_peak=0;
    auto memory=[&]{std::size_t free{},total{}; check(cudaMemGetInfo(&free,&total)); observed_peak=std::max(observed_peak,total-free);};
    double preprocess_ms=0,vision_ms=0,prefill_ms=0;
    std::uint64_t frame_id=0;
    auto prefill=[&] {
      auto start=Time::now(); retina::FrameLease lease;
      require(ring.begin_produce(lease),"no producer slot");
      std::memcpy(shm.slot_ptr(lease.slot_idx),raw.data(),raw.size());
      check(ring.publish(lease,1280,720,5120,abi::FrameFormat::BGRX8888,1));
      require(ring.acquire_latest(lease),"no ready frame"); frame_id=lease.frame.frame_id;
      check(cudaMemcpyAsync(pixels.p,shm.slot_ptr(lease.slot_idx),raw.size(),cudaMemcpyHostToDevice));
      check(retina::preprocess_bf16({pixels.p,1280,720,5120,abi::FrameFormat::BGRX8888,{}},grid,patches.p,patches.count,nullptr));
      check(ring.mark_gpu_in_flight(lease.slot_idx,nullptr)); m1::sync(); check(ring.poll_retirements());
      preprocess_ms=elapsed(start); start=Time::now();
      abi::VisualTokenPlan visual{}; abi::PositionPlan vp{};
      check(vit.forward(patches.p,vh.p)); check(merger.forward(vh.p,ve.p,visual,vp,frame_id,int(begin)));
      m1::sync(); vision_ms=elapsed(start); memory(); start=Time::now();
      require(visual.total_tokens==880 && vp.count==880,"visual plan shape");
      ids.upload(prompt); check(cortex::trunk::embedding_lookup_bf16(checkpoint.weights().embedding,ids.p,embedding.p,int(prompt.size())));
      check(cudaMemcpyAsync(embedding.p+begin*4096,ve.p,880ull*4096*2,cudaMemcpyDeviceToDevice));
      std::vector<std::int32_t> positions(prompt.size());
      for(std::size_t i=0;i<positions.size();++i) positions[i]=(i<begin ? int(i) : int(i)-840);
      pt.upload(positions); ph.upload(positions); pw.upload(positions);
      std::uint64_t src[]={vp.positions_t,vp.positions_h,vp.positions_w};
      std::int32_t* dst[]={pt.p,ph.p,pw.p};
      for(int axis=0;axis<3;++axis) {
        check(cudaMemcpyAsync(dst[axis]+begin,reinterpret_cast<void*>(src[axis]),880*4,cudaMemcpyDeviceToDevice));
        std::vector<std::int32_t> actual(880); check(cudaMemcpy(actual.data(),dst[axis]+begin,880*4,cudaMemcpyDeviceToHost));
        for(int i=0;i<880;++i) require(actual[i]==int(begin)+(axis==0?0:axis==1?i/40:i%40),"M-RoPE coordinates");
      }
      for(int axis=0;axis<3;++axis) {
        std::vector<std::int32_t> actual(prompt.size());
        check(cudaMemcpy(actual.data(),dst[axis],actual.size()*4,cudaMemcpyDeviceToHost));
        require(std::equal(actual.begin(),actual.end(),reference_positions.begin()+axis*prompt.size()),"full-prompt independent M-RoPE mismatch");
      }
      check(tx.begin_transaction(nullptr));
      check(trunk.forward(nullptr,embedding.p,int(prompt.size()),{addr(pt.p),addr(ph.p),addr(pw.p),unsigned(prompt.size()),0},tape,tx.shadow_frontier(),out.p));
      tx.shadow_frontier().rope.position_delta=-840;
      m1::sync(); prefill_ms=elapsed(start); memory();
    };
    auto forward_token=[&](std::uint32_t token) {
      ids.upload(&token,1); auto& f=tx.shadow_frontier();
      const std::int32_t position=int(f.tape_pos)+int(f.rope.position_delta); pt.upload(&position,1);
      check(trunk.forward(ids.p,nullptr,1,{addr(pt.p),addr(pt.p),addr(pt.p),1,0},tape,f,out.p));
    };
    reset(); prefill(); forward_token(248077);
    check(head.execute(reinterpret_cast<B*>(tx.shadow_frontier().last_hidden),1,nullptr,result.p,nullptr,nullptr));
    m1::sync(); check(tx.abort_transaction()); reset();
    calls=0; guarded=true; m1::tp_m1_audit_begin(); prefill();
    motor::MotorGrammar grammar(lex); std::vector<abi::TokenId> generated; std::string wire; double decode_ms=0;
    for(unsigned step=0;step<128 && !grammar.is_complete();++step) {
      auto start=Time::now(); std::vector<std::uint32_t> legal(16); grammar.legal_mask(legal.data());
      if(step==0) { int thought=lex.local_id(248080); require(thought>=0,"thought token"); legal[thought/32]&=~(1u<<(thought%32)); }
      mask.upload(legal); check(head.execute(reinterpret_cast<B*>(tx.shadow_frontier().last_hidden),1,mask.p,result.p,nullptr,nullptr));
      auto r=result.download()[0]; require(std::isfinite(r.best_logit) && grammar.is_legal(r.token_id),"invalid readout");
      check(grammar.advance(r.token_id)); generated.push_back(r.token_id); wire+=lex.text(r.token_id);
      forward_token(r.token_id); m1::sync(); decode_ms+=elapsed(start); memory();
    }
    require(grammar.is_complete(),"incomplete ActionPacket");
    const unsigned length=unsigned(prompt.size()+generated.size());
    require(tx.canonical_frontier().tape_pos==0 && tx.shadow_frontier().tape_pos==length,"shadow isolation");
    motor::DecodedAction action; check(motor::decode(generated,lex,action,tx.current_transaction().transaction_id,0,unsigned(prompt.size())));
    require(!action.is_thought_escape,"thought escape");
    abi::MotorState expected{};
    expected.last_event_seq=1; expected.cursor_x=action.packet.dx; expected.cursor_y=action.packet.dy;
    tx.shadow_frontier().predicted_motor=expected;
    tx.shadow_frontier().rope.temporal=tx.shadow_frontier().rope.height=tx.shadow_frontier().rope.width=int(length)-840;
    check(tx.propose(length)); check(tx.verify(length)); check(tx.commit_transaction(length,{},nullptr));
    guarded=false; const auto all_calls=m1::tp_m1_audit_end();
    require(calls==0 && all_calls==0,"forward runtime/driver CUDA allocations/frees");
    require(tx.canonical_frontier().tape_pos==length && tx.stats().fast_publishes==1,"commit publish");
    clock::ReceiptManager receipts; clock::MockActuator actuator;
    abi::ExecutionReceipt receipt{};
    check(receipts.propose_receipt(tx.current_transaction(),frame_id,0,1,expected,2,receipt));
    action.packet.receipt_id=receipt.receipt_id;
    check(receipts.dispatch_command(receipt.receipt_id,0,tx.current_transaction(),action.packet,actuator,3));
    // The mock does not change desktop pixels. Republish the captured frame to
    // obtain real ring provenance for simulated post-action observation evidence.
    retina::FrameLease observed_frame;
    require(ring.begin_produce(observed_frame),"no observation slot");
    std::memcpy(shm.slot_ptr(observed_frame.slot_idx),raw.data(),raw.size());
    check(ring.publish(observed_frame,1280,720,5120,abi::FrameFormat::BGRX8888,4));
    require(ring.acquire_latest(observed_frame),"no observation frame");
    require(observed_frame.frame.frame_id>frame_id,"observation frame provenance");
    clock::ReconcileResult reconciled;
    check(receipts.reconcile_receipt(receipt.receipt_id,actuator.query_observed_state(),observed_frame.frame.frame_id,4,reconciled));
    check(ring.retire_slot(observed_frame.slot_idx));
    require(reconciled.matched && reconciled.frame_evidence_fresh && reconciled.plan.empty(),"motor reconciliation");
    require(receipts.find(receipt.receipt_id)->phase==abi::ReceiptPhase::Reconciled && actuator.total_dispatch_calls()==1,"receipt state");
    require(peak<16ull*1024*1024*1024 && observed_peak<16ull*1024*1024*1024,"16 GiB budget");
    std::cout<<"visual_weight_bytes="<<visual_weights.weight_bytes()<<" language_allocation_bytes="<<checkpoint.allocation_bytes()<<" lexicon_weight_bytes="<<lex.weights.size()*2<<'\n'
      <<"SHM_Preprocess_ms="<<preprocess_ms<<" ViT_Merger_ms="<<vision_ms<<" Multimodal_Prefill_ms="<<prefill_ms
      <<" Eager_Decode_ms_per_tok="<<decode_ms/generated.size()<<" prompt_tokens="<<prompt.size()<<" action_tokens="<<generated.size()<<'\n'
      <<"wire="<<wire<<'\n'<<"ActionPacket dx="<<action.packet.dx<<" dy="<<action.packet.dy<<" wheel="<<action.packet.wheel
      <<" transaction_id="<<action.packet.transaction_id<<" receipt_id="<<action.packet.receipt_id<<'\n'
      <<"Receipt=Reconciled matched=1 fresh_mock_frame=1 dispatch_calls=1\n"
      <<"project_cudaMalloc_peak_bytes="<<peak<<" sampled_device_peak_bytes="<<observed_peak<<" forward_allocations="<<calls<<" runtime_driver_allocations="<<all_calls<<'\n'
      <<"PASS: real frame + 27L vision + 880 visual rows + 3D M-RoPE + 32L FP8 trunk + shadow commit + real greedy DFA packet + mock receipt/reconciliation\n";
    return 0;
  } catch(const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
