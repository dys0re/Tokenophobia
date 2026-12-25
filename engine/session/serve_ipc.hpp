#pragma once
#include "engine/session/report.hpp"
#include "engine/session/utf8.hpp"
#include "cortex/trunk/json.hpp"
#include <charconv>
#include <cmath>
#include <limits>

namespace tp::engine::ipc {
using cortex::trunk::detail::Json;
using cortex::trunk::detail::JsonParser;
using detail::check;
using detail::require;

inline std::string quote(std::string_view bytes) {
    const auto value=detail::clean_utf8(bytes);
    constexpr char hex[]="0123456789abcdef";
    std::string result="\"";
    for (unsigned char c:value) {
        if (c=='"' || c=='\\') { result+='\\'; result+=char(c); }
        else if (c<32) {
            result+="\\u00"; result+=hex[c>>4]; result+=hex[c&15];
        } else result+=char(c);
    }
    result+='"';
    return result;
}

inline const Json& field(const Json& request,const char* key,const Json& fallback) {
    const auto it=request.object.find(key);
    return it==request.object.end()?fallback:it->second;
}

inline std::uint32_t u32(const Json& value) {
    const auto n=value.uint();
    require(n<=std::numeric_limits<std::uint32_t>::max(),"JSON integer exceeds uint32");
    return static_cast<std::uint32_t>(n);
}

inline bool flag(const Json& request,const char* key,bool fallback) {
    const auto it=request.object.find(key);
    if (it==request.object.end()) return fallback;
    const auto& value=it->second;
    require(value.kind==Json::Literal && (value.text=="true" || value.text=="false"),"JSON boolean required");
    return value.text=="true";
}

inline const auto& array(const Json& value) {
    require(value.kind==Json::Array,"JSON array required");
    return value.array;
}

inline void step(Session& session,const Json& request,bool shadow,bool& flushed) {
    require(!session.has_pending_shadow(),"shadow transaction is pending");
    const Json default_mode{Json::String,{},{},"persistent"};
    const Json default_max{Json::Number,{},{},"128"};
    const Json empty{Json::Array,{},{},{}};
    const auto& mode=field(request,"mode",default_mode).string();
    require(mode=="persistent" || mode=="stateless","unknown session mode");
    require(!shadow || mode=="persistent","step_shadow requires persistent mode");
    const auto thought=flag(request,"allow_thought_escape",false), burst=flag(request,"enable_burst",true);
    const auto max_tokens=u32(field(request,"max_tokens",default_max));
    const auto& paths=array(field(request,"frames",empty));
    require(paths.size()<=5,"at most five frames are supported");
    std::vector<abi::TokenId> prompt;
    std::vector<std::uint32_t> begins;
    for (const auto& token:array(request.at("prompt_tokens"))) prompt.push_back(u32(token));
    for (const auto& begin:array(field(request,"image_pad_begins",empty))) begins.push_back(u32(begin));
    require(begins.size()==paths.size(),"frame and image span count mismatch");
    std::vector<std::vector<unsigned char>> storage;
    std::vector<FrameBytes> frames;
    storage.reserve(paths.size()); frames.reserve(paths.size());
    for (const auto& path:paths) {
        std::ifstream file(path.string(),std::ios::binary);
        if (!file) throw std::runtime_error("cannot open frame "+path.string());
        auto& frame=storage.emplace_back(1280*720*4);
        require(bool(file.read(reinterpret_cast<char*>(frame.data()),frame.size())) &&
            file.peek()==std::char_traits<char>::eof() && !file.bad(),"expected 1280x720 BGRX frame");
        frames.emplace_back(frame);
    }
    StepTelemetry out;
    const auto session_mode=mode=="persistent"?SessionMode::PersistentTape:SessionMode::StatelessWindow;
    if (shadow) check(session.step_serve_shadow(session_mode,frames,prompt,begins,thought,burst,max_tokens,out));
    else check(session.step_serve(session_mode,frames,prompt,begins,thought,burst,max_tokens,out));
    const auto infer_ms=out.vision_ms+out.prefill_ms+out.decode_ms;
    for (const auto value:{out.gdn_state_l2,out.gdn_state_rms,out.gdn_delta_l2,out.gdn_rel_delta,
            out.gdn_cosine,out.gdn_max_abs,out.action_start_logit,out.thought_start_logit,
            out.margin_action_minus_thought,out.capture_preprocess_ms,out.vision_ms,out.prefill_ms,
            out.decode_ms,infer_ms,out.gpu_step_ms,out.total_step_ms})
        require(std::isfinite(value),"nonfinite step telemetry");
    std::cout<<"{\"ok\":true,\"raw_text\":"<<quote(out.raw_text)<<",\"token_ids\":[";
    for (std::size_t i=0;i<out.token_ids.size();++i) {
        if (i) std::cout<<',';
        std::cout<<out.token_ids[i];
    }
    std::cout<<std::fixed<<std::setprecision(3)
        <<"],\"capture_ms\":"<<out.capture_preprocess_ms<<",\"vision_ms\":"<<out.vision_ms
        <<",\"prefill_ms\":"<<out.prefill_ms<<",\"decode_ms\":"<<out.decode_ms
        <<",\"infer_ms\":"<<infer_ms
        <<",\"gpu_step_ms\":"<<out.gpu_step_ms<<",\"total_step_ms\":"<<out.total_step_ms
        <<",\"sweeps\":"<<out.decode_weight_sweeps<<",\"prompt_tokens\":"<<prompt.size()
        <<",\"completion_tokens\":"<<out.token_ids.size()<<",\"tape_pos\":"<<out.tape_pos
        <<",\"thought_escape\":"<<(out.thought_escape?"true":"false")
        <<",\"burst_proposals\":"<<out.burst_proposals<<",\"burst_accepted_tokens\":"<<out.burst_accepted_tokens
        <<",\"burst_correction_overrides\":"<<out.burst_correction_overrides
        <<",\"burst_prechecks\":"<<out.burst_prechecks
        <<",\"burst_precheck_rejects\":"<<out.burst_precheck_rejects
        <<",\"burst_cost_skips\":"<<out.burst_cost_skips
        <<",\"burst_previous_action_proposals\":"<<out.burst_previous_action_proposals
        <<",\"burst_full_accepts\":"<<out.burst_full_accepts
        <<",\"burst_partial_accepts\":"<<out.burst_partial_accepts
        <<",\"burst_j1_rejects\":"<<out.burst_j1_rejects
        <<",\"burst_replay_sweeps\":"<<out.burst_replay_sweeps
        <<",\"vision_cache_hits\":"<<out.vision_cache_hits<<",\"vision_cache_misses\":"<<out.vision_cache_misses
        <<std::defaultfloat<<std::setprecision(std::numeric_limits<double>::max_digits10)
        <<",\"action_start_logit\":"<<out.action_start_logit<<",\"thought_start_logit\":"<<out.thought_start_logit
        <<",\"margin_action_minus_thought\":"<<out.margin_action_minus_thought
        <<",\"gdn_state_l2\":"<<out.gdn_state_l2<<",\"gdn_state_rms\":"<<out.gdn_state_rms
        <<",\"gdn_delta_l2\":"<<out.gdn_delta_l2<<",\"gdn_rel_delta\":"<<out.gdn_rel_delta
        <<",\"gdn_cosine\":"<<out.gdn_cosine<<",\"gdn_max_abs\":"<<out.gdn_max_abs
        <<",\"pending_commit\":"<<(out.pending_commit?"true":"false")
        <<",\"async_tail\":"<<(out.async_tail?"true":"false")
        <<",\"transaction_id\":"<<out.transaction.transaction_id<<"}\n"<<std::flush;
    flushed=true;
    check(session.launch_async_tail());
}

inline void attenuate(Session& session,const Json& request) {
    const auto& value=request.at("rho");
    require(value.kind==Json::Number,"rho must be a JSON number");
    double rho{};
    const auto end=value.text.data()+value.text.size();
    const auto parsed=std::from_chars(value.text.data(),end,rho);
    require(parsed.ec==std::errc{} && parsed.ptr==end && std::isfinite(rho) && rho>=0.0 && rho<=1.0,
        "rho must be finite and in [0, 1]");
    double state_l2{};
    check(session.attenuate_gdn(static_cast<float>(rho),state_l2));
    require(std::isfinite(state_l2),"nonfinite GDN telemetry");
    std::cout<<std::defaultfloat<<std::setprecision(std::numeric_limits<double>::max_digits10)
        <<"{\"ok\":true,\"rho\":"<<rho<<",\"gdn_state_l2\":"<<state_l2<<"}\n"<<std::flush;
}

inline void serve(Session& session,const RuntimeTelemetry& telemetry) {
    // Use the same optional external allocation audit as the M4 test.
    const bool audited=std::getenv("TP_REQUIRE_M1_AUDIT")!=nullptr;
    std::size_t free_before{},total{};
    if (audited) {
        require(tp_m1_audit_begin && tp_m1_audit_end,"allocation interposer required for IPC audit");
        check(cudaMemGetInfo(&free_before,&total));
        tp_m1_audit_begin();
    }
    std::cout<<"{\"ready\":true,\"full_head_resident\":"<<(telemetry.full_head_resident?"true":"false")
        <<",\"tape_capacity\":"<<telemetry.profile.max_tape_len
        <<",\"free_bytes_before_full_head\":"<<telemetry.free_bytes_before_full_head
        <<",\"free_bytes_at_seal\":"<<telemetry.free_bytes_at_seal<<"}\n"<<std::flush;
    bool quit=false;
    for (std::string line;std::getline(std::cin,line);) {
        bool flushed=false;
        try {
            const auto request=JsonParser(line).parse();
            const auto& command=request.at("cmd").string();
            if (command=="quit") { quit=true; break; }
            if (command=="reset") {
                check(session.reset());
                std::cout<<"{\"ok\":true}\n"<<std::flush;
            } else if (command=="step" || command=="step_shadow") step(session,request,command=="step_shadow",flushed);
            else if (command=="commit" || command=="abort") {
                abi::Transaction tx{};
                abi::Epoch epoch{};
                std::uint32_t tape_pos{};
                check(command=="commit"?session.commit_shadow(tx,epoch,tape_pos):session.abort_shadow(tx,epoch,tape_pos));
                std::cout<<"{\"ok\":true,\"transaction_id\":"<<tx.transaction_id
                    <<",\"epoch\":"<<epoch<<",\"tape_pos\":"<<tape_pos<<"}\n"<<std::flush;
            } else if (command=="checkpoint_anchor" || command=="rollback_anchor") {
                abi::Epoch epoch{};
                std::uint32_t tape_pos{};
                check(command=="checkpoint_anchor"?session.checkpoint_anchor(epoch,tape_pos):session.rollback_anchor(epoch,tape_pos));
                std::cout<<"{\"ok\":true,\"epoch\":"<<epoch<<",\"tape_pos\":"<<tape_pos<<"}\n"<<std::flush;
            } else if (command=="attenuate_gdn") attenuate(session,request);
            else throw std::runtime_error("unknown IPC command");
        } catch (const std::exception& e) {
            if (flushed) throw;
            std::cerr<<"IPC command failed: "<<e.what()<<'\n';
            std::cout<<"{\"ok\":false,\"error\":"<<quote(e.what())<<"}\n"<<std::flush;
        }
    }
    check(session.drain_async_tail());
    if (audited) {
        const auto calls=tp_m1_audit_end();
        std::size_t free_after{};
        check(cudaMemGetInfo(&free_after,&total));
        std::cerr<<"IPC post-SEAL allocations="<<calls<<" VRAM delta bytes="
            <<std::int64_t(free_before)-std::int64_t(free_after)<<" free before="<<free_before
            <<" free after="<<free_after<<'\n';
        require(calls==0 && free_before==free_after,"IPC allocation or VRAM drift after SEAL");
    }
    if (quit) std::cout<<"{\"ok\":true}\n"<<std::flush;
}
}
