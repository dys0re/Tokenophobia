#pragma once
#include "engine/session/report.hpp"
#include "engine/session/utf8.hpp"
#include "cortex/trunk/json.hpp"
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

inline void step(Session& session,const Json& request,bool router_enabled) {
    const Json default_mode{Json::String,{},{},"persistent"};
    const Json default_max{Json::Number,{},{},"128"};
    const Json empty{Json::Array,{},{},{}};
    const auto& mode=field(request,"mode",default_mode).string();
    require(mode=="persistent" || mode=="stateless","unknown session mode");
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
    CursorXY cursor;
    if (router_enabled && request.object.contains("cursor_xy")) {
        const auto& xy=array(request.at("cursor_xy"));
        require(xy.size()==2,"cursor_xy requires two coordinates");
        auto pixel=[](const Json& value,int maximum) {
            require(value.kind==Json::Number,"numeric cursor coordinate required");
            const double position=std::stod(value.text);
            return int(std::clamp(position,0.0,double(maximum)));
        };
        cursor={pixel(xy[0],1919),pixel(xy[1],1079)};
    }
    StepTelemetry out;
    check(session.step_serve(mode=="persistent"?SessionMode::PersistentTape:SessionMode::StatelessWindow,
        frames,prompt,begins,thought,burst,max_tokens,out,cursor));
    std::cout<<"{\"ok\":true,\"raw_text\":"<<quote(out.raw_text)<<",\"token_ids\":[";
    for (std::size_t i=0;i<out.token_ids.size();++i) {
        if (i) std::cout<<',';
        std::cout<<out.token_ids[i];
    }
    std::cout<<std::fixed<<std::setprecision(3)
        <<"],\"capture_ms\":"<<out.capture_preprocess_ms<<",\"vision_ms\":"<<out.vision_ms;
    if (router_enabled) std::cout
        <<",\"visual_tokens_used\":"<<out.visual_tokens_used
        <<",\"router_dense_fallback\":"<<(out.router_dense_fallback?"true":"false")
        <<",\"router_changed_patches\":"<<out.router_changed_patches
        <<",\"router_ms\":"<<out.router_ms;
    std::cout
        <<",\"prefill_ms\":"<<out.prefill_ms<<",\"decode_ms\":"<<out.decode_ms
        <<",\"infer_ms\":"<<out.vision_ms+out.router_ms+out.prefill_ms+out.decode_ms
        <<",\"gpu_step_ms\":"<<out.gpu_step_ms<<",\"total_step_ms\":"<<out.total_step_ms
        <<",\"sweeps\":"<<out.decode_weight_sweeps<<",\"prompt_tokens\":"<<prompt.size()-frames.size()*880+out.visual_tokens_used
        <<",\"completion_tokens\":"<<out.token_ids.size()<<",\"tape_pos\":"<<out.tape_pos
        <<",\"thought_escape\":"<<(out.thought_escape?"true":"false")
        <<",\"burst_proposals\":"<<out.burst_proposals<<",\"burst_accepted_tokens\":"<<out.burst_accepted_tokens
        <<",\"burst_correction_overrides\":"<<out.burst_correction_overrides
        <<",\"vision_cache_hits\":"<<out.vision_cache_hits<<",\"vision_cache_misses\":"<<out.vision_cache_misses
        <<std::defaultfloat<<std::setprecision(std::numeric_limits<double>::max_digits10)
        <<",\"action_start_logit\":"<<out.action_start_logit<<",\"thought_start_logit\":"<<out.thought_start_logit
        <<",\"margin_action_minus_thought\":"<<out.margin_action_minus_thought<<"}\n"<<std::flush;
}

inline void serve(Session& session,const RuntimeTelemetry& telemetry,bool router_enabled=false) {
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
        try {
            const auto request=JsonParser(line).parse();
            const auto& command=request.at("cmd").string();
            if (command=="quit") { quit=true; break; }
            if (command=="reset") {
                check(session.reset());
                std::cout<<"{\"ok\":true}\n"<<std::flush;
            } else if (command=="step") step(session,request,router_enabled);
            else throw std::runtime_error("unknown IPC command");
        } catch (const std::exception& e) {
            std::cerr<<"IPC command failed: "<<e.what()<<'\n';
            std::cout<<"{\"ok\":false,\"error\":"<<quote(e.what())<<"}\n"<<std::flush;
        }
    }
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
