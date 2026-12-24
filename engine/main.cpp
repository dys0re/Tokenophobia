#include "engine/session/serve_ipc.hpp"
#include <map>
int main(int argc,char** argv) {
    try {
        using namespace tp; using namespace engine; using detail::check; using detail::require;
        std::map<std::string,std::string> args;
        for (int i=1;i<argc;++i) {
            std::string key=argv[i]; if(key=="--visual-adaptive" || key=="--no-visual-adaptive")
                args["--visual-adaptive"]=key=="--visual-adaptive"?"true":"false";
            else if(key=="--info" || key=="--enable-thought") args[key]="";
            else { require(i+1<argc,"missing CLI value"); require(key=="--mode" || key=="--model" || key=="--lexicon" || key=="--tokenizer" || key=="--prompt" || key=="--frame" || key=="--visual-router" || key=="--visual-k" || key=="--tape-capacity","unknown CLI option"); args[key]=argv[++i]; }
        }
        if (args.contains("--info")) { print_runtime(EngineRuntime::inspect()); return 0; }
        EngineConfig config; config.model_dir=args["--model"]; config.lexicon_path=args["--lexicon"]; config.tokenizer_path=args["--tokenizer"];
        if (args.contains("--tape-capacity")) config.tape_capacity=ipc::u32(ipc::JsonParser(args["--tape-capacity"]).parse());
        config.visual_router_path=args["--visual-router"];
        if (args.contains("--visual-k")) config.visual_k=ipc::u32(ipc::JsonParser(args["--visual-k"]).parse());
        config.visual_adaptive=args["--visual-adaptive"]!="false";
        const auto mode=args["--mode"];
        require(mode=="smoke" || mode=="replay-10k" || mode=="serve-ipc","usage: tp_engine --info | --mode smoke --model DIR --lexicon FILE --prompt U32 --frame BGRX | --mode replay-10k --lexicon FILE --tokenizer JSON | --mode serve-ipc --model DIR --lexicon FILE [--tokenizer JSON] [--enable-thought] [--visual-router FILE] [--visual-k K] [--visual-adaptive|--no-visual-adaptive]");
        config.enable_thought_escape=args.contains("--enable-thought");
        config.recorded_replay_only=mode=="replay-10k"; config.enable_vision=!config.recorded_replay_only;
        std::vector<abi::TokenId> prompt;
        if (mode=="smoke") prompt=read_binary<abi::TokenId>(args["--prompt"]);
        if (tp_m1_audit_begin && tp_m1_audit_end) audit_positive_control();
        EngineRuntime runtime(config); Session session(runtime,mode=="smoke"?SessionMode::StatelessWindow:SessionMode::PersistentTape);
        if (mode=="serve-ipc") { ipc::serve(session,runtime.telemetry(),!config.visual_router_path.empty()); return 0; }
        clock::MockActuator actuator;
        if (mode=="smoke") {
            auto raw=read_binary<unsigned char>(args["--frame"]);
            auto first=std::find(prompt.begin(),prompt.end(),248056u); StepTelemetry out;
            check(session.step_multimodal(raw,prompt,unsigned(first-prompt.begin()),actuator,out)); print_step(out);
        } else {
            motor::MotorLexicon lex; check(lex.load(config.lexicon_path.string())); check(lex.load_tokenizer(config.tokenizer_path.string()));
            motor::DecodedAction action; action.packet.dx=10; std::vector<abi::TokenId> tokens; check(motor::encode(action,lex,tokens));
            replay_10k(session,tokens,actuator);
        }
        return 0;
    } catch (const std::exception& e) { std::cerr<<"FAIL: "<<e.what()<<'\n'; return 1; }
}
