#include "engine/session/serve_ipc.hpp"
#include "engine/bootstrap/serve_assets.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <sys/wait.h>
#include <unistd.h>

namespace {
using tp::abi::TokenId;
using tp::engine::ipc::Json;
using tp::engine::ipc::JsonParser;
using tp::engine::ipc::quote;
using tp::engine::detail::check;
using tp::engine::detail::require;
constexpr TokenId image_pad=248056, action_start=248077, thought_start=248080, thought_end=248081;
constexpr unsigned image_rows=880;
constexpr unsigned tape_capacity=32768;

class Pipe {
public:
    int fd[2]{-1,-1};
    Pipe() { require(pipe(fd)==0,"pipe failed"); }
    ~Pipe() { for (int end:fd) if (end>=0) close(end); }
    Pipe(const Pipe&)=delete;
    Pipe& operator=(const Pipe&)=delete;
    FILE* open(unsigned index,const char* mode) {
        FILE* file=fdopen(fd[index],mode);
        if (file) fd[index]=-1;
        return file;
    }
};

class Server {
public:
    Server(const std::filesystem::path& engine,const std::filesystem::path& model,const std::filesystem::path& lexicon,
        const char* policy=nullptr) {
        Pipe input,output;
        const auto engine_path=engine.string(), model_path=model.string(), lexicon_path=lexicon.string();
        const auto tape=std::to_string(tape_capacity);
        pid_=fork();
        require(pid_>=0,"fork failed");
        if (pid_==0) {
            if (dup2(input.fd[0],STDIN_FILENO)<0 || dup2(output.fd[1],STDOUT_FILENO)<0) _exit(126);
            for (int fd:input.fd) close(fd);
            for (int fd:output.fd) close(fd);
            if ((policy?setenv("TP_FULL_HEAD_POLICY",policy,1):unsetenv("TP_FULL_HEAD_POLICY"))!=0) _exit(126);
            execl(engine_path.c_str(),engine_path.c_str(),"--mode","serve-ipc","--model",model_path.c_str(),
                "--lexicon",lexicon_path.c_str(),"--enable-thought","--tape-capacity",tape.c_str(),static_cast<char*>(nullptr));
            _exit(127);
        }
        input_=input.open(1,"w");
        output_=output.open(0,"r");
        if (!input_ || !output_) { cleanup(); throw std::runtime_error("fdopen failed"); }
    }
    ~Server() { cleanup(); }
    Server(const Server&)=delete;
    Server& operator=(const Server&)=delete;

    std::string read() const {
        std::string line;
        for (int c;(c=std::fgetc(output_))!=EOF;) {
            if (c=='\n') return line;
            line+=char(c);
        }
        throw std::runtime_error("server closed stdout before a complete JSON line: "+line);
    }
    std::string command(std::string_view json) const {
        require(std::fwrite(json.data(),1,json.size(),input_)==json.size() &&
            std::fputc('\n',input_)!=EOF && std::fflush(input_)==0,"server stdin write failed");
        return read();
    }
    void wait_for_exit() {
        int status{};
        pid_t result;
        do { result=waitpid(pid_,&status,0); } while (result<0 && errno==EINTR);
        require(result==pid_,"server waitpid failed");
        pid_=-1;
        require(WIFEXITED(status) && WEXITSTATUS(status)==0,"server failed to exit cleanly");
        require(std::fgetc(output_)==EOF,"stray stdout after quit");
    }
private:
    pid_t pid_=-1;
    FILE *input_=nullptr,*output_=nullptr;
    void cleanup() {
        if (input_) std::fclose(input_);
        if (output_) std::fclose(output_);
        if (pid_>0) {
            kill(pid_,SIGKILL);
            while (waitpid(pid_,nullptr,0)<0 && errno==EINTR) {}
        }
    }
};

Json expect_ready(const Server& server,const char* policy) {
    const auto line=server.read();
    std::cout<<policy<<" ready "<<line<<std::endl;
    const auto ready=JsonParser(line).parse();
    require(tp::engine::ipc::flag(ready,"ready",false),"invalid ready message");
    require(ready.at("tape_capacity").uint()==tape_capacity,"expected 32K tape");
    return ready;
}

class TempDirectory {
public:
    TempDirectory() {
        auto pattern=(std::filesystem::temp_directory_path()/"tp-m7-XXXXXX").string();
        require(mkdtemp(pattern.data())!=nullptr,"mkdtemp failed");
        path=pattern;
    }
    ~TempDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path,error);
    }
    std::filesystem::path path;
};

template<class T> void write_array(std::ostream& out,const std::vector<T>& values) {
    out<<'[';
    for (std::size_t i=0;i<values.size();++i) {
        if (i) out<<',';
        out<<values[i];
    }
    out<<']';
}

std::vector<std::size_t> image_begins(std::span<const TokenId> prompt) {
    std::vector<std::size_t> begins;
    for (std::size_t i=0;i<prompt.size();++i) {
        if (prompt[i]!=image_pad) continue;
        begins.push_back(i);
        i+=image_rows-1;
    }
    return begins;
}

std::string step_command(std::span<const TokenId> prompt,std::span<const std::filesystem::path> frames,
    bool stateless=false,bool thought=false,unsigned max_tokens=128) {
    const auto begins=image_begins(prompt);
    require(begins.size()==frames.size(),"test frame and image span count mismatch");
    std::ostringstream out;
    out<<R"({"cmd":"step")";
    if (stateless) out<<R"(,"mode":"stateless")";
    if (thought) out<<R"(,"allow_thought_escape":true)";
    if (max_tokens!=128) out<<",\"max_tokens\":"<<max_tokens;
    if (!begins.empty()) {
        out<<",\"frames\":[";
        for (std::size_t i=0;i<frames.size();++i) {
            if (i) out<<',';
            out<<quote(frames[i].string());
        }
        out<<"],\"image_pad_begins\":";
        write_array(out,begins);
    }
    out<<",\"prompt_tokens\":";
    write_array(out,std::vector<TokenId>(prompt.begin(),prompt.end()));
    out<<'}';
    return out.str();
}

std::string step_command(std::span<const TokenId> prompt,const std::filesystem::path& frame,
    bool stateless=false,bool thought=false,unsigned max_tokens=128) {
    return step_command(prompt,std::vector<std::filesystem::path>(image_begins(prompt).size(),frame),
        stateless,thought,max_tokens);
}

std::vector<TokenId> image_prompt(std::initializer_list<TokenId> prefix,std::initializer_list<TokenId> suffix) {
    std::vector<TokenId> prompt(prefix);
    prompt.insert(prompt.end(),image_rows,image_pad);
    prompt.insert(prompt.end(),suffix);
    return prompt;
}

double number(const Json& response,const char* key) {
    const auto& field=response.at(key);
    require(field.kind==Json::Number,"expected numeric IPC field");
    const auto value=std::stod(field.text);
    require(std::isfinite(value),"nonfinite IPC field");
    return value;
}

Json expect_step(const Server& server,const char* name,const std::string& request,std::size_t expected_prompt,std::uint64_t prior_tape) {
    const auto line=server.command(request);
    std::cout<<name<<' '<<line<<std::endl;
    const auto response=JsonParser(line).parse();
    require(response.at("ok").text=="true","step did not succeed");
    const auto prompt=response.at("prompt_tokens").uint();
    const auto completion=response.at("completion_tokens").uint();
    require(prompt==expected_prompt && completion>0 &&
        completion==response.at("token_ids").array.size(),"step token count mismatch");
    require(response.at("tape_pos").uint()==prior_tape+prompt+completion,"step tape position mismatch");
    for (auto key:{"capture_ms","vision_ms","prefill_ms","decode_ms","infer_ms","gpu_step_ms","total_step_ms"})
        require(number(response,key)>=0,"invalid step timing");
    require(response.at("sweeps").uint()>0,"missing weight sweeps");
    const auto proposals=response.at("burst_proposals").uint();
    require(response.at("burst_accepted_tokens").uint()<=completion &&
        response.at("burst_correction_overrides").uint()<=proposals,"invalid burst telemetry");
    (void)response.at("vision_cache_hits").uint();
    (void)response.at("vision_cache_misses").uint();
    require(number(response,"margin_action_minus_thought")==
        number(response,"action_start_logit")-number(response,"thought_start_logit"),"incorrect arbitration margin");
    return response;
}

void expect_cache(const Json& response,unsigned hits,unsigned misses) {
    require(response.at("vision_cache_hits").uint()==hits && response.at("vision_cache_misses").uint()==misses,
        "unexpected vision cache counts");
}

void expect_bit_exact(const Json& cached,const Json& cold) {
    const auto& cached_tokens=cached.at("token_ids").array;
    const auto& cold_tokens=cold.at("token_ids").array;
    require(cached_tokens.size()==cold_tokens.size(),"cached completion length changed");
    for (std::size_t i=0;i<cold_tokens.size();++i)
        require(cached_tokens[i].uint()==cold_tokens[i].uint(),"cached token changed");
    for (auto key:{"action_start_logit","thought_start_logit","margin_action_minus_thought"})
        require(std::bit_cast<std::uint64_t>(number(cached,key))==std::bit_cast<std::uint64_t>(number(cold,key)),
            "cached arbitration logit changed");
}

struct ThoughtToken {
    Json response;
    double milliseconds;
};

ThoughtToken time_thought_token(const Server& server,const char* policy,
    std::span<const TokenId> thought,const std::filesystem::path& frame) {
    // The one-token limit emits only the start marker. The two-token limit
    // adds exactly one full-head readout and one single-token trunk forward.
    const auto start=expect_step(server,policy,step_command(thought,frame,true,true,1),thought.size(),0);
    auto next=expect_step(server,policy,step_command(thought,frame,true,true,2),thought.size(),0);
    require(start.at("thought_escape").text=="true" && next.at("thought_escape").text=="true" &&
        start.at("completion_tokens").uint()==1 && next.at("completion_tokens").uint()==2 &&
        next.at("token_ids").array.front().uint()==thought_start,"expected one free-form thought token");
    const double ms=number(next,"decode_ms")-number(start,"decode_ms");
    return {std::move(next),ms};
}

void test_full_head(const std::filesystem::path& model,const tp::motor::MotorLexicon& lexicon) {
    using namespace tp;
    using motor::MotorLexicon;
    host::PinnedHostBuffer weights;
    engine::detail::load_pinned_head(model,weights);
    engine::detail::Buffer<__nv_bfloat16> hidden;
    engine::detail::Buffer<motor::HeadResult> result;
    engine::detail::Buffer<float> logits;
    hidden.allocate(MotorLexicon::hidden);
    result.allocate(1);
    logits.allocate(MotorLexicon::vocab);
    std::array<__nv_bfloat16,MotorLexicon::hidden> input;
    for (std::size_t i=0;i<input.size();++i)
        input[i]=__float2bfloat16(float(int((i*73)%257)-128)/128);
    hidden.upload(input.data(),input.size());
    host::CudaStream stream;
    host::CudaEvent begin,end;
    check(stream.create()); check(begin.create(cudaEventDefault)); check(end.create(cudaEventDefault));

    struct Readout {
        motor::HeadResult best{};
        std::vector<float> logits=std::vector<float>(MotorLexicon::vocab);
        float milliseconds{};
    };
    const bool audit=std::getenv("TP_REQUIRE_M1_AUDIT")!=nullptr;
    if (audit) engine::audit_positive_control();
    auto measure=[&](abi::ResidencyPolicy policy,const char* label) {
        motor::FullVocabularyReadout head;
        check(head.initialize(lexicon,static_cast<const __nv_bfloat16*>(weights.data()),policy,1,
            policy==abi::ResidencyPolicy::CompactOnly));
        auto run=[&] { check(head.execute(hidden.p,1,nullptr,result.p,logits.p,stream.get())); };
        run(); check(cudaStreamSynchronize(stream.get()));
        std::size_t before{},after{},total{};
        check(cudaMemGetInfo(&before,&total));
        if (audit) tp_m1_audit_begin();
        check(cudaEventRecord(begin.get(),stream.get()));
        constexpr int repeats=5;
        for (int i=0;i<repeats;++i) run();
        check(cudaEventRecord(end.get(),stream.get()));
        check(cudaEventSynchronize(end.get()));
        const auto calls=audit?tp_m1_audit_end():0;
        check(cudaMemGetInfo(&after,&total));
        Readout out;
        check(cudaEventElapsedTime(&out.milliseconds,begin.get(),end.get()));
        out.milliseconds/=repeats;
        check(cudaMemcpy(&out.best,result.p,sizeof(out.best),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(out.logits.data(),logits.p,logits.storage.size(),cudaMemcpyDeviceToHost));
        std::cout<<label<<" full readout "<<out.milliseconds<<" ms/token free before="<<before<<" free after="<<after;
        if (audit) std::cout<<" post-SEAL allocations="<<calls;
        std::cout<<std::endl;
        require(calls==0 && before==after,"full readout allocation or VRAM drift after warmup");
        return out;
    };
    const auto resident=measure(abi::ResidencyPolicy::FullLmHeadResident,"resident");
    const auto compact=measure(abi::ResidencyPolicy::CompactOnly,"compact");
    require(resident.best.token_id==compact.best.token_id && resident.best.best_compact_idx==compact.best.best_compact_idx &&
        std::abs(resident.best.best_logit-compact.best.best_logit)<1e-4f,"full head argmax changed with residency");
    float max_diff=0;
    for (std::size_t i=0;i<resident.logits.size();++i) {
        const float diff=std::abs(resident.logits[i]-compact.logits[i]);
        require(std::isfinite(diff),"nonfinite full readout logit");
        max_diff=std::max(max_diff,diff);
    }
    require(max_diff<1e-4f,"full head logits changed with residency");
    require(resident.milliseconds*4<compact.milliseconds,"resident full readout speedup was below 4x");
    std::cout<<"full readout argmax="<<resident.best.token_id<<" max absolute logit difference="<<max_diff<<std::endl;
}

void test_rolling_window(const Server& server,const std::filesystem::path& frame,
    const std::vector<TokenId>& prompt,const std::vector<TokenId>& extra,std::size_t insert_at) {
    TempDirectory temp;
    const auto desktop=tp::engine::read_binary<unsigned char>(frame);
    require(desktop.size()==1280*720*4,"invalid desktop fixture size");
    std::array<std::filesystem::path,6> history;
    history[0]=frame;
    for (std::size_t i=1;i<history.size();++i) {
        auto image=desktop;
        // A visible block near the bottom distinguishes the frame contents.
        for (std::size_t y=580;y<680;++y)
            for (std::size_t x=64*i;x<64*(i+1);++x)
                image[(y*1280+x)*4+2]^=0xff;
        history[i]=temp.path/("frame-"+std::to_string(i)+".bgrx");
        std::ofstream file(history[i],std::ios::binary);
        require(bool(file.write(reinterpret_cast<const char*>(image.data()),image.size())),"test frame write failed");
    }
    auto five_frames=prompt;
    for (unsigned i=1;i<5;++i)
        five_frames.insert(five_frames.begin()+insert_at,extra.begin(),extra.end());

    const auto inputs=std::span(history);
    require(server.command(R"({"cmd":"reset"})")==R"({"ok":true})","reset failed");
    const auto initial=expect_step(server,"stateless five frames initial",
        step_command(five_frames,inputs.first<5>(),true),five_frames.size(),0);
    expect_cache(initial,0,5);
    const auto request=step_command(five_frames,inputs.last<5>(),true);
    const auto cached=expect_step(server,"stateless five frames rolled",request,five_frames.size(),0);
    expect_cache(cached,4,1);
    const auto repeated=expect_step(server,"stateless five frames repeated",request,five_frames.size(),0);
    expect_cache(repeated,5,0);

    require(server.command(R"({"cmd":"reset"})")==R"({"ok":true})","reset failed");
    const auto cold=expect_step(server,"stateless five frames cold",request,five_frames.size(),0);
    expect_cache(cold,0,5);
    expect_bit_exact(cached,cold);
    expect_bit_exact(repeated,cold);
    const auto speedup=number(cold,"vision_ms")/number(cached,"vision_ms");
    require(speedup>=4.0,"four cache hits did not yield at least a 4x vision speedup");
    std::cout<<"rolling vision speedup="<<speedup<<" token and arbitration logit bit parity=1\n";
}

void expect_action(const Json& response,const tp::motor::MotorLexicon& lexicon) {
    const auto& raw=response.at("raw_text").string();
    const auto action=raw.find("<|action_start|>");
    require(action!=std::string::npos && raw.ends_with("<|action_end|>"),"missing complete motor packet");
    std::vector<TokenId> tokens;
    for (const auto& id:response.at("token_ids").array) {
        const auto token=tp::engine::ipc::u32(id);
        if (token==action_start || !tokens.empty()) tokens.push_back(token);
    }
    tp::motor::DecodedAction decoded;
    check(tp::motor::decode(tokens,lexicon,decoded));
    std::string wire;
    for (auto token:tokens) wire+=lexicon.text(token);
    require(raw.substr(action)==wire,"decoded text does not match motor packet");
}
}

int main(int argc,char** argv) {
    try {
        std::signal(SIGPIPE,SIG_IGN);
        const std::filesystem::path engine=argc>1?argv[1]:"build/native-perf/tp_engine";
        const std::filesystem::path model=argc>2?argv[2]:"/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4";
        const std::filesystem::path fixtures=argc>3?argv[3]:"engine/fixtures";
        const std::filesystem::path frame=argc>4?argv[4]:"tests/data/m3_desktop.bgrx";
        const auto prompt=tp::engine::read_binary<TokenId>(fixtures/"multimodal_prompt.u32");
        const auto begins=image_begins(prompt);
        require(begins.size()==1,"expected one image in the multimodal fixture");
        tp::motor::MotorLexicon lexicon;
        check(lexicon.load((fixtures/"motor.tplexicon").string()));
        check(lexicon.load_tokenizer((model/"tokenizer.json").string()));
        Server server(engine,model,fixtures/"motor.tplexicon");
        const auto ready=expect_ready(server,"auto");
        constexpr auto threshold=std::uint64_t{248320}*4096*2+576*1024*1024;
        const bool resident=ready.at("free_bytes_before_full_head").uint()>=threshold;
        require(ready.at("full_head_resident").text==(resident?"true":"false"),"auto ignored free VRAM threshold");
        require(server.command(R"({"cmd":"reset"})")==R"({"ok":true})","reset failed");
        std::cout<<"reset {\"ok\":true}"<<std::endl;

        const auto turn0=expect_step(server,"persistent turn 0",step_command(prompt,frame),prompt.size(),0);
        expect_cache(turn0,0,1);
        expect_action(turn0,lexicon);
        require(turn0.at("burst_proposals").uint()>0,"missing real suffix burst proposal");
        require(turn0.at("thought_escape").text=="false","unexpected thought escape");

        require(JsonParser(server.command("{")).parse().at("ok").text=="false","invalid JSON accepted");
        const auto missing_frame=frame.parent_path()/"missing-m7-frame.bgrx";
        require(JsonParser(server.command(step_command(prompt,missing_frame))).parse().at("ok").text=="false",
            "missing frame accepted");

        // <|im_end|>\n<|im_start|>user\n<|vision_start|> [image]
        // <|vision_end|>Next step.<|im_end|>\n<|im_start|>assistant\n
        const auto delta=image_prompt({248046,198,248045,846,198,248053},{248054,5666,2923,13,248046,198,248045,74455,198});
        const auto turn1=expect_step(server,"persistent turn 1",step_command(delta,frame),delta.size(),turn0.at("tape_pos").uint());
        expect_cache(turn1,1,0);
        expect_action(turn1,lexicon);
        require(turn1.at("thought_escape").text=="false","unexpected thought escape");

        auto two_frames=prompt;
        const auto extra=image_prompt({248053},{248054,198});
        two_frames.insert(two_frames.begin()+begins.front()-1,extra.begin(),extra.end());
        const auto spans=image_begins(two_frames);
        require(two_frames.size()>1800 && spans.size()==2 && spans[1]<1024 && spans[1]+image_rows>1024,
            "second visual span must cross the chunk boundary");
        const auto stateless=expect_step(server,"stateless two frames",step_command(two_frames,frame,true),two_frames.size(),0);
        expect_action(stateless,lexicon);
        expect_cache(stateless,2,0);
        require(stateless.at("thought_escape").text=="false","unexpected thought escape");

        test_rolling_window(server,frame,prompt,extra,begins.front()-1);

        // Tokenized with the checkpoint tokenizer. System asks for thought
        // markers before acting. User asks for a brief English description
        // of the attached screenshot, then to move the mouse to the right.
        const auto thought=image_prompt(
            {248045,8678,198,37405,4613,220,248080,321,220,248081,1518,4483,449,1852,13,248046,198,248045,846,198,248053},
            {248054,198,37405,25899,303,6163,883,1092,488,1436,11,1179,3166,279,8380,310,279,1245,13,248046,198,248045,74455,198});
        const auto escaped=expect_step(server,"thought escape",step_command(thought,frame,true,true),thought.size(),0);
        const auto& raw=escaped.at("raw_text").string();
        const std::string_view open="<|thought_start|>", close="<|thought_end|>";
        const auto end=raw.find(close);
        require(escaped.at("thought_escape").text=="true" && raw.starts_with(open) &&
            end!=std::string::npos && end>open.size(),"missing complete thought");
        require(number(escaped,"margin_action_minus_thought")<0,"thought escape disagrees with arbitration scores");
        const auto prose=raw.substr(open.size(),end-open.size());
        require(prose.find_first_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")!=std::string::npos &&
            prose.find(' ')!=std::string::npos && prose.find("\xef\xbf\xbd")==std::string::npos &&
            prose.find("Ġ")==std::string::npos,"thought did not decode to readable English");
        if (raw.find("<|action_start|>",end)!=std::string::npos) expect_action(escaped,lexicon);

        const auto thought_only=expect_step(server,"thought-only token limit",step_command(thought,frame,true,true,1),thought.size(),0);
        require(thought_only.at("thought_escape").text=="true" && thought_only.at("raw_text").text==open &&
            thought_only.at("token_ids").array.front().uint()==thought_start,"thought-only prefix did not commit");
        // Append a text-only persistent delta to the thought-only turn.
        const std::array<TokenId,6> text_delta{thought_end,248046,198,248045,74455,198};
        const auto text_only=expect_step(server,"text-only persistent delta",step_command(text_delta,frame,false,false,1),
            text_delta.size(),thought_only.at("tape_pos").uint());
        require(text_only.at("vision_ms").text=="0.000","text-only delta ran vision");
        expect_cache(text_only,0,0);

        const auto action_only=expect_step(server,"forced action on thought-winning prompt",
            step_command(thought,frame,true,false,1),thought.size(),0);
        require(action_only.at("thought_escape").text=="false" &&
            action_only.at("token_ids").array.front().uint()==action_start &&
            number(action_only,"margin_action_minus_thought")<0,"disabled thought escape changed arbitration scores or selection");
        for (auto key:{"action_start_logit","thought_start_logit"})
            require(action_only.at(key).text==thought_only.at(key).text,"thought gating changed arbitration logit");

        const auto auto_token=time_thought_token(server,"auto thought token",thought,frame);
        require(server.command(R"({"cmd":"quit"})")==R"({"ok":true})","quit failed");
        server.wait_for_exit();
        {
            Server compact(engine,model,fixtures/"motor.tplexicon","compact");
            require(expect_ready(compact,"compact").at("full_head_resident").text=="false","compact override ignored");
            const auto compact_token=time_thought_token(compact,"compact thought token",thought,frame);
            expect_bit_exact(auto_token.response,compact_token.response);
            require(compact.command(R"({"cmd":"quit"})")==R"({"ok":true})","compact quit failed");
            compact.wait_for_exit();
            std::cout<<"single-token thought decode "<<(resident?"resident":"auto compact")<<'='<<auto_token.milliseconds
                <<" ms/token forced compact="<<compact_token.milliseconds<<" ms/token"<<std::endl;
            if (resident) require(auto_token.milliseconds>0 && auto_token.milliseconds*4<compact_token.milliseconds,
                "resident thought decode speedup was below 4x");
        }
        if (resident) test_full_head(model,lexicon);
        require(std::stod(turn0.at("total_step_ms").text)<800 && std::stod(turn1.at("total_step_ms").text)<800,
            "persistent turn exceeded 800 ms");
        std::cout<<"PASS: persistent and stateless IPC, rolling vision parity, and arbitration telemetry\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"FAIL: "<<e.what()<<'\n';
        return 1;
    }
}
