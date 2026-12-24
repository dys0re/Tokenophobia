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
        const char* router) {
        Pipe input,output;
        const auto engine_path=engine.string(), model_path=model.string(), lexicon_path=lexicon.string();

        pid_=fork();
        require(pid_>=0,"fork failed");
        if (pid_==0) {
            if (dup2(input.fd[0],STDIN_FILENO)<0 || dup2(output.fd[1],STDOUT_FILENO)<0) _exit(126);
            for (int fd:input.fd) close(fd);
            for (int fd:output.fd) close(fd);

            execl(engine_path.c_str(),engine_path.c_str(),"--mode","serve-ipc","--model",model_path.c_str(),
                "--lexicon",lexicon_path.c_str(),"--visual-router",router,"--visual-k","200","--visual-adaptive",static_cast<char*>(nullptr));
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

class TempDirectory {
public:
    TempDirectory() {
        auto pattern=(std::filesystem::temp_directory_path()/"tp-m9-XXXXXX").string();
        require(mkdtemp(pattern.data())!=nullptr,"mkdtemp failed");
        path=pattern;
    }
    ~TempDirectory() {
        std::error_code error;
        std::filesystem::remove_all(path,error);
    }
    std::filesystem::path path;
};

double number(const Json& response,const char* key) {
    const auto& field=response.at(key);
    require(field.kind==Json::Number,"expected numeric IPC field");
    const auto value=std::stod(field.text);
    require(std::isfinite(value),"nonfinite IPC field");
    return value;
}


std::string request(const std::filesystem::path& frame,int turn,unsigned max_tokens=1) {
    std::ostringstream out;
    out<<R"({"cmd":"step","max_tokens":)"<<max_tokens<<R"(,"frames":[)"<<quote(frame.string())
       <<R"(],"image_pad_begins":[6],"prompt_tokens":[248046,198,248045,846,198,248053)";
    for(int i=0;i<880;++i) out<<",248056";
    out<<",248054,198,248046,198,248045,198]";
    if(turn==2) out<<R"(,"cursor_xy":[1200,360])";
    out<<'}';
    return out.str();
}
}

int main(int argc,char** argv) {
    try {
        require(argc==6,"expected engine, model, fixture directory, desktop and router weights");
        require(std::getenv("TP_REQUIRE_M1_AUDIT"),"M1 audit required");
        std::signal(SIGPIPE,SIG_IGN);
        TempDirectory temp;
        const auto checkerboard=temp.path/"checkerboard.bgrx";
        std::vector<unsigned char> pixels(1280*720*4);
        for(int y=0;y<720;++y)
            for(int x=0;x<1280;++x) {
                const unsigned char value=(x/16+y/16)%2?255:0;
                std::fill_n(pixels.data()+4*(y*1280+x),3,value);
            }
        std::ofstream file(checkerboard,std::ios::binary);
        file.write(reinterpret_cast<const char*>(pixels.data()),pixels.size());
        file.close();
        require(bool(file),"checkerboard frame write failed");

        Server server(argv[1],argv[2],std::filesystem::path(argv[3])/"motor.tplexicon",argv[5]);
        const auto ready=JsonParser(server.read()).parse();
        require(tp::engine::ipc::flag(ready,"ready",false),"server not ready");
        std::uint64_t tape=0;
        std::array<double,3> prefill{};
        for(int turn=1;turn<=3;++turn) {
            const auto line=server.command(request(turn==3?checkerboard:std::filesystem::path(argv[4]),turn));
            std::cout<<"Turn "<<turn<<" "<<line<<std::endl;
            const auto result=JsonParser(line).parse();
            require(result.at("ok").text=="true","step failed");
            const auto used=result.at("visual_tokens_used").uint();
            const auto changed=result.at("router_changed_patches").uint();
            require(used==(turn==2?200:880),"unexpected visual token count");
            require(tp::engine::ipc::flag(result,"router_dense_fallback",false)==(turn!=2),"unexpected fallback");
            require(turn==1?changed==880:turn==2?changed==0:changed>220,"unexpected changed patches");
            require(number(result,"router_ms")>0,"missing router timing");
            prefill[turn-1]=number(result,"prefill_ms");
            const auto completion=result.at("completion_tokens").uint();
            require(completion>0 && completion==result.at("token_ids").array.size(),"unexpected completion");
            require(result.at("prompt_tokens").uint()==used+12,"prompt length mismatch");
            tape+=used+12+completion;
            require(result.at("tape_pos").uint()==tape,"tape advance mismatch");
        }
        const auto aborted=JsonParser(server.command(request(argv[4],4,ready.at("tape_capacity").uint()))).parse();
        require(aborted.at("ok").text=="false" && aborted.at("error").string()=="tape capacity exhausted",
            "expected an aborted transaction after routing");
        const auto retry=JsonParser(server.command(request(checkerboard,5))).parse();
        require(retry.at("ok").text=="true" && retry.at("router_changed_patches").uint()==0 &&
            retry.at("tape_pos").uint()==tape+213,"aborted step changed committed history");
        require(server.command(R"({"cmd":"reset"})")==R"({"ok":true})","reset failed");
        const auto reset=JsonParser(server.command(request(checkerboard,6))).parse();
        require(reset.at("ok").text=="true" && reset.at("visual_tokens_used").uint()==880 &&
            reset.at("router_changed_patches").uint()==880 && reset.at("tape_pos").uint()==893,
            "reset did not invalidate history");
        // The server acknowledges quit only after both post-SEAL audit checks pass.
        require(server.command(R"({"cmd":"quit"})")==R"({"ok":true})","IPC audit failed");
        server.wait_for_exit();
        require(prefill[0]>2.5*prefill[1],"prefill speedup below 2.5x");
        return 0;
    } catch(const std::exception& error) {
        std::cerr<<error.what()<<std::endl;
        return 1;
    }
}
