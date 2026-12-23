#pragma once
#include "core/host/status.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace m1 {
inline void require(bool b,const char* what) { if (!b) throw std::runtime_error(what); }
inline void check(const tp::host::Status& s) { if (!s) throw std::runtime_error(s.message()); }
inline void check(cudaError_t s) { if (s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
inline void sync() { check(cudaDeviceSynchronize()); }
template<class T> class Buffer {
public:
    T* p{}; std::size_t count{};
    explicit Buffer(std::size_t n):count(n) { check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    ~Buffer() { if (p) cudaFree(p); }
    Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
    void upload(const T* src,std::size_t n) { require(n<=count,"upload bounds"); check(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
    void upload(const std::vector<T>& src) { upload(src.data(),src.size()); }
    std::vector<T> download() const { std::vector<T> v(count); check(cudaMemcpy(v.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost)); return v; }
};
template<class T> std::vector<T> read(const std::filesystem::path& path) {
    auto bytes=std::filesystem::file_size(path); require(bytes%sizeof(T)==0,"file element size");
    std::vector<T> v(bytes/sizeof(T)); std::ifstream f(path,std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(v.data()),bytes)),"file read"); return v;
}
// Guard hooks are defined in m1_allocation_audit.cpp. The shared interposer
// observes runtime AND driver allocations made by project/shared-library code.
extern "C" void tp_m1_audit_begin();
extern "C" std::uint64_t tp_m1_audit_end();
inline void audit_self_test() {
    void* p{};
    // Positive control: the test must detect a deliberate runtime allocation/free.
    tp_m1_audit_begin();
    auto a=cudaMalloc(&p,256); auto b=cudaFree(p);
    auto calls=tp_m1_audit_end(); check(a); check(b);
    require(calls>=2,"allocation audit interposition is inactive");
}
class AllocationGuard {
public:
    AllocationGuard() { sync(); check(cudaMemGetInfo(&free_,&total_)); tp_m1_audit_begin(); }
    void finish() {
        sync(); auto calls=tp_m1_audit_end(); std::size_t now{},total{};
        check(cudaMemGetInfo(&now,&total));
        require(calls==0,"post-warmup allocation/free observed");
        require(now==free_ && total==total_,"post-warmup free memory changed");
    }
private: std::size_t free_{},total_{};
};
// Capture and instantiate outside guarded execution, then replay only frozen plans.
template<class F> void graph_check(F run) {
    cudaStream_t stream{}; check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal)); run(stream);
    cudaGraph_t graph{}; check(cudaStreamEndCapture(stream,&graph));
    cudaGraphExec_t exec{}; check(cudaGraphInstantiate(&exec,graph,0));
    check(cudaGraphLaunch(exec,stream)); check(cudaStreamSynchronize(stream));
    { AllocationGuard guard; check(cudaGraphLaunch(exec,stream)); check(cudaStreamSynchronize(stream)); guard.finish(); }
    check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph)); check(cudaStreamDestroy(stream));
}
inline std::vector<__nv_bfloat16> activations(int m,int k) {
    std::vector<__nv_bfloat16> x(std::size_t(m)*k);
    std::uint32_t state=0x1267ab;
    for (auto& v:x) { state^=state<<13; state^=state>>17; state^=state<<5;
        v=__float2bfloat16_rn(float(int(state&65535)-32768)/32768.0f); }
    return x;
}
}
