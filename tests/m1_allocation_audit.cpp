// Test-only dynamic interposition. Resolve symbols before entering a sealed
// interval; count both runtime and driver allocation/free/virtual-memory APIs.
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
namespace {
std::atomic<bool> sealed{false};
std::atomic<std::uint64_t> calls{0};
void note() { if (sealed.load(std::memory_order_relaxed)) calls.fetch_add(1,std::memory_order_relaxed); }
template<class F> F next(const char* name) {
    auto p=dlsym(RTLD_NEXT,name); if (!p) std::abort(); return reinterpret_cast<F>(p);
}
}
extern "C" void tp_m1_audit_begin() { calls.store(0); sealed.store(true); }
extern "C" std::uint64_t tp_m1_audit_end() { sealed.store(false); return calls.load(); }
#define TP_INTERPOSE(result,name,args,pass) \
extern "C" result name args { using Fn=result (*) args; static Fn fn=next<Fn>(#name); note(); return fn pass; }
TP_INTERPOSE(cudaError_t,cudaMalloc,(void** p,std::size_t n),(p,n))
TP_INTERPOSE(cudaError_t,cudaFree,(void* p),(p))
TP_INTERPOSE(cudaError_t,cudaMallocAsync,(void** p,std::size_t n,cudaStream_t s),(p,n,s))
TP_INTERPOSE(cudaError_t,cudaFreeAsync,(void* p,cudaStream_t s),(p,s))
TP_INTERPOSE(CUresult,cuMemAlloc_v2,(CUdeviceptr* p,std::size_t n),(p,n))
TP_INTERPOSE(CUresult,cuMemFree_v2,(CUdeviceptr p),(p))
TP_INTERPOSE(CUresult,cuMemAllocAsync,(CUdeviceptr* p,std::size_t n,CUstream s),(p,n,s))
TP_INTERPOSE(CUresult,cuMemFreeAsync,(CUdeviceptr p,CUstream s),(p,s))
TP_INTERPOSE(CUresult,cuMemCreate,(CUmemGenericAllocationHandle* h,std::size_t n,const CUmemAllocationProp* p,unsigned long long f),(h,n,p,f))
TP_INTERPOSE(CUresult,cuMemMap,(CUdeviceptr p,std::size_t n,std::size_t o,CUmemGenericAllocationHandle h,unsigned long long f),(p,n,o,h,f))
TP_INTERPOSE(CUresult,cuMemUnmap,(CUdeviceptr p,std::size_t n),(p,n))
TP_INTERPOSE(CUresult,cuMemRelease,(CUmemGenericAllocationHandle h),(h))
#undef TP_INTERPOSE
