#pragma once
#include "cortex/ops/nvfp4/nvfp4_ops.hpp"
namespace tp::ops {
struct KernelDispatchTable {
    host::Status (*bf16_gemm)(const Bf16GemmPlan&, const __nv_bfloat16*, const __nv_bfloat16*, void*, cudaStream_t){};
    host::Status (*nvfp4_dequant)(Nvfp4Weight, void*, abi::DType, cudaStream_t){};
    host::Status (*nvfp4_gemv_decode)(Nvfp4Weight, const __nv_bfloat16*, __nv_bfloat16*, int, cudaStream_t){};
    host::Status (*nvfp4_gemm_prefill)(const Nvfp4PrefillPlan&, Nvfp4Weight, const __nv_bfloat16*, __nv_bfloat16*, cudaStream_t){};
    abi::DeviceSpec device{};
    abi::BackendCaps caps{};
    bool bound{};
};
host::Status bind_dispatch_table(const abi::DeviceSpec&, const abi::BackendCaps&, KernelDispatchTable&);
host::Status bind_dispatch_table(const abi::DeviceSpec&, KernelDispatchTable&);
#ifdef TP_ENABLE_ARCH_PLUGINS
struct ArchPlugin {
    std::uint32_t mask;
    bool (*supports)(const abi::DeviceSpec&,const abi::BackendCaps&);
    host::Status (*bind)(const abi::DeviceSpec&,KernelDispatchTable&);
};
// Startup only. Single optional plugin; registration cannot replace an existing slot.
host::Status register_arch_plugin(ArchPlugin);
#endif
}
