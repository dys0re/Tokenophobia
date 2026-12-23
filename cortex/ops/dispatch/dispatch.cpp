#include "cortex/ops/backends/generic/generic_backend.hpp"
namespace tp::ops {
#ifdef TP_ENABLE_ARCH_PLUGINS
namespace { ArchPlugin plugin{}; bool binding_started=false; }
host::Status register_arch_plugin(ArchPlugin p) {
    if (binding_started || plugin.mask || !p.mask || !p.supports || !p.bind)
        return {host::StatusCode::kInvalidState,"plugin registration must precede binding"};
    plugin=p; return {};
}
#endif
host::Status bind_dispatch_table(const abi::DeviceSpec& spec,const abi::BackendCaps& caps,KernelDispatchTable& out) {
    if (out.bound || spec.sm_arch<80 || !spec.bf16_tc || !caps.bf16 || caps.abi_version!=1)
        return {host::StatusCode::kInvalidArgument,"dispatch requires unbound table, ABI 1 and BF16 sm_80+"};
    KernelDispatchTable table{}; table.device=spec; table.caps=caps;
    bind_generic_backend(table);
#ifdef TP_ENABLE_ARCH_PLUGINS
    binding_started=true;
    if (plugin.mask && (plugin.mask & spec.arch_plugin_mask & caps.arch_plugin_mask)==plugin.mask && plugin.supports(spec,caps)) {
        auto candidate=table;
        auto s=plugin.bind(spec,candidate);
        if (s && candidate.bf16_gemm && candidate.nvfp4_dequant && candidate.nvfp4_gemv_decode && candidate.nvfp4_gemm_prefill)
            table=candidate;
    }
#endif
    table.bound=true; out=table; return {};
}
host::Status bind_dispatch_table(const abi::DeviceSpec& spec,KernelDispatchTable& out) {
    abi::BackendCaps caps{1,spec.arch_plugin_mask,spec.bf16_tc,spec.fp8_tc,spec.fp4_tc,spec.tma_support,0,0};
    return bind_dispatch_table(spec,caps,out);
}
}
