#include "core/host/device_probe.hpp"
#include <cuda_runtime.h>
#include <sstream>
namespace tp::host {
Status probe_device(int ordinal, abi::DeviceSpec& out) {
    cudaDeviceProp prop{};
    auto status = Status::cuda(cudaGetDeviceProperties(&prop, ordinal), "cudaGetDeviceProperties");
    if (!status) return status;
    int previous = 0;
    status = Status::cuda(cudaGetDevice(&previous), "cudaGetDevice");
    if (!status) return status;
    status = Status::cuda(cudaSetDevice(ordinal), "cudaSetDevice");
    if (!status) return status;
    std::size_t free_bytes = 0, total_bytes = 0;
    status = Status::cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    int smem = 0, l2 = 0, sms = 0;
    if (status) status = Status::cuda(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, ordinal), "shared memory attribute");
    if (status) status = Status::cuda(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, ordinal), "L2 attribute");
    if (status) status = Status::cuda(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, ordinal), "SM count attribute");
    auto restore = Status::cuda(cudaSetDevice(previous), "restore CUDA device");
    if (!status) return status;
    if (!restore) return restore;
    abi::DeviceSpec spec{};
    spec.sm_arch = static_cast<std::uint32_t>(prop.major * 10 + prop.minor);
    spec.sm_count = static_cast<std::uint32_t>(sms);
    spec.vram_bytes = prop.totalGlobalMem;
    spec.usable_vram_bytes = free_bytes;
    spec.l2_bytes = static_cast<std::uint32_t>(l2);
    spec.max_smem_per_block = static_cast<std::uint32_t>(smem);
    spec.bf16_tc = spec.sm_arch >= 80;
    spec.fp8_tc = spec.sm_arch >= 89;
    spec.tma_support = spec.sm_arch >= 90;
    spec.fp4_tc = spec.sm_arch >= 100;
    // No M0 plugins are compiled or verified.
    spec.arch_plugin_mask = 0;
    out = spec;
    return {};
}
std::string format_device_spec(const abi::DeviceSpec& s) {
    std::ostringstream os;
    os << "sm_arch=" << s.sm_arch << " sm_count=" << s.sm_count
       << " vram_bytes=" << s.vram_bytes << " usable_vram_bytes=" << s.usable_vram_bytes
       << " l2_bytes=" << s.l2_bytes << " max_smem_per_block=" << s.max_smem_per_block
       << " bf16_tc=" << s.bf16_tc << " fp8_tc=" << s.fp8_tc << " fp4_tc=" << s.fp4_tc
       << " tma_support=" << s.tma_support << " arch_plugin_mask=" << s.arch_plugin_mask;
    return os.str();
}
}
