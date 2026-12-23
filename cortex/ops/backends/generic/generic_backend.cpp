#include "cortex/ops/backends/generic/generic_backend.hpp"
namespace tp::ops {
void bind_generic_backend(KernelDispatchTable& table) {
    table.bf16_gemm=&bf16_gemm;
    table.nvfp4_dequant=&nvfp4_dequant;
    table.nvfp4_gemv_decode=&nvfp4_gemv_decode;
    table.nvfp4_gemm_prefill=&nvfp4_gemm_prefill;
}
}
