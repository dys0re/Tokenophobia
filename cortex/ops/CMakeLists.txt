# Always compile the portable generic backend; plugins are capability-gated.
add_library(tp_ops STATIC
  dispatch/dispatch.cpp backends/generic/generic_backend.cpp
  bf16/bf16_gemm.cu nvfp4/nvfp4_ops.cu norm/norm_ops.cu rope/rope_ops.cu)
target_link_libraries(tp_ops PUBLIC tp_abi tp_host tp_device CUDA::cudart CUDA::cublasLt)
target_compile_options(tp_ops PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
set_target_properties(tp_ops PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
if(TP_ENABLE_ARCH_PLUGINS)
  target_compile_definitions(tp_ops PUBLIC TP_ENABLE_ARCH_PLUGINS=1)
endif()
