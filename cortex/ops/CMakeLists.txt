# Included by the integrator after tp_abi/tp_host/tp_device and CUDAToolkit.
add_library(tp_cortex_ops STATIC
  dispatch/dispatch.cpp backends/generic/generic_backend.cpp
  bf16/bf16_gemm.cu nvfp4/nvfp4_ops.cu)
target_link_libraries(tp_cortex_ops PUBLIC tp_abi tp_host tp_device
  CUDA::cudart CUDA::cublasLt CUDA::cublas)
get_filename_component(TP_M1_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
target_include_directories(tp_cortex_ops PUBLIC "${TP_M1_ROOT}")
add_library(tp_motor_readout STATIC "${TP_M1_ROOT}/motor/readout/compact_head.cu")
target_link_libraries(tp_motor_readout PUBLIC tp_cortex_ops)
foreach(target tp_cortex_ops tp_motor_readout)
  set_target_properties(${target} PROPERTIES CXX_STANDARD 20 CUDA_STANDARD 20
    CXX_STANDARD_REQUIRED ON CUDA_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
    CUDA_EXTENSIONS OFF CUDA_SEPARABLE_COMPILATION OFF CUDA_RUNTIME_LIBRARY Shared)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
endforeach()
if(TP_ENABLE_ARCH_PLUGINS)
  target_compile_definitions(tp_cortex_ops PUBLIC TP_ENABLE_ARCH_PLUGINS=1)
endif()
option(TP_BUILD_M1_TESTS "Build offline M1-A GPU tests (artifacts supplied at invocation)" OFF)
if(TP_BUILD_M1_TESTS)
  if(NOT TARGET tp_fixture)
    add_library(tp_fixture STATIC "${TP_M1_ROOT}/oracle/fixture/fixture_reader.cpp")
    target_include_directories(tp_fixture PUBLIC "${TP_M1_ROOT}")
    target_compile_features(tp_fixture PUBLIC cxx_std_20)
    target_compile_options(tp_fixture PRIVATE -Wall -Wextra -Wpedantic)
  endif()
  add_library(tp_m1_allocation_audit SHARED "${TP_M1_ROOT}/tests/m1_allocation_audit.cpp")
  target_link_libraries(tp_m1_allocation_audit PRIVATE CUDA::cudart ${CMAKE_DL_LIBS})
  target_compile_features(tp_m1_allocation_audit PRIVATE cxx_std_20)
  target_compile_options(tp_m1_allocation_audit PRIVATE -Wall -Wextra -Wpedantic)
  foreach(name m1_gemm_e2e bench_compact_head)
    add_executable(${name} "${TP_M1_ROOT}/tests/${name}.cu")
    target_link_libraries(${name} PRIVATE tp_motor_readout tp_fixture tp_m1_allocation_audit)
    set_target_properties(${name} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_SEPARABLE_COMPILATION OFF CUDA_RUNTIME_LIBRARY Shared)
    target_compile_options(${name} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)
  endforeach()
endif()
