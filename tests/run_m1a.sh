#!/usr/bin/env bash
# Standalone driver: deliberately does not edit or include the root CMakeLists.txt.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
artifacts="${1:-/tmp/tp_m1a_artifacts}"
model_dir="${TP_MODEL_DIR:-/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4}"
mkdir -p "$artifacts"
artifacts="$(cd -- "$artifacts" && pwd)"
case "$artifacts/" in "$source_root/"*) echo 'Artifacts must be outside the worktree' >&2; exit 2;; esac
cd "$source_root"
if [[ "${TP_M1_SKIP_PREPARE:-0}" != 1 ]]; then
  python oracle/export_goldens.py --model-dir "$model_dir" --out-dir "$artifacts" > "$artifacts/export.log" 2>&1
  python -m forge --model "$model_dir" pack-lexicon --output "$artifacts/compact.tplexicon" > "$artifacts/lexicon.log" 2>&1
  python tests/prepare_m1a.py --model "$model_dir" --output "$artifacts" > "$artifacts/prepare.log" 2>&1
fi
mkdir -p "$artifacts/driver"
cat > "$artifacts/driver/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.24)
project(TokenophobiaM1 LANGUAGES CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(CMAKE_CUDA_SEPARABLE_COMPILATION OFF)
find_package(CUDAToolkit REQUIRED)
add_library(tp_abi INTERFACE)
target_include_directories(tp_abi INTERFACE "${TP_SOURCE_ROOT}")
add_library(tp_host STATIC "${TP_SOURCE_ROOT}/core/host/device_probe.cpp")
target_compile_options(tp_host PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(tp_host PUBLIC tp_abi CUDA::cudart)
add_library(tp_device INTERFACE)
target_link_libraries(tp_device INTERFACE tp_abi)
set(TP_BUILD_M1_TESTS ON CACHE BOOL "")
add_subdirectory("${TP_SOURCE_ROOT}/cortex/ops" ops)
CMAKE
cmake -S "$artifacts/driver" -B "$artifacts/build" \
  -DTP_SOURCE_ROOT="$source_root" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15 \
  -DCMAKE_CUDA_COMPILER=nvcc -DCMAKE_CUDA_ARCHITECTURES=native \
  -DTP_ENABLE_ARCH_PLUGINS="${TP_ENABLE_ARCH_PLUGINS:-OFF}" > "$artifacts/configure.log" 2>&1
cmake --build "$artifacts/build" -j 4 > "$artifacts/build.log" 2>&1
if rg -n 'warning:|error:' "$artifacts/build.log"; then
  echo 'Build diagnostics must be resolved' >&2; exit 1
fi
"$artifacts/build/ops/m1_gemm_e2e" "$artifacts" | tee "$artifacts/m1_gemm_e2e.log"
"$artifacts/build/ops/bench_compact_head" "$artifacts" | tee "$artifacts/bench_compact_head.log"
