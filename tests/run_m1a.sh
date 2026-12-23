#!/usr/bin/env bash
# Use the integrated build and CTest fixture graph (no separate target definitions).
set -euo pipefail
source_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$source_root"
cmake --preset native "${@}"
cmake --build --preset native -j 4
ctest --test-dir build/native --output-on-failure -R 'tp_(m1_gemm_e2e|bench_compact_head)$'
