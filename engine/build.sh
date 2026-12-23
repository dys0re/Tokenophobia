#!/usr/bin/env bash
# Standalone M4 build: root CMakeLists.txt intentionally remains unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
build_dir="${1:-engine/build}"
mkdir -p "$build_dir"
build_dir="$(realpath "$build_dir")"
flags=(-std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I. --cudart shared)
sources=(core/host/device_probe.cpp arena/residency/solver.cpp arena/layout/memory_plan.cpp
 cortex/ops/dispatch/dispatch.cpp cortex/ops/backends/generic/generic_backend.cpp
 cortex/ops/bf16/bf16_gemm.cu cortex/ops/nvfp4/nvfp4_ops.cu cortex/ops/norm/norm_ops.cu cortex/ops/rope/rope_ops.cu
 cortex/attention/full_attention.cu cortex/gdn/gdn_ops.cu cortex/scan/gdn_scan.cu cortex/tape/fp8_tape.cu
 cortex/trunk/embedding.cu cortex/trunk/checkpoint_loader.cpp cortex/trunk/cortex_trunk.cu
 motor/lexicon/lexicon.cpp motor/grammar/motor_grammar.cpp motor/codec/action_codec.cpp
 motor/readout/compact_head.cu motor/readout/readout_head.cu
 retina/transport/shm_transport.cpp retina/ring/frame_ring.cpp retina/preprocess/frame_preprocess.cu
 retina/vit/vit_loader.cpp retina/vit/vit_encoder.cu retina/merger/spatial_merger.cu
 clock/transaction/shadow_tx.cu clock/actuator/mock_actuator.cpp clock/reconcile/reconciler.cpp clock/receipt/receipt_manager.cpp
 engine/bootstrap/bootstrap.cpp engine/session/session.cpp)
objects=()
for src in "${sources[@]}"; do
 obj="$build_dir/${src//\//_}.o"
 if [[ ! -f "$obj" || "$src" -nt "$obj" || "$src" == engine/* ]]; then
   nvcc "${flags[@]}" -c "$src" -o "$obj"
 fi
 objects+=("$obj")
done
# Existing positive-control-tested runtime AND driver allocation interposer.
nvcc "${flags[@]}" -Xcompiler=-fPIC -shared tests/m1_allocation_audit.cpp -ldl -o "$build_dir/libtp_m4_audit.so"
for target in tp_engine m4_engine_e2e; do
 src=engine/main.cpp
 extra=()
 if [[ "$target" == m4_engine_e2e ]]; then
   src=tests/m4_engine_e2e.cu
   extra=(-Xlinker=--wrap=cudaMalloc,--wrap=cudaFree)
 fi
 nvcc "${flags[@]}" "${extra[@]}" "$src" "${objects[@]}" -lcublas -lcublasLt -lrt -lpthread -ldl \
   -L"$build_dir" -Xlinker=--no-as-needed -ltp_m4_audit -Xlinker=--as-needed \
   -Xlinker=-rpath -Xlinker='$ORIGIN' -o "$build_dir/$target"
done
