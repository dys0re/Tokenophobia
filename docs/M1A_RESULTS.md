# M1-A verification — 2026-12-24

Implemented capability dispatch, BF16 cuBLASLt plans, W4A16 NVFP4 decode/prefill,
and CompactLexiconHead with tile-local FP32 logits/argmax and a full-head baseline.
Root CMakeLists.txt and the excluded operator directories were not changed.

## Build and reproduction

Worktree: `/home/dry/.codex-mcp/worktrees/tokenophobia-20261223202642-y2xd`
Branch: `codex/20261223202642-y2xd`
GPU: NVIDIA GeForce RTX 5060 Ti; runtime execution on sm_120.
Compiler: CUDA 13.3.73 (`nvcc`) and GCC 15 (`g++-15`), C++20/CUDA20,
`-arch=native`, Release `-O3`, RDC OFF, Fast Math OFF.
C++: `-Wall -Wextra -Wpedantic`; CUDA host: `-Xcompiler=-Wall,-Wextra`.
GCC 15 diagnoses nvcc-generated line markers under `-Wpedantic`, so that flag
is confined to ordinary C++ compilation. The final CMake build has **0 warnings
and 0 errors**. NVFP4 and compact-head CUDA translation units also compiled for
sm_80 without diagnostics; sm_80 execution was not available. Optional plugin
registration, unsupported capability fallback, rejected-plugin fallback, and
successful-plugin binding passed a separate host smoke test.

```bash
# Requires NumPy, torch, safetensors, and Hugging Face tokenizers (tested: 0.22.2).
# Creates all fixtures, weights, build files, binaries, and logs outside the repo.
tests/run_m1a.sh /tmp/tp_m1a_artifacts
# Reuse prepared artifacts:
TP_M1_SKIP_PREPARE=1 tests/run_m1a.sh /tmp/tp_m1a_artifacts
```

The script uses `oracle/export_goldens.py --model-dir MODEL --out-dir ARTIFACTS`
and `python -m forge --model MODEL pack-lexicon --output ARTIFACTS/compact.tplexicon`.
`tests/prepare_m1a.py` extracts canonical forge NVFP4 images, streams the real
full BF16 head, verifies every compact row against its source, and emits
`m1a_manifest.json` with source tensor names and SHA-256 digests.

## Integration and lifetime

After defining `tp_abi`, `tp_host`, `tp_device` and finding CUDAToolkit, the
integrator can use `add_subdirectory(cortex/ops)`. This defines `tp_cortex_ops`
and `tp_motor_readout`; `TP_BUILD_M1_TESTS=ON` adds the two GPU executables and a
test-only shared allocation auditor. The supplied standalone test driver creates
its own external CMake project rather than modifying the repository root.

Bind a dispatch table once before capture. Each Bf16GemmPlan is a frozen cache
entry keyed by the probed DeviceSpec/device ordinal, complete shape/strides,
row-major X @ W^T flags, output dtype, and buffer alignments. Prepare it on real
buffers with a caller-owned, 256-byte-aligned workspace within TargetProfile's
budget. Execution rejects device or alignment drift. Descriptor/handle creation,
heuristic selection, and warmup happen only during preparation. Separate plans
are required for different shapes. A plan/workspace is serialized on one stream;
concurrent streams need independent plans/workspaces.

Prefill uses 256-row BF16 weight tiles plus a cuBLASLt workspace suffix, all
inside the tested 32 MiB budget. Its tail plan preserves the full output row
stride. Decode uses no workspace, retains BF16 activations, and accumulates
FP32. Dequantization uses low-even/high-odd nibbles and the oracle's explicit
FP32 evaluation order `E2M1 * (E4M3 * scale_2)`. Packed checkpoint bytes and shared
scale_2 values are preserved. No FP4 activation quantization is performed.

Compact-head scratch is M × ceil(V/4) HeadResults; it never materializes logits
unless requested. Both compact and full-head comparisons use FP32 logits from
BF16 inputs and FP32 accumulation, avoiding BF16 rounding before argmax. Masks
are shared compact-vocabulary bitsets. Empty masks return invalid indices and
negative infinity; ties prefer the lowest compact index. Full-head argmax also
supports the unrestricted full vocabulary. The hot implementations contain no
cudaMalloc/cudaFree calls.

## Numerical verification

The NVFP4 reference uses an independent host E2M1/E4M3 decoder and FP32 SGEMM
with CUBLAS_PEDANTIC_MATH (no TF32). Activations are reproducible dense BF16
samples from the test's xorshift seed, not recorded model hidden states. Every
weight in all four real projections is compared bit-exactly against the host
decoder before GEMM. The CRC-validated oracle fixture additionally checks all
16 E2M1 values, all 256 packed bytes, k=15/16, non-unit scale_2, and a real slice;
FP32 decode is bit-exact and BF16 decode matches RN-even bit-exactly. All 256
E4M3 codes, including signed zero/subnormals and NaNs, are exercised.

NVFP4 limit is `0.02 * max(abs(reference))`, and rel_l2 must be <= 8e-3.
BF16 limit is `0.016 * max(abs(reference))`, and rel_l2 must be <= 6e-3.
All tested R values exceed 1, agreeing with the architecture's max(1,R) convention.
The TAIL rows exercise N=259, a partial tile and general prefill M=9.

Every case verifies bit-exact eager/graph output and zero observed post-warmup
allocation/free calls using runtime/driver symbol interposition, a positive
allocation-detection control, and unchanged cudaMemGetInfo. The auditor observes
interposed APIs; private driver function-pointer calls are not a complete
system-wide allocation trace. Graph construction/instantiation and all buffers
are outside the sealed intervals.

Real projection sources:

- `real_4096_12288.nvfp4`: `model.language_model.layers.0.mlp.gate_proj`
- `real_12288_4096.nvfp4`: `model.language_model.layers.0.mlp.down_proj`
- `real_4096_8192.nvfp4`: `model.language_model.layers.0.linear_attn.in_proj_qkv`
- `real_4096_4096.nvfp4`: `model.language_model.layers.0.linear_attn.in_proj_z`

Exact output from `m1_gemm_e2e`:

```text
sm_arch=120 sm_count=36 vram_bytes=16715481088 usable_vram_bytes=16557801472 l2_bytes=33554432 max_smem_per_block=101376 bf16_tc=1 fp8_tc=1 fp4_tc=1 tma_support=1 arch_plugin_mask=0
PASS: fixture bit-exact (16 E2M1, 256 packed bytes, group-16 boundary, scale_2=3, real slice); 256 E4M3 codes
kind KxN M max_abs limit rel_l2 result
BF16 64x129 17 6.24515051e-02 3.73600281e-01 1.66968288e-03 PASS
NVFP4 4096x12288 1 5.61261177e-03 4.64502478e-02 1.66321062e-03 PASS
NVFP4 4096x12288 2 5.61285019e-03 4.64502430e-02 1.66356738e-03 PASS
NVFP4 4096x12288 3 5.61285019e-03 5.03624296e-02 1.66617470e-03 PASS
NVFP4 4096x12288 4 5.61285019e-03 5.03624296e-02 1.66260207e-03 PASS
NVFP4 4096x12288 5 5.61285019e-03 5.03624296e-02 1.66359396e-03 PASS
NVFP4 4096x12288 6 5.61285019e-03 5.03624296e-02 1.66527197e-03 PASS
NVFP4 4096x12288 7 5.61285019e-03 6.22665787e-02 1.66222915e-03 PASS
NVFP4 4096x12288 8 5.61285019e-03 6.22665787e-02 1.66337687e-03 PASS
NVFP4 4096x12288 63 1.16696358e-02 6.22666073e-02 2.50521992e-03 PASS
NVFP4 4096x12288 64 1.16696358e-02 6.22666073e-02 2.50502154e-03 PASS
NVFP4 4096x12288 65 1.16696358e-02 6.22666073e-02 2.50424858e-03 PASS
NVFP4 4096x12288 255 1.16696358e-02 6.99888515e-02 2.50442779e-03 PASS
NVFP4 4096x12288 256 1.16696358e-02 6.99888515e-02 2.50436612e-03 PASS
NVFP4 4096x12288 257 1.16696358e-02 6.99887705e-02 2.50437584e-03 PASS
NVFP4 4096x12288 880 1.30920410e-02 9.12123680e-02 2.50120287e-03 PASS
NVFP4 4096x12288 1024 1.30920410e-02 9.12123680e-02 2.50147177e-03 PASS
NVFP4 12288x4096 1 7.35020638e-03 6.24423981e-02 1.64488795e-03 PASS
NVFP4 12288x4096 2 1.27935410e-02 2.42755871e-01 1.61411547e-03 PASS
NVFP4 12288x4096 3 1.27935410e-02 2.42755871e-01 1.63244013e-03 PASS
NVFP4 12288x4096 4 1.27935410e-02 2.42755871e-01 1.63973436e-03 PASS
NVFP4 12288x4096 5 1.27935410e-02 2.42755871e-01 1.64400528e-03 PASS
NVFP4 12288x4096 6 3.11756134e-02 2.42755890e-01 1.66166431e-03 PASS
NVFP4 12288x4096 7 3.11756134e-02 2.42755890e-01 1.66477249e-03 PASS
NVFP4 12288x4096 8 3.11756134e-02 2.42755890e-01 1.66443897e-03 PASS
NVFP4 12288x4096 63 3.11727524e-02 2.42755852e-01 2.16095703e-03 PASS
NVFP4 12288x4096 64 3.11727524e-02 2.42755852e-01 2.16114230e-03 PASS
NVFP4 12288x4096 65 3.11727524e-02 2.42755852e-01 2.16203001e-03 PASS
NVFP4 12288x4096 255 3.32784653e-02 2.75078163e-01 2.16263603e-03 PASS
NVFP4 12288x4096 256 3.32784653e-02 2.75078163e-01 2.16263868e-03 PASS
NVFP4 12288x4096 257 3.32746506e-02 2.75078049e-01 2.16265840e-03 PASS
NVFP4 12288x4096 880 9.47208405e-02 2.75078201e-01 3.62074850e-03 PASS
NVFP4 12288x4096 1024 9.47208405e-02 2.75078201e-01 3.62058986e-03 PASS
NVFP4 4096x8192 1 7.24482536e-03 5.92651796e-02 1.64749013e-03 PASS
NVFP4 4096x8192 2 1.12729073e-02 9.41495419e-02 1.67226993e-03 PASS
NVFP4 4096x8192 3 2.33812332e-02 1.93282375e-01 1.67279796e-03 PASS
NVFP4 4096x8192 4 2.33812332e-02 1.93282375e-01 1.66052282e-03 PASS
NVFP4 4096x8192 5 2.33812332e-02 1.93282375e-01 1.65557311e-03 PASS
NVFP4 4096x8192 6 2.33812332e-02 1.93282375e-01 1.65328286e-03 PASS
NVFP4 4096x8192 7 2.33812332e-02 1.93282375e-01 1.64674681e-03 PASS
NVFP4 4096x8192 8 2.33812332e-02 1.93282375e-01 1.64672044e-03 PASS
NVFP4 4096x8192 63 2.33812332e-02 1.93282375e-01 2.01556471e-03 PASS
NVFP4 4096x8192 64 2.33812332e-02 1.93282375e-01 2.01596662e-03 PASS
NVFP4 4096x8192 65 2.33793259e-02 1.93282413e-01 2.01624053e-03 PASS
NVFP4 4096x8192 255 2.74662971e-02 1.93282356e-01 2.02177721e-03 PASS
NVFP4 4096x8192 256 2.74662971e-02 1.93282356e-01 2.02166066e-03 PASS
NVFP4 4096x8192 257 2.74662971e-02 1.93282318e-01 2.02170371e-03 PASS
NVFP4 4096x8192 880 3.09686661e-02 2.24254417e-01 2.02058935e-03 PASS
NVFP4 4096x8192 1024 3.09724808e-02 2.24254456e-01 2.02059415e-03 PASS
NVFP4 4096x4096 1 7.63916969e-03 4.67564154e-02 1.71340309e-03 PASS
NVFP4 4096x4096 2 7.63940811e-03 4.67564106e-02 1.69560758e-03 PASS
NVFP4 4096x4096 3 7.66015053e-03 7.36862803e-02 1.67069448e-03 PASS
NVFP4 4096x4096 4 7.66015053e-03 7.36862803e-02 1.66218891e-03 PASS
NVFP4 4096x4096 5 7.66015053e-03 7.36862803e-02 1.66257711e-03 PASS
NVFP4 4096x4096 6 7.65967369e-03 7.36862850e-02 1.65979294e-03 PASS
NVFP4 4096x4096 7 7.66062737e-03 7.36862850e-02 1.66062795e-03 PASS
NVFP4 4096x4096 8 7.66062737e-03 7.36862850e-02 1.65710692e-03 PASS
NVFP4 4096x4096 63 9.54556465e-03 7.36862803e-02 2.02337324e-03 PASS
NVFP4 4096x4096 64 9.54556465e-03 7.36862803e-02 2.02341078e-03 PASS
NVFP4 4096x4096 65 9.54580307e-03 7.36862803e-02 2.02327358e-03 PASS
NVFP4 4096x4096 255 9.94992256e-03 7.36862803e-02 2.02138015e-03 PASS
NVFP4 4096x4096 256 9.94992256e-03 7.36862707e-02 2.02126388e-03 PASS
NVFP4 4096x4096 257 9.94992256e-03 7.36862707e-02 2.02127235e-03 PASS
NVFP4 4096x4096 880 9.94968414e-03 8.29973793e-02 2.02161253e-03 PASS
NVFP4 4096x4096 1024 9.95087624e-03 8.29973412e-02 2.02168381e-03 PASS
TAIL 32x259 1 6.12354279e-02 5.22303200e-01 1.72902656e-03 PASS
TAIL 32x259 8 1.16363525e-01 7.12672729e-01 1.97269111e-03 PASS
TAIL 32x259 9 1.34840012e-01 7.12672729e-01 3.01319207e-03 PASS
TAIL 32x259 63 2.24407196e-01 9.11998367e-01 2.79080052e-03 PASS
PASS: 64/64 real-shape NVFP4 O1 cases; BF16 O1; tail/general-M; dispatch; zero observed post-warmup allocations; bit-exact CUDA Graph replay
```

## Early Win #1

Real compact weights: 512 × 4096 BF16 = 4,194,304 bytes (4 MiB).
Real full weights: 248,320 × 4096 BF16 = 2,034,237,440 bytes (1,940 MiB).
Every selected row is checked byte-for-byte against the uploaded full head.
All rows match both compact index and original token ID, with FP32 logit agreement.
The tests also cover sparse DFA masks, empty masks, ties, optional full compact
logits, unrestricted full-vocabulary argmax, and graph replay.

CUDA Event timings are means over 200 compact or 30 full-head invocations after
10 warmups each. Each invocation includes logits and argmax. Bandwidth is the
effective weight bytes / elapsed time in decimal GB/s, not a hardware-counter
measurement of physical DRAM traffic. The warm 4 MiB compact head can hit L2;
the 1,940 MiB full head is much larger than L2. Timings include normal launch
submission effects and are device/run-specific. No clock locking was applied.

Exact output from `bench_compact_head`:

```text
sm_arch=120 sm_count=36 vram_bytes=16715481088 usable_vram_bytes=14517272576 l2_bytes=33554432 max_smem_per_block=101376 bf16_tc=1 fp8_tc=1 fp4_tc=1 tma_support=1 arch_plugin_mask=0
Real checkpoint weights: compact=4194304 bytes (4 MiB); full=2034237440 bytes (1940 MiB)
CUDA Event means: compact 200 iterations, full 30 iterations, 10 warmups each; effective weight bandwidth (warm compact may hit L2)
M compact_us full_us speedup compact_GB/s full_GB/s legal_top1 max_logit_delta result
1 5.135200 4792.524719 933.269337 816.775195 424.460500 1/1 2.38418579e-07 PASS
8 14.474241 4806.280518 332.057527 289.777138 423.245675 8/8 1.02519989e-05 PASS
16 49.912162 4832.901510 96.828134 84.033707 420.914317 16/16 1.02519989e-05 PASS
PASS: 100% legal-vocab compact index + token ID Top-1 and FP32 logit agreement; DFA masks, empty masks, ties, optional logits, unrestricted argmax, graph replay, zero observed post-warmup allocations
```

## Files created

- `cortex/ops/CMakeLists.txt`
- `cortex/ops/backends/generic/generic_backend.cpp`
- `cortex/ops/backends/generic/generic_backend.hpp`
- `cortex/ops/bf16/bf16_gemm.cu`
- `cortex/ops/bf16/bf16_gemm.hpp`
- `cortex/ops/dispatch/dispatch.cpp`
- `cortex/ops/dispatch/dispatch.hpp`
- `cortex/ops/nvfp4/nvfp4_ops.cu`
- `cortex/ops/nvfp4/nvfp4_ops.hpp`
- `docs/M1A_RESULTS.md`
- `motor/readout/compact_head.cu`
- `motor/readout/compact_head.hpp`
- `tests/bench_compact_head.cu`
- `tests/m1_allocation_audit.cpp`
- `tests/m1_gemm_e2e.cu`
- `tests/m1_test_utils.hpp`
- `tests/prepare_m1a.py`
- `tests/run_m1a.sh`
