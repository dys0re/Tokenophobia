# M1 Kernels & Layers — integrated verification

Verified 2026-12-24 on NVIDIA GeForce RTX 5060 Ti (runtime sm_120),
CUDA 13.3.73, GCC 15.3.1, Python 3.11.15, against
`/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4`.

## Integration and seams

- Merged Track A `ccee10f`, Track B `08e3461`, and Track C `711106b`
  onto `main` without conflicts. No push was performed.
- Root CMake gates all M1 libraries and tests with `TP_PHASE >= 1`.
  Both presets select phase 1; an explicit phase 0 override remains supported.
  Canonical runtime targets are `tp_ops`, `tp_attention`, `tp_gdn`, `tp_scan`,
  and `tp_compact_head`. Removed the parallel standalone target definitions;
  `tests/run_m1a.sh` now uses the root build and CTest fixture graph.
- `tp_ops` owns dispatch, generic backend, BF16 cuBLASLt, NVFP4, norm, and
  M-RoPE. Dependencies run `scan -> gdn -> ops`, `attention -> ops`, and
  `compact_head -> ops`. `ops` depends only on ABI/host/device and CUDA libraries.
  No arena allocation dependency, motor/cortex cycle, or runtime Oracle/Forge
  dependency was introduced. Optional plugins remain disabled by default.
- The generated CMake graph was checked for cycles (28 nodes). All 10 M1
  public headers compiled independently as C++20 under `-Wall -Wextra -Werror`.
  A combined-header executable linked all six runtime archives (including
  `tp_host`) with `--whole-archive`: zero symbol collisions or diagnostics.
  All 11 `core/abi` headers remain free of CUDA includes. `core/` is unchanged;
  hardware capabilities and memory sizes are probed, not fixed to the test GPU.
- M1 CTests reuse `oracle_goldens`; `tp_m1_prepare` depends on that fixture
  and generates `m1_goldens`: tokenizer-derived lexicon, bit-exact compact rows,
  streamed full head, four real NVFP4 projections, and source/hash manifest.
  No binary fixture is committed. Selecting an individual M1 test through
  CTest automatically includes its setup dependencies. GPU tests share a
  resource lock within a CTest invocation, including the benchmark.
- C++ uses `-Wall -Wextra -Wpedantic`; CUDA host compilation uses
  `-Xcompiler=-Wall,-Wextra`. CUDA runtime linkage is shared for the test-only
  allocation interposer. No warning suppression or unsupported compiler flag
  was added. Added an explicit `<cstddef>` include to the BF16 plan header.
- Numerical contracts remain explicit: Track A uses BF16 activations and FP32
  accumulation; attention uses BF16 intermediates and FP32 softmax; GDN/scan
  use FP32 recurrence and FP32 layer intermediates. The layer0 verification
  path retains its exact NVFP4-to-FP32 projection, rather than silently adding
  BF16 rounding. Anonymous/internal symbols remain scoped to their modules.

## Reproduction

```sh
cmake --preset native
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure
build/native/tp_bench_compact_head build/native/gate1

cmake --preset portable-multiarch -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4

cmake --preset native -B build/phase0 -DTP_PHASE=0
cmake --build build/phase0 -j 4
ctest --test-dir build/phase0 --output-on-failure

PYTHONDONTWRITEBYTECODE=1 /home/dry/.venvs/tokenophobia-vllm/bin/python -m unittest -v tests/test_forge_e2e.py
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/tmp/tokenophobia-pytest-deps /home/dry/.venvs/tokenophobia-vllm/bin/python -m pytest -v -p no:cacheprovider tests/test_oracle_e2e.py
```

The external pytest dependency directory was reused from M0 because the native
Python environment does not contain pytest. Native builds are Debug (no device
`-G`); portable builds are Release. Compiler selection for the portable build
is supplied on the command line, not made machine-specific in its preset.

## Build and test results

All successful verification commands above exited **0**. Native clean build:
**47/47 steps, zero warnings/errors**. Portable build: **31/31 steps, zero
warnings/errors**, compiling all M1 runtime libraries for
`80;89;90;100;120`. Phase 0 build: **22/22 steps, zero warnings/errors**;
**7/7 CTests passed in 61.35 seconds**, with no M1 targets instantiated.
Portable verification is a compilation check; only sm_120 was executed.

Native M0+M1 CTest: **12/12 passed, zero failed/skipped, 141.14 seconds**.

| Test | Result | Seconds |
|---|---|---:|
| `tp_abi_check` | PASS | 0.41 |
| `tp_device_probe_test` | PASS | 0.29 |
| `tp_arena_smoke` | PASS | 0.45 |
| `tp_forge_prepare` | PASS | 49.11 |
| `tp_oracle_prepare` | PASS | 2.22 |
| `tp_forge_arena_e2e` | PASS | 0.10 |
| `tp_m1_prepare` | PASS | 53.71 |
| `tp_m1_gemm_e2e` | PASS | 16.98 |
| `tp_m1_attn_e2e` | PASS | 0.98 |
| `tp_m1_gdn_e2e` | PASS | 9.28 |
| `tp_bench_compact_head` | PASS | 4.14 |
| `tp_fixture_e2e` | PASS | 3.44 |

Full Gate 0 Python regressions: Forge **8/8 passed in 98.311 seconds**;
Oracle **56/56 passed in 9.13 seconds**. No tests skipped. The initial Oracle
invocation found pytest missing; the successful run used the existing external
pytest dependency directory shown above. CPU fixture generation/build checks
ran concurrently, so test wall times are not performance measurements.

## O1 numerical verification

All 16 E2M1 values, 256 packed bytes, group-16 boundary, nonunit/shared scale_2,
checkpoint slice, and all 256 E4M3 codes passed. All weights in the four full
checkpoint projections decode bit-exactly against an independent host decoder.
BF16 decode agrees with round-to-nearest-even bit-exactly. GEMM reference uses
FP32 cuBLAS SGEMM in pedantic mode, without TF32.

Each real NVFP4 shape passes all 16 M values:
`1,2,3,4,5,6,7,8,63,64,65,255,256,257,880,1024` (**64/64**).
The table reports independent maxima across each group, not a fabricated single
case. Gate limits: NVFP4 `max_abs <= 0.02 R`, `rel_l2 <= 0.008`;
BF16 `max_abs <= 0.016 R`, `rel_l2 <= 0.006`, where `R=max(1,max_abs(ref))`.
All GEMM reference maxima exceed 1.

| Kind / K×N | Cases | Largest max_abs | Largest rel_l2 | Result |
|---|---:|---:|---:|---|
| BF16 64x129 | 1 | 6.24515051e-02 | 1.66968288e-03 | PASS |
| NVFP4 4096x12288 | 16 | 1.30920410e-02 | 2.50521992e-03 | PASS |
| NVFP4 12288x4096 | 16 | 9.47208405e-02 | 3.62074850e-03 | PASS |
| NVFP4 4096x8192 | 16 | 3.09724808e-02 | 2.02177721e-03 | PASS |
| NVFP4 4096x4096 | 16 | 9.95087624e-03 | 2.02341078e-03 | PASS |
| TAIL 32x259 | 4 | 2.24407196e-01 | 3.01319207e-03 | PASS |

The tail tests cover N=259 and M=1,8,9,63. Every NVFP4 GEMM case passes bit-exact
CUDA Graph replay and the test-only post-warmup allocation audit. Dispatch
binding, rejected rebinding/capabilities, and buffer-alignment drift checks pass.

Norm, M-RoPE, GQA, and FP32 GDN metrics below are copied from CTest output.
GDN rows report independent maxima across the indicated cases.

| O1 check | max_abs | max_abs/R | rel_l2 | Result |
|---|---:|---:|---:|---|
| norm.real_weight | 1.539158821106e-02 | 3.453745690642e-03 | 2.344056733247e-03 | PASS |
| mrope.bf16 | 1.017880439758e-02 | 2.916312029608e-03 | 1.788268435049e-03 | PASS |
| mrope.fp32 | 9.536743164062e-07 | 2.732356151695e-07 | 2.906870704077e-08 | PASS |
| marker.Wo_pre_gate | 1.421661376953e-01 | 8.714248502458e-04 | 5.029725218713e-04 | PASS |
| cache.prefill.cpu | 1.951754093170e-03 | 1.951754093170e-03 | 1.092380543444e-03 | PASS |
| GDN extreme gates / sequential / scan32 / scan64 | 3.814697265625e-06 | 1.788139343262e-07 | 3.841671465898e-07 | PASS |
| Conv1d short/full-width edges | 2.980232238770e-08 | 2.980232238770e-08 | 1.107367005859e-08 | PASS |
| Sequential vs WY, T=96/131, C=32/64 | 1.788139343262e-07 | 1.788139343262e-07 | 3.260525166014e-07 | PASS |

Norm `weight=0/1` and `1+w` versus `w`, per-head Q/Gate markers, pre-Wo output
gating, distinct t/h/w M-RoPE axes, bit-exact 192-channel passthrough and in-place
RoPE, causal prefill/decode equivalence, exact KV append, bounds rejection,
chronological Conv1d tails, 16→32 head broadcast, stable extreme gates,
empty sequences and in-place state tests all passed. GDN extreme-gate O1 limits
are `max_abs <= 5e-5 R`, `rel_l2 <= 2e-5`; multi-chunk sequential/WY relative
alignment limit is `1e-4`.

## O2 layer numerical verification

All O2 rows pass `max_abs <= 0.04 R`, `rel_l2 <= 0.015`, and
`cosine >= 0.9998`; no thresholds were relaxed.

| layers.3 stage | max_abs | max_abs/R | rel_l2 | Cosine |
|---|---:|---:|---:|---:|
| normalized | 8.065795898438e-02 | 3.097182675552e-03 | 2.319378604236e-03 | 9.999973122039e-01 |
| query_rope | 2.535152435303e-02 | 4.287201711849e-03 | 3.301447475340e-03 | 9.999945505479e-01 |
| key_rope | 3.190279006958e-02 | 5.589237920504e-03 | 3.280754326497e-03 | 9.999946183455e-01 |
| context | 2.546608448029e-02 | 5.110493840805e-03 | 3.739233021836e-03 | 9.999930133100e-01 |
| gated_context | 2.186012268066e-02 | 5.205432571288e-03 | 4.291214156142e-03 | 9.999908398486e-01 |
| output_projection | 1.521658897400e-02 | 6.012462036460e-03 | 4.680654906163e-03 | 9.999891316395e-01 |
| residual_output | 1.005268096924e-02 | 3.447063651808e-03 | 4.511503178235e-03 | 9.999898918231e-01 |

layers.0 passes all 12 stage comparisons in each mode: sequential, WY-32 and
WY-64 (**36/36**). Below are independent worst errors/minimum cosine across
the three modes for every stage.

| layers.0 stage | max_abs | max_abs/R | rel_l2 | Minimum cosine |
|---|---:|---:|---:|---:|
| normalized | 0.000000000000e+00 | 0.000000000000e+00 | 0.000000000000e+00 | 1.000000000000e+00 |
| qkv_projection | 9.536743164062e-07 | 1.454675052868e-07 | 1.017569430885e-07 | 1.000000000000e+00 |
| z_projection | 7.152557373047e-07 | 1.669643827126e-07 | 1.025717467878e-07 | 1.000000000000e+00 |
| a | 4.768371582031e-07 | 1.162671050712e-07 | 8.672540900300e-08 | 1.000000000000e+00 |
| b | 1.192092895508e-07 | 8.897527003550e-08 | 7.455959687606e-08 | 1.000000000000e+00 |
| conv_output | 7.152557373047e-07 | 2.738897854722e-07 | 1.469080603754e-07 | 1.000000000000e+00 |
| conv_tail | 9.536743164062e-07 | 1.454675052868e-07 | 1.017569430885e-07 | 1.000000000000e+00 |
| core_output | 5.587935447693e-09 | 5.587935447693e-09 | 4.301289288311e-07 | 9.999999999999e-01 |
| final_state | 2.086162567139e-07 | 2.086162567139e-07 | 2.511954649706e-07 | 9.999999999999e-01 |
| gated_output | 7.152557373047e-07 | 5.469958803917e-07 | 3.698269120136e-07 | 9.999999999999e-01 |
| output_projection | 2.458691596985e-07 | 2.458691596985e-07 | 1.312396746346e-06 | 9.999999999991e-01 |
| residual_output | 2.384185791016e-07 | 2.384185791016e-07 | 4.522212474751e-07 | 9.999999999999e-01 |

**Coverage boundary:** these are real-checkpoint attention-branch-plus-residual
fixtures, not complete dense Decoder blocks. Inputs have width 4096 with only
columns 0:64 nonzero; all attention/GDN heads are exercised; output projection
and residual compare rows 0:32. MLP is excluded. layers.0 uses two tokens and
layers.3 three tokens. FP8 Tape, Split-KV, full-width dense layer/MLP equivalence,
long-context inference, and full 32-layer inference are not established by
these supplied checks. These results certify the supplied test scope only;
they do not establish complete dense Decoder equivalence.

## Early Win #1 — exact CUDA Event table

Standalone run after the suites completed:
`build/native/tp_bench_compact_head build/native/gate1` (exit **0**).
Real checkpoint BF16 weights: compact **4,194,304 bytes (4 MiB)**,
full **2,034,237,440 bytes (1,940 MiB)**. The full baseline computes all 248,320
logits then selects over the same 512 legal IDs. Both return FP32 best logits.
Inputs are deterministic synthetic dense BF16 activations, **not recorded
model hidden states**; this is a head microbenchmark, not full-model latency.

CUDA Events measure mean device-stream elapsed time over **200 compact / 30 full
iterations**, with **10 warmups** each. Effective bandwidth counts weight bytes
once per call; warm compact weights can reside in the 32 MiB L2 cache, so this
is not a measurement of DRAM bandwidth or a GEMM roofline.

| M | Compact µs | Full µs | Speedup | Compact GB/s | Full GB/s | Legal Top-1 | Max logit delta | Result |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 5.112000 | 4791.665141 | 937.336667 | 820.481986 | 424.536644 | 1/1 | 2.38418579e-07 | PASS |
| 8 | 14.472480 | 4806.166585 | 332.090053 | 289.812392 | 423.255708 | 8/8 | 1.02519989e-05 | PASS |
| 16 | 49.915519 | 4832.927958 | 96.822152 | 84.028056 | 420.912014 | 16/16 | 1.02519989e-05 | PASS |

All legal compact indices and global token IDs match (25/25 benchmark rows).
Additional mask/empty-mask/tie, optional-logit, unrestricted-full-argmax and
CUDA Graph replay checks pass. Zero allocation/free calls were observed in the
audited post-warmup intervals, with a positive detection control and unchanged
free memory. Interposition covers the instrumented runtime/driver symbols;
it is not a complete trace of private driver function-pointer allocations.

## Cleanup

The three merged worktrees and branches, `build/`, generated Python caches,
and this integration's temporary artifacts were removed after recording results.
The superseded standalone Track A report was consolidated into this file.
Re-running the commands regenerates all checkpoint fixtures automatically.
The final integration commit is on `main`; nothing was pushed.
