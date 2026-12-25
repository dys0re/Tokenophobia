# M4 P0 release integration — 2026-12-24

Integrated tracks A `9ef0a2d`, B `551ef8d`, C `324cf76` on `main`.
Hardware: NVIDIA GeForce RTX 5060 Ti, 16,311 MiB, driver 615.78.08;
CUDA 13.3.73, GCC 15.3.1. Native Debug; portable Release.

## Integration

- Root CMake includes burst, graph/scheduler, engine library and executable under
  `TP_PHASE >= 3`. Exact required project edges and source ownership are checked;
  engine is the sole runtime composition root. Burst cannot acquire trunk/tape/GDN;
  graph/clock cannot acquire motor/retina/cortex or implement model kernels.
- An isolated baseline configuration passed; forbidden burst→trunk, graph→motor,
  burst-header→trunk, a second composition library, and engine implementation in
  another executable each failed configuration with the intended diagnostic.
- Session uses `IProposalSource`/`SuffixProposalSource`, `BurstVerifier`, and
  preallocated speculative frontier scratch. Rejection replays accepted tokens
  before correction. Ingress copies/preprocesses frames, compute runs inference
  and transactions, and egress completion gates host actuator dispatch.
- Five M4 CTests have `RESOURCE_LOCK tp_gpu`; model tests automatically require
  the existing M2 fixture setup. Redundant Track C build/fixture/report files were
  removed. Runtime targets do not link offline fixture or allocation-audit libraries.
- The first full run exposed unavailable weak audit symbols (26/27 passed).
  Hooks now use explicit `dlsym`; required audit presence and allocation canaries
  prevent missing instrumentation from being reported as zero.

## Commands and final results

```sh
cmake --preset native
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure
cmake --preset portable-multiarch -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4
```

Native clean build: **0 warnings, 0 errors**. Portable `80;89;90;100;120`
build: **0 warnings, 0 errors**. Also enabled `TP_BUILD_OFFLINE=ON` with the
native Python interpreter and compiled all offline/E2E executables for all five
architectures. Final full suite: **27/27 PASS, 0 failed, 392.46 seconds**.

| M4 CTest | Result | Seconds |
|---|---|---:|
| tp_engine_info | PASS | 0.36 |
| tp_m4_graph_e2e | PASS | 0.51 |
| tp_m4_burst_e2e | PASS | 21.70 |
| tp_m4_engine_e2e | PASS | 86.75 |
| tp_engine_replay_10k | PASS | 15.91 |

### O5 suffix burst

Verifier coverage: 44 unique `(L, accepted)` pairs, 63 bucket cases and
252 host/device clean/poison checks; Trap#9, per-position masks and ties pass.

Real 32-layer text decode: 14 identical tokens/ActionPacket. Sequential:
14 sweeps, 2.644289800 s; burst: 7 sweeps, 1.322029194 s.
`CommittedTokensPerWeightSweep`: **1 → 2**; wall speedup **2.000175043×**.
Forced rejection and partial-accept controls took 8 and 9 sweeps respectively;
all four modes reported zero allocation calls with the dynamic audit active.
Burst frontier max_abs differences: recurrent 0.01822913438, convolution
0.265625, last_hidden 0.0625; frontier bit equality is explicitly **false**.

### Multimodal Session

One 1280×720 BGRX desktop fixture, 880 visual tokens, 923 prompt tokens,
14 action tokens, final tape_pos 937. Output: dx=10, dy=-1, wheel=0.
Tokens and ActionPacket payload are byte-identical between modes.

| Metric (ms) | Sequential | Suffix burst |
|---|---:|---:|
| Capture/preprocess | 0.892 | 0.851 |
| Vision | 480.547 | 480.159 |
| Prefill | 20910.970 | 20877.914 |
| Decode | 2753.054 | 1370.764 |
| Total step | 24146.593 | 22730.830 |

Decode speedup **2.008×**, 14→7 sweeps, committed tokens/sweep **1→2**;
one proposal accepted all eight candidates. Total step speedup is only about
**1.062×**, because prefill dominates. Both modes pass zero GPU allocation/free
and zero VRAM-drift checks. Failure after frame-ready/open transaction aborts
without epoch publication; subsequent same-Session replay succeeds with zero
allocation calls. Owned GPU peak: 12,891,234,016 bytes; teardown live bytes: 0.

### O6 graph and pipeline

50 eager/replay comparisons across six buckets: **memcmp=0**, all tested output
and control bytes. 20/20 pipeline frames bit-exact, four slots, one measured
adjacent-frame ingress/compute overlap. Six captures remained unchanged over
70 launches; post-SEAL capture rejected before callback invocation. Both direct
and dynamic allocation audits reported **0** calls. Poisoned host output fields
do not overwrite prior device accepted/status/error/reserved outputs.

### O7 recorded replay

Both model-produced-action E2E replay and standalone CLI replay completed
**10,000 steps** each with **0-byte VRAM drift**, **0 audited post-SEAL GPU
allocation/free calls**, **0 duplicate dispatches**, and **0 aborted effects**.
Each: 6,667 dispatches, 3,333 aborts, 3,334 full accepts, 3,333 partial accepts,
70 committed timeout cases, 69 partial-ACK cases, monotonic epoch, maximum/final
receipt retention 32. E2E replay 7,909.279 ms (final epoch 6,671); standalone
7,840.350 ms (epoch 6,667).

## Coverage boundaries

- Exact burst output means tested token sequences and ActionPacket payloads;
  Session comparisons exclude intentionally unique transaction/receipt IDs.
  M=1 versus M>1 GDN/GEMM arithmetic is not recurrent-state bit-exact. Standalone
  tests measure frontier numerical error, not universal action equivalence.
- O6 covers captured 16×16 BF16 cuBLASLt GEMM, dynamic control fields, six bucket
  identifiers, output preservation and event ordering. These bucket tests do not
  capture the full trunk/vision model. Session model execution remains eager;
  Session is synchronous and does not claim cross-frame inference overlap.
- O7 is recorded control-plane stress using full-sized frontier banks and marker
  updates, real transaction/receipt/frame APIs and MockActuator. It is not 10,000
  full model inference steps or physical desktop actuation. Observations reuse
  recorded pixels with fresh frame provenance.
- Zero post-SEAL allocations refers to audited GPU runtime/driver allocation/free
  calls and stable free VRAM. Host strings/vectors/map nodes still allocate; pinned
  host allocation APIs are not included in the interposer's coverage.
- Module RAII owners retain static allocations within the validated MemoryPlan;
  SEAL is a boot lifecycle boundary, not migration to a single Arena allocation.
- Timing is one measured fixture run per mode, not a statistical benchmark or
  a general 2× latency guarantee. Portable verification is compilation only;
  execution was on the RTX 5060 Ti.
