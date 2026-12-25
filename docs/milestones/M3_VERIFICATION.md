# M3 verification — 2026-12-24

Integrated M3-A `c1ec3ec`, M3-B `1a4e249`, and M3-C `0969ff6` into `main`.
Hardware: NVIDIA GeForce RTX 5060 Ti, 16,311 MiB; driver 615.78.08;
CUDA 13.3.73; GCC 15.3.1. Native Debug, portable Release.

## Integration and verification

- Both presets select TP_PHASE=3. Separate TP_PHASE=0/1/2 configurations build.
- Exact project-edge allowlists, required edges, cycle detection, phase-3 source
  ownership, and source/header isolation are checked during configuration.
  FrameRing requires ABI/host/device + rt/pthread; retina requires FrameRing/ops;
  clock requires ABI/host. Retina cannot include clock/motor; clock cannot include
  cortex/retina/motor or introduce GPU kernels/BLAS. Manual review confirms clock
  implements state copying, transaction/receipt control, and reconciliation only.
- Negative configuration controls rejected forbidden edges, missing edges,
  forbidden includes, and model kernels in clock; baseline configuration passed.
- M3 fixture setup creates its output directory and reconstructs Transformers'
  nonpersistent rotary module on CPU, including both rotary frequency buffers.
  The first integration run exposed the meta-buffer compatibility bug; it was fixed.
- Native runtime links CUDA/cuBLAS and C++/system libraries, plus a test allocation
  interposer. No Python, PyTorch, vLLM, SGLang, or oracle library is linked into the
  closed-loop executable. Python/Transformers/PyTorch are **offline oracle only**.

## Final results

Commands completed successfully:

```sh
cmake --preset native
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure
cmake --preset portable-multiarch -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4
```

Native clean build: **0 warnings, 0 errors**. Portable build: **0 warnings,
0 errors** for `80;89;90;100;120`. Additionally enabled `TP_BUILD_OFFLINE=ON`
with the native Python interpreter and compiled **all test executables**, including
`tp_m3_closed_loop_e2e`, for all five architectures. Portable verification is
compile-only; GPU execution was on the RTX 5060 Ti. TP_PHASE=0/1/2 each built with
`TP_BUILD_OFFLINE=OFF`, testing enabled, and native CUDA architecture.

**22/22 CTests passed, 0 failed; 333.21 seconds.** Includes 7 M0/fixture tests,
5 M1 tests, 5 M2 tests, and these 5 M3 tests (setup fixtures included):

| CTest | Result | Seconds |
|---|---|---:|
| tp_m3_frame_ring_e2e | PASS | 12.18 |
| tp_m3_clock_e2e | PASS | 4.68 |
| tp_m3_prepare | PASS | 28.70 |
| tp_m3_vit_e2e | PASS | 37.36 |
| tp_m3_closed_loop_e2e | PASS | 67.28 |

### ViT O2

After the full run, the vision test success message was clarified to say
“diagnostic-image” rather than “real-image”; its rebuilt executable also passed
a direct rerun. No numerical checks or runtime code changed.

All six pass: max_abs/R ≤ 0.04, relative L2 ≤ 0.015, cosine ≥ 0.9998.
All have max_abs=0.062500000; all three position axes are bit-exact; zero forward
allocations and zero free-memory delta on every case.

| Diagnostic image | max_abs/R | Relative L2 | Cosine |
|---|---:|---:|---:|
| red | 0.003759398 | 0.002603053 | 0.999996612 |
| green | 0.003984064 | 0.002594766 | 0.999996634 |
| blue | 0.003676471 | 0.002754888 | 0.999996206 |
| horizontal_gradient | 0.003597122 | 0.002619849 | 0.999996569 |
| vertical_gradient | 0.004926108 | 0.002611961 | 0.999996592 |
| numbered_checkerboard | 0.005000000 | 0.002010092 | 0.999997980 |

CUDA-event vision benchmark: `frame_latency_ms average=480.348815918 min=480.009307861 p50=480.393218994 runs=5`.

### FrameRing and clock

Four-slot SHM: 1,000-frame stress, zero state violations and zero GPU/host payload
mismatches. FP32 max_abs=0; BF16 max_abs=0, mismatches=0, max_ULP=0.
100 measured frames after 10 warmup frames:

```
Latency PASS (100 frames, 10 warmup, wall clock SHM write through event retirement): min=0.854884 mean=0.86596519 p50=0.862165 p95=0.887734 p99=0.893531 max=0.919096 ms
```

Clock: **44/44** `(L=1..8, accepted=0..L)` cases bit-exact against sequential
synthetic GPU updates on full bank geometry. **191,838 checks** pass, including
chained transactions, lifecycle errors, replay failure/exception handling,
receipt provenance, idempotency, Unknown retention, and compensation paths.

```
[PASS] O7 10000-step GPU/host stress: dispatches=9000 aborts=1000 timeouts=1000 partial_acks=1000 drift_compensations=1000 duplicate_probes=7000 blocked_blind_retries=10000 duplicate_dispatches=0 aborted_side_effects=0
[PASS] O7 memory: peak_receipts=17 peak_attempt_records=16 retained_limit=16 mock_history_limit=128 final_receipts=0 final_attempt_records=0
```

### Full multimodal closed loop

Final measured run (wall times in ms):

```
visual_weight_bytes=912020960 language_allocation_bytes=6612398080 lexicon_weight_bytes=4194304
SHM_Preprocess_ms=0.998397 ViT_Merger_ms=480.585561 Multimodal_Prefill_ms=21615.877898 Eager_Decode_ms_per_tok=196.900748 prompt_tokens=923 action_tokens=14
wire=<|action_start|>10 -1 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>
ActionPacket dx=10 dy=-1 wheel=0 transaction_id=2 receipt_id=1
Receipt=Reconciled matched=1 fresh_mock_frame=1 dispatch_calls=1
project_cudaMalloc_peak_bytes=12807672956 sampled_device_peak_bytes=13074038784 forward_allocations=0 runtime_driver_allocations=0
```

ActionPacket: transaction_id=2, receipt_id=1, dx=10, dy=−1, wheel=0,
motor_class=0, token_begin=923, token_count=14, flags=0, reserved=0.
All six key slices are empty. Transaction is Committed; receipt is Reconciled,
one dispatch, matching motor state, and no compensation. Project peak is
12,807,672,956 bytes (11.928074952 GiB); sampled device peak is
13,074,038,784 bytes (12.176147461 GiB), below both 16 GB and 16 GiB.


## Coverage boundaries

The closed-loop composition loads 912,020,960 bytes of real visual weights
(869.770966 MiB), 6,612,398,080 allocated bytes of real CompactOnly language
weights, and 4,194,304 bytes of compact lexicon weights. No full lm_head is loaded.
Both frontier banks use the full 48 MiB recurrent state and convolution/hidden
state geometry. FP8 tape capacity is 262,144; this test occupies 937 tokens.
The separate M2 stress suite exercises the long-tape boundaries.

A checked-in real 1280×720 BGRX desktop capture enters pinned four-slot SHM,
GPU preprocessing, all 27 vision layers, and the 2×2 merger. Exactly 880×4096
visual rows replace the 880 image-pad embeddings in a 923-token chat prompt.
All three position arrays match the independent Transformers full-prompt oracle
bit-for-bit; post-image/decode position delta is −840. The full 32-layer trunk
runs against shadow state; only the completed transaction publishes that bank.

DFA decoding is greedy over legal logits, with thought escape disabled for the
explicit action request. No action numbers are hardcoded. The model emits a
14-token packet with dx=10, dy=−1, wheel=0 and six empty key slices. This is a
pipeline/protocol test, **not a task-accuracy claim**: dy differs from the requested
purely horizontal movement.

MockActuator receives one committed packet. Expected motor state is stored in the
shadow frontier before commit; observed cursor/event state reconciles with that
prediction. A newly issued FrameRing frame ID supplies fresh evidence, but its
pixels replay the captured frame. This is a mock feedback loop, not physical OS
actuation or live post-action screen perception. Mock key/button targets derive
from receipt expectations; real keyboard execution is not demonstrated here.
SHM payload is shared, while ring control is process-local SPSC.

Allocation assertions cover GPU runtime/driver allocations and frees after full
shape warmup, not host vectors/strings. Project cudaMalloc live-byte peak is exact;
device-wide usage is sampled at synchronized stages, not continuously profiled.
Stage timings are instrumented wall times, including transfer/synchronization and
prefill splice/position checks. Vision-only benchmark uses CUDA events. These are
single-device measurements, not a real-time performance guarantee.

Vision O2 uses six synthetic diagnostic images (solid RGB, two gradients, numbered
checkerboard), real checkpoint weights, FP32-state Transformers math SDPA, and
BF16 public boundaries. It does not establish equivalence to an all-BF16 residual
policy. The 44-case clock oracle uses deterministic synthetic GPU state updates
at full bank geometry; the real-model closed loop demonstrates full acceptance,
not every partial-acceptance combination with real model math.

## Repository cleanup

All three merged worktrees and their branches were removed. Generated `build/`,
Python caches, and task temporary artifacts were removed after recording results.
The captured raw frame under `tests/data/` is an intentional reproducible test
input, not a temporary artifact. No push was performed.
