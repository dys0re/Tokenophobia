# M2 — Full Cortex, FP8 Tape, Motor Integration (Gate 2 / O3–O4)

Verified 2026-12-24 on NVIDIA GeForce RTX 5060 Ti (`sm_120`, 36 SMs),
GCC 15.3.1, CUDA 13.3.73, Ninja. Real checkpoint:
`/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4`.

## Integration and isolation

Merged tracks A (`f8b1e88`), B (`b83f498`), and C (`04864d0`) onto `main`.
Both presets select `TP_PHASE=2`. M2 runtime targets are gated at phase 2:

- `tp_tape` → `tp_abi`, `tp_host`, `tp_device`.
- `tp_trunk` → `tp_ops`, `tp_attention`, `tp_gdn`, `tp_scan`, `tp_tape`.
- `tp_motor` → `tp_abi`, `tp_host`, `tp_ops`, `tp_compact_head`.

`fp8_tape_attention` appends BF16 K/V into FP8 `TapeView`, then calls split-KV
causal attention with `context_len=past+tokens`. Device capabilities and bounded
scratch are established at initialization; forward neither allocates nor
advances the cursor per layer. The trunk advances it once after all 32 layers.
The BF16 adapter remains available for the independent O4 comparison.

CMake checks a closed runtime dependency allow-list, cycles, forbidden motor
includes in cortex, state-module includes in motor, and offline includes in
both. Negative configure probes rejected `tp_trunk → tp_motor`,
`tp_motor → tp_tape`, and `tp_tape → tp_trunk`. Runtime libraries do not link
fixture readers. Only integration executables combine trunk and motor.
`ldd tp_m2_action_e2e` contains CUDA/cuBLAS and system libraries, no Python,
PyTorch, vLLM, or SGLang. PyTorch/Transformers are used **offline** to prepare
independent goldens and tokenizer assets, not by action inference.

All four M2 execution tests and GPU-based `tp_m2_prepare` use
`RESOURCE_LOCK tp_gpu`. Tape stress requires the Gate-0 oracle fixture;
M2 motor/model/action tests automatically require `m2_goldens`.
`TP_MODEL_DIR` also controls the motor test's checkpoint path.

## Reproduction and final verification

```sh
cmake --preset native
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure
cmake --preset portable-multiarch -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4
```

Clean native and portable builds: **0 warnings, 0 errors**. Final CTest:
**17/17 PASS, 0 failures, 149.50 seconds**.

| CTest | Result | Seconds |
|---|---|---:|
| `tp_abi_check` | PASS | 0.40 |
| `tp_device_probe_test` | PASS | 0.29 |
| `tp_arena_smoke` | PASS | 0.44 |
| `tp_forge_prepare` | PASS | 31.98 |
| `tp_oracle_prepare` | PASS | 2.06 |
| `tp_forge_arena_e2e` | PASS | 0.09 |
| `tp_m1_prepare` | PASS | 16.86 |
| `tp_m1_gemm_e2e` | PASS | 16.86 |
| `tp_m1_attn_e2e` | PASS | 0.98 |
| `tp_m1_gdn_e2e` | PASS | 9.26 |
| `tp_bench_compact_head` | PASS | 1.81 |
| `tp_m2_tape_stress` | PASS | 3.54 |
| `tp_m2_prepare` | PASS | 26.40 |
| `tp_m2_motor_e2e` | PASS | 19.32 |
| `tp_m2_modelcheck_e2e` | PASS | 4.78 |
| `tp_m2_action_e2e` | PASS | 10.93 |
| `tp_fixture_e2e` | PASS | 3.49 |

Motor: all grammar/codec/lexicon checks pass; resident/fallback full logits and
Top-1 are bit-exact for M=1,4 and eight DFA masks. Compact/full legal-vocabulary
Top-1 agrees 100%. Fallback scratch: 80,411,264 bytes; observed device
delta: 85,983,232 bytes (below 128 MiB).

Separate clean `TP_PHASE=0` and `TP_PHASE=1` configurations, offline disabled,
also built without warnings/errors and each passed their 3/3 foundation tests.
No M2 targets enter either configuration. `cuobjdump --list-elf` confirmed
`sm_80`, `sm_89`, `sm_90`, `sm_100`, and `sm_120` cubins in the portable tape
and trunk libraries; execution was tested only on `sm_120`.

## O3: 256K tape

Allocated 2,147,483,648 bytes each for K and V, 33,554,432 scale bytes, and
1,024 canary bytes. All eight layers and four KV heads exercised boundary
positions, including addresses beyond 2 GiB. Exact fixture quantization,
scales, FP32/BF16 reads and midpoint/sign/subnormal rounding passed.
**7,331,712 bits compared, zero differences; 22/22 invalid calls rejected;
10 allocation checks, all zero-byte delta; 9 attention cases; all canaries intact.**

| Context | Queries | max_abs | rel_l2 | Cosine | Max BF16 ULP |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 0.00195282697678 | 0.00176109207874 | 0.999998449611 | 0 |
| 68 | 4 | 0.0019525885582 | 0.00174428765011 | 0.999998478989 | 1 |
| 32 | 16 | 0.00195306539536 | 0.00174819847968 | 0.9999984719 | 1 |
| 64 | 32 | 0.00195318460464 | 0.00174741747924 | 0.999998473273 | 2 |
| 68 | 64 | 0.00195306539536 | 0.00174010204846 | 0.999998486032 | 1 |
| 131080 | 1 | 0.121662139893 | 0.00132231512727 | 0.999999230802 | 1 |
| 131080 | 4 | 0.123592376709 | 0.00132854430287 | 0.999999158942 | 11 |
| 262144 | 1 | 0.122455596924 | 0.00150796714802 | 0.999998874924 | 1 |
| 262144 | 4 | 0.120559692383 | 0.00165465965818 | 0.999998659531 | 6 |

## O4: independent 32-layer reference

The offline reference streams real checkpoint layers, decodes NVFP4 to exact
FP32 weights, and uses BF16 activations with FP32 GDN recurrence. The native
BF16-cache trunk is compared on a 10-token prefill and four teacher-forced
reference decode IDs (`561, 3841, 13477, 37550`). These are numerical parity
checks, not an assertion of unrestricted native full-vocabulary generation.
Thresholds: `max_abs/R ≤ 0.08`, `rel_l2 ≤ 0.03`, cosine `≥ 0.999`.

| Step | max_abs | R | max_abs/R | rel_l2 | Cosine |
|---|---:|---:|---:|---:|---:|
| prefill | 0.718750000 | 41.750000000 | 0.017215569 | 0.015679025 | 0.999877077 |
| decode_0 | 0.250000000 | 33.750000000 | 0.007407407 | 0.013074904 | 0.999917662 |
| decode_1 | 0.250000000 | 29.000000000 | 0.008620690 | 0.015539149 | 0.999879590 |
| decode_2 | 0.250000000 | 31.375000000 | 0.007968127 | 0.012923341 | 0.999916531 |
| decode_3 | 0.187500000 | 26.625000000 | 0.007042254 | 0.014256562 | 0.999898715 |

Prefill: **364.133453369 ms**; eager decode mean: **182.852645874 ms/token**
(CUDA events). Observed device peak: **6608.375000000 MiB**. Zero project
allocation/free calls during forward; final-hidden and cursor checks pass.

## Real FP8 action end-to-end

The checkpoint's chat template/tokenizer produces a **40-token** prompt:
“Move the mouse 10 pixels to the right without clicking. Output an action.”
The system message identifies mouse/keyboard computer control. The runtime
uses the actual 32-layer trunk, FP8 tape with **262,144-token capacity**,
CompactLexiconReadout, DFA mask, and ActionCodec. Action-only mode disables
the thought arbitration token at the initial state; subsequent tokens are
chosen greedily from the complete legal DFA mask. No numeric field or key
slice is forced. Even the final action-end token is consumed by the trunk.

```text
<|action_start|>10 0 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>
```

Decoded `ActionPacket`: **dx=10, dy=0, wheel=0, token_count=14**;
`S0=S1=S2=S3=S4=S5=[]`; transaction/receipt IDs both 1, token_begin 40.
The packet is decoded and validated, not dispatched to the operating system.

| Step | Token ID | Eager wall latency (ms) |
|---:|---:|---:|
| 0 | 248077 | 184.107281 |
| 1 | 16 | 184.106741 |
| 2 | 15 | 183.891213 |
| 3 | 220 | 183.861266 |
| 4 | 15 | 183.962714 |
| 5 | 220 | 183.933442 |
| 6 | 15 | 183.911396 |
| 7 | 248079 | 184.007550 |
| 8 | 248079 | 184.642244 |
| 9 | 248079 | 184.322670 |
| 10 | 248079 | 184.276924 |
| 11 | 248079 | 184.224282 |
| 12 | 248079 | 184.424795 |
| 13 | 248078 | 184.442507 |

Prefill wall time: **879.895901 ms**; eager decode wall mean:
**184.151073 ms/token**, including DFA, transfers, readout, full trunk, and
synchronization. The paths are warmed before the measured prompt is reset.

| Memory measurement | Bytes | GiB |
|---|---:|---:|
| Exact project allocation peak | 11,014,302,860 | 10.257868897 |
| Observed device-wide peak | 11,272,585,216 | 10.498413086 |
| Validated MemoryPlan arena | 14,600,164,352 | 13.597462654 |
| Actual usable budget (capped at 16 GiB) | 16,557,801,472 | 15.420654297 |

Memory accounting distinguishes **exact project `cudaMalloc` live-byte peak**
(link-time interception, positive control) from **observed device-wide usage**
(`cudaMemGetInfo` at initialization and synchronized decode boundaries).
The latter includes context/library/external usage and is not a continuous
measurement of unobserved transient driver allocations. All measured forward
and readout calls have zero project allocation/free calls after warmup.

The standard 9% spare-memory policy initially selected tiered embeddings in
the cuBLAS-loaded process. This test explicitly requests **1 GiB spare margin
plus the existing 512 MiB external reserve**, which retains CompactOnly and
256K tape. It validates each weight, lexicon, tape, scale, frontier, and
workspace category against the real MemoryPlan, as well as aggregate usage.
No full `lm_head` is loaded on GPU. The language checkpoint payload is
6,612,346,528 bytes; the compact head adds 4 MiB. Vision weights are not loaded
for this text-only M2 trunk test. Reserved future-stage plan regions are
validated but not physically allocated by this eager integration harness.

Scope: the action uses a short real prompt with full 256K **capacity**; the
separate tape stress test fills and attends over 256K **context**. O4 metrics
above use the BF16 adapter, while O3 tests FP8 arithmetic independently and
the action test exercises the native FP8 trunk/readout composition. This is
an eager correctness gate, not the later sealed-arena/CUDA-Graph engine.

## Cleanup

All three merged worktrees and their branches were removed with `git worktree
remove` and `git branch -d`. Removed `build/`, generated fixtures, Python caches,
and integration scratch logs/scripts. The milestone is committed on `main`;
nothing was pushed.
