# M4-C verification — 2026-12-24

Implemented the L6 composition root and O7 recorded-trajectory replay. All
runtime GPU executions and the standalone native build used the shared GPU lock.
Root CMake and all lower-layer source files are unchanged.

## Files created

- `engine/bootstrap/bootstrap.hpp`
- `engine/bootstrap/bootstrap.cpp`
- `engine/bootstrap/runtime_internal.hpp`
- `engine/session/session.hpp`
- `engine/session/session.cpp`
- `engine/session/report.hpp`
- `engine/main.cpp`
- `engine/build.sh`
- `engine/prepare_fixtures.py`
- `engine/README.md`
- `engine/VERIFICATION.md`
- `tests/m4_engine_e2e.cu`

## Exact build and execution commands

```sh
flock /tmp/tokenophobia-gpu.lock engine/build.sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' /home/dry/miniconda3/envs/ml/bin/python engine/prepare_fixtures.py --model /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4
flock /tmp/tokenophobia-gpu.lock engine/build/m4_engine_e2e
flock /tmp/tokenophobia-gpu.lock engine/build/tp_engine --info
flock /tmp/tokenophobia-gpu.lock engine/build/tp_engine --mode replay-10k --lexicon engine/fixtures/motor.tplexicon --tokenizer /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4/tokenizer.json
flock /tmp/tokenophobia-gpu.lock engine/build/tp_engine --mode smoke --model /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4 --lexicon engine/fixtures/motor.tplexicon --prompt engine/fixtures/multimodal_prompt.u32 --frame tests/data/m3_desktop.bgrx
```

`engine/build.sh` contains the complete source list and exact compilation/link
commands. Every object and executable uses:

```text
nvcc -std=c++20 -ccbin g++-15 -arch=native -Xcompiler=-Wall,-Wextra -I. --cudart shared
```

The audit library adds `-Xcompiler=-fPIC -shared`; executables link cuBLAS,
cuBLASLt and the existing runtime/driver audit library. The test additionally
links `--wrap=cudaMalloc,--wrap=cudaFree`. Native builds completed with **zero
compiler warnings and zero errors**; the final build log is empty.

## Real multimodal E2E and recorded-action O7 output

The fixture uses the same real forge lexicon and tokenizer-only chat template
as M3 (923 prompt tokens, 880 image placeholders). The full model runs all 27
vision layers, merger, 32 trunk layers, and greedy DFA-constrained readout. The
stress phase uses the resulting 14 action tokens, with full-sized dual banks
and persistent tape for all 10,000 steps. No window reset occurs within that run.

```text
{"sm_arch":120,"sm_count":36,"vram_bytes":16715481088,"usable_vram_bytes":16557801472,"workspace_bytes":2147483648,"tape_capacity":262144,"residency":"CompactOnly","memory_plan_bytes":14600164352,"allocated_bytes":12839619148,"sealed":true}
{"step_id":1,"epoch":1,"tape_pos":937,"frame_id":1,"capture_preprocess_ms":0.886,"vision_ms":480.253,"prefill_ms":22936.793,"decode_ms":2865.942,"exec_ms":0.490,"total_step_ms":26284.785,"action_tokens":[248077,16,15,471,16,220,15,248079,248079,248079,248079,248079,248079,248078],"action_wire":"<|action_start|>10 -1 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>","action":{"transaction_id":2,"receipt_id":1,"dx":10,"dy":-1,"wheel":0,"token_begin":923,"token_count":14},"transaction_phase":5,"receipt_phase":4,"reconciled_match":true,"frame_evidence_fresh":true}
multimodal_post_seal_allocs=0 multimodal_vram_delta_bytes=0
{"steps":10000,"vram_delta_bytes":0,"post_seal_allocs":0,"dispatches":6667,"duplicates":0,"aborts":3333,"full_accepts":3334,"partial_accepts":3333,"timeout_cases":70,"partial_ack_cases":69,"aborted_side_effects":0,"receipt_map_size":32,"max_receipt_map_size":32,"epoch_monotonic":true,"epoch":6669,"elapsed_ms":7844.658}
project_post_seal_allocs=0 project_peak_bytes=12839619148 project_live_bytes_after_teardown=0
PASS: real multimodal Session and 10000-step O7 recorded replay
```

The project allocation tracker exactly matches `RuntimeTelemetry.allocated_bytes`
at seal, and reports zero live bytes after all engine owners are destroyed.
The runtime/driver interposer is checked with a deliberate allocation/free pair
before the sealed interval. Both the real multimodal step and continuous O7
replay require exact `cudaMemGetInfo` equality and zero allocation/free calls.

The real action has dy=-1 despite the requested purely horizontal move. This is
a pipeline/protocol test, not a task-accuracy claim. Committed transactions are
phase 5; reconciled receipts are phase 4.

## Standalone replay CLI output

```json
{"steps":10000,"vram_delta_bytes":0,"post_seal_allocs":0,"dispatches":6667,"duplicates":0,"aborts":3333,"full_accepts":3334,"partial_accepts":3333,"timeout_cases":70,"partial_ack_cases":69,"aborted_side_effects":0,"receipt_map_size":32,"max_receipt_map_size":32,"epoch_monotonic":true,"epoch":6667,"elapsed_ms":7868.26}
```

The CLI deterministically encodes dx=10, dy=0, wheel=0 as its replay fixture.
Full accepts, partial accepts and aborts all execute the real ShadowTx APIs.
Partial accepts replay a complete action prefix after discarding an extra
speculative marker. The 70 timeout and 69 partial-acknowledgement cases test
Unknown receipt reconciliation without resending. Repeated requests after ACK
are deduplicated; requests after Unknown/reconciliation and aborted transactions
are rejected before reaching the actuator.

## Coverage boundaries

This is eager composition, with existing module-owned startup allocations
validated against the solved total MemoryPlan. It does not duplicate those
allocations in an unused Arena image, nor claim CUDA Graph integration. The
current checkpoint loader supports only CompactOnly and incompatible explicit
residency overrides are rejected. No GPU identity, SM count or VRAM constant is
hardcoded in the engine.

Recorded replay is control-plane stress with deterministic hidden/tape suffix
markers, not model-equivalent numerical inference. Recorded state cannot be
consumed by model inference without an explicit stateless window reset. Mock
post-action observations republish the captured pixels with fresh frame IDs;
no physical desktop actuator is claimed. Timeout compensation plans are
reported by Reconciler; they are not blindly executed. Existing lower-layer
host maps/strings and telemetry vectors allocate host memory; only GPU
allocation freedom is asserted here. No Python, PyTorch, vLLM, SGLang, forge or
oracle library is linked into the runtime (verified with `ldd`).

## `tp_engine --info` output

```json
{"sm_arch":120,"sm_count":36,"vram_bytes":16715481088,"usable_vram_bytes":16557801472,"workspace_bytes":2147483648,"tape_capacity":262144,"residency":"CompactOnly","memory_plan_bytes":14600164352,"allocated_bytes":0,"sealed":false}
```

## CLI smoke output

```json
{"step_id":1,"epoch":1,"tape_pos":937,"frame_id":1,"capture_preprocess_ms":0.887,"vision_ms":481.606,"prefill_ms":22942.290,"decode_ms":2857.018,"exec_ms":0.414,"total_step_ms":26282.511,"action_tokens":[248077,16,15,471,16,220,15,248079,248079,248079,248079,248079,248079,248078],"action_wire":"<|action_start|>10 -1 0<|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_sep|><|action_end|>","action":{"transaction_id":2,"receipt_id":1,"dx":10,"dy":-1,"wheel":0,"token_begin":923,"token_count":14},"transaction_phase":5,"receipt_phase":4,"reconciled_match":true,"frame_evidence_fresh":true}
```

## Cleanup

Generated `engine/build/` binaries/objects/audit library, `engine/fixtures/`
lexicon/prompt files and the initial `/tmp/m4_bootstrap.o` were removed before
commit. No `tp_engine_*` SHM objects remained after the completed GPU processes.
Only the files listed above are included in the commit.
