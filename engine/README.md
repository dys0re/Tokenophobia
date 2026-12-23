# L6 composition root

`EngineRuntime` probes the device, solves and validates an arena MemoryPlan,
loads real checkpoint/visual/compact weights, provisions FP8 tape, full dual
frontier banks, pinned SHM, and static workspaces, warms the operators, checks
headroom and seals. The existing checkpoint loader supports `CompactOnly`;
other explicit residency overrides fail rather than misreporting residency.
Existing module RAII owners retain their allocations: the engine does not
allocate a duplicate, unused Arena image. Exact owned payload/workspace totals
must fit the validated plan. This is eager execution; graph capture is outside
this milestone's composition path.

A runtime supports one synchronous Session at a time. `StatelessWindow` clears
frontier state and resets the valid tape cursor before each step, preserving
epoch and unique transaction IDs. Old tape bytes become unreachable, and are
overwritten on append. `PersistentTape` keeps state and rejects capacity exhaustion
before beginning a transaction; it never silently wraps history.

Recorded replay is explicit control-plane replay, not approximate inference.
It uses full-sized frontier banks and deterministic hidden/tape suffix markers,
and exercises real transaction copy/publish/partial-replay/abort, DFA, codec,
FrameRing events, receipt gating, actuator and reconciliation APIs. An incomplete
speculative suffix is discarded before replaying the complete recorded action.
The standalone CLI encodes a deterministic dx=10 action; the E2E stress run
replays the action actually produced by the real model. Recorded state cannot
subsequently feed real model inference without a stateless window reset.

Reconciliation observations republish the captured pixels with fresh ring
provenance. This tests mock feedback, not physical OS actuation. Timeouts and
partial acknowledgements are reconciled without blind resend. Terminal receipts
are pruned to 32 entries; unresolved receipts are retained and apply backpressure.
Existing receipt/grammar/codec/telemetry APIs allocate host strings and map nodes;
this milestone audits **GPU** runtime/driver allocations, not host heap freedom.

Build without changing the root CMake file (CUDA toolkit and g++-15 required):

```sh
flock /tmp/tokenophobia-gpu.lock engine/build.sh
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' python engine/prepare_fixtures.py \
  --model /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4
flock /tmp/tokenophobia-gpu.lock engine/build/tp_engine --info
flock /tmp/tokenophobia-gpu.lock engine/build/m4_engine_e2e
flock /tmp/tokenophobia-gpu.lock engine/build/tp_engine --mode replay-10k \
  --lexicon engine/fixtures/motor.tplexicon \
  --tokenizer /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4/tokenizer.json
flock /tmp/tokenophobia-gpu.lock engine/build/tp_engine --mode smoke \
  --model /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4 \
  --lexicon engine/fixtures/motor.tplexicon \
  --prompt engine/fixtures/multimodal_prompt.u32 --frame tests/data/m3_desktop.bgrx
```

The offline fixture helper uses the same tokenizer template and forge lexicon
packing as `tests/prepare_m2.py`, without preparing unrelated model goldens.
No Python/framework process is invoked by the runtime. The standalone build
links the existing test-only allocation interposer into both executables for
runtime/driver auditing; missing instrumentation is reported as `null`, never
as zero. The test requires and positively tests the interposer. It also wraps project
`cudaMalloc`/`cudaFree` calls, checks the exact owned-byte telemetry against live
allocations, and requires zero live project GPU bytes after runtime destruction.

The test accepts optional `MODEL FIXTURE_DIRECTORY RAW_BGRX` arguments.
Remove generated `engine/build/` and `engine/fixtures/` after validation.
