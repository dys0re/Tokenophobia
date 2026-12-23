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

Build and verify through the root CMake/CTest workflow:

```sh
cmake --preset native
cmake --build --preset native -j 4
ctest --test-dir build/native --output-on-failure -R 'tp_m4_|tp_engine_'
```

CTest prepares the shared M2 fixtures automatically and serializes GPU tests.
Session uses SuffixProposalSource and BurstVerifier with preallocated speculative
frontier scratch; rejected prefixes are replayed before correction. The three
PipelineScheduler streams gate ingress, compute, and dispatch completion.
The E2E test compares sequential and burst action payloads (excluding unique
transaction/receipt IDs), records decode timing and committed tokens per sweep,
and audits runtime/driver GPU allocation calls. Host heap allocations remain.
See [M4_VERIFICATION.md](../M4_VERIFICATION.md) for results and coverage limits.
