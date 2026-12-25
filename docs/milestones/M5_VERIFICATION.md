# M5 P1 release integration — 2026-12-24

Merged M5-A `a78ec73`, M5-B `a29f5e1`, and M5-C `1bcfec0` onto `main`.
M4 baseline: `f0fab14`. Hardware: NVIDIA GeForce RTX 5060 Ti, 16,311 MiB,
driver 615.78.08; CUDA 13.3.73, GCC 15.3.1. Native Debug; portable Release.

## Integration and modularity

- All six M5 libraries are gated by `TP_PHASE >= 4`. Both presets select phase 4;
  phases 0–3 were separately configured and built with offline/testing disabled.
- Exact required project dependencies and implementation source ownership are
  checked, along with cycles and forbidden source includes:

  | Target | Direct project dependencies |
  |---|---|
  | `tp_delta` | `tp_abi`, `tp_host`, `tp_device` |
  | `tp_gdn_island` | `tp_gdn`, `tp_ops` |
  | `tp_motor_island` | `tp_burst`, `tp_motor`, `tp_ops` |
  | `tp_decision` | `tp_motor`, `tp_ops` |
  | `tp_router` | `tp_retina`, `tp_ops` |
  | `tp_mtp` | `tp_ops` |

- Router additionally links the external `CUDA::cublas` library. The initial
  integration build exposed this missing link; it was fixed before the final
  clean build. No project edge was broadened to conceal it.
- Isolated configuration controls passed: baseline accepted; MTP→motor linkage,
  missing delta→device edge, extra delta implementation source and MTP→motor
  header include each rejected with the intended diagnostic.
- `git diff f0fab14 -- core/abi cortex/trunk` is empty. Both directory trees are
  identical to M4, including headers and implementations:
  `core/abi`: `4bc25474d6c5034cbe32391558705c3c83d9e092`;
  `cortex/trunk`: `8efe33ab6fea9c840008ceaa67bd056a7bbca4c7`.
- CTest runs `tp_m5_prepare` automatically for the extension test. Island tests
  reuse the M2 lexicon fixture. All four M5 tests hold `RESOURCE_LOCK tp_gpu`.
  Fixture output goes into `build/native/gate4`; model/fixture paths are passed
  explicitly to the test executables. Runtime libraries never link test fixtures.

## Reproduction

```sh
cmake --preset native
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure
cmake --preset portable-multiarch -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4
```

Default model paths are the real `OpenSkydive-9B-Single256K-NVFP4` checkpoint
and `OpenSkydive-9B-preview` under `/home/dry/data/models`. The latter supplies
`recurrent_router.pt` and `model-mtp-preserved.safetensors`.

## Final build and test results

Native clean build: **0 warnings, 0 errors**. Portable `80;89;90;100;120`
build: **0 warnings, 0 errors**; additionally enabled `TP_BUILD_OFFLINE=ON`
and compiled every offline/E2E executable for all five architectures, also
with **0 warnings, 0 errors**. Phase 0/1/2/3 builds passed without diagnostics.

Full native suite: **31/31 PASS, 0 failed, 506.01 seconds**.
Forge Python regressions: **8/8 PASS, 76.572 seconds**.
Oracle Python regressions: **56/56 PASS, 10.30 seconds**.

| Gate 4 CTest | Result | Seconds |
|---|---|---:|
| tp_m5_delta_check | PASS | 59.89 |
| tp_m5_prepare | PASS | 11.10 |
| tp_m5_island_bench | PASS | 7.24 |
| tp_m5_extension_check | PASS | 5.03 |

## FP32 delta journal and branch isolation

```text
Payload: 789504 B/node; DeltaNode=48 B; DeltaJournalView=80 B; FP32 canonical=50331648 B
O5 normal tree: max_abs=2.23517418e-08 rel_l2=3.15892637e-07 (all nodes, all commits, depths 1..8)
Zero pollution: GDN/KV/Conv sibling memcmp=0; KV FP32+BF16 max_abs=8.94069672e-08 rel_l2=9.78114858e-08; Conv max_abs=2.98023224e-08 rel_l2=6.74288249e-08
O5 alpha=1e-6: max_abs=8.38190317e-09 rel_l2=3.0937921e-07 (all nodes, all commits, depths 1..8)
```

Full 24×32×128 canonical FP32 state; depths 1/2/4/8, branch counts 1/4,
shared prefix of depth−1 and accepted branch 0. Exact emitted table:

| Depth | B | Method | Latency (us) | HBM model (MB) | Extra VRAM (MiB) | max_abs | rel_l2 | Delta vs Snapshot | Delta vs Replay |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | Snapshot | 883.536 | 402.653 | 48.000 | 0 | 0 | 2.179x | 2.178x |
| 1 | 1 | Rollback Replay | 882.853 | 402.653 | 48.000 | 0 | 0 | 2.179x | 2.178x |
| 1 | 1 | Delta Journal | 405.416 | 152.574 | 0.816 | 1.49011612e-08 | 4.54256205e-08 | 2.179x | 2.178x |
| 1 | 4 | Snapshot | 2752.504 | 1308.623 | 192.000 | 0 | 0 | 3.506x | 4.298x |
| 1 | 4 | Rollback Replay | 3373.565 | 1610.613 | 48.000 | 0 | 0 | 3.506x | 4.298x |
| 1 | 4 | Delta Journal | 784.984 | 305.938 | 3.262 | 1.49011612e-08 | 4.54256205e-08 | 3.506x | 4.298x |
| 2 | 1 | Snapshot | 1244.165 | 603.980 | 48.000 | 0 | 0 | 2.284x | 2.286x |
| 2 | 1 | Rollback Replay | 1245.099 | 603.980 | 48.000 | 0 | 0 | 2.284x | 2.286x |
| 2 | 1 | Delta Journal | 544.677 | 205.274 | 1.631 | 1.49011612e-08 | 6.45836724e-08 | 2.284x | 2.286x |
| 2 | 4 | Snapshot | 4187.731 | 2113.929 | 192.000 | 0 | 0 | 4.388x | 5.412x |
| 2 | 4 | Rollback Replay | 5164.544 | 2617.246 | 48.000 | 0 | 0 | 4.388x | 5.412x |
| 2 | 4 | Delta Journal | 954.285 | 361.007 | 4.077 | 1.49011612e-08 | 6.45836724e-08 | 4.388x | 5.412x |
| 4 | 1 | Snapshot | 1959.251 | 1006.633 | 48.000 | 0 | 0 | 2.207x | 2.215x |
| 4 | 1 | Rollback Replay | 1966.664 | 1006.633 | 48.000 | 0 | 0 | 2.207x | 2.215x |
| 4 | 1 | Delta Journal | 887.811 | 313.043 | 3.262 | 2.23517418e-08 | 8.94938684e-08 | 2.207x | 2.215x |
| 4 | 4 | Snapshot | 7080.181 | 3724.542 | 192.000 | 0 | 0 | 5.029x | 6.221x |
| 4 | 4 | Rollback Replay | 8757.675 | 4630.512 | 48.000 | 0 | 0 | 5.029x | 6.221x |
| 4 | 4 | Delta Journal | 1407.744 | 473.513 | 5.709 | 2.23517418e-08 | 8.94938684e-08 | 5.029x | 6.221x |
| 8 | 1 | Snapshot | 3390.379 | 1811.939 | 48.000 | 0 | 0 | 1.816x | 1.828x |
| 8 | 1 | Rollback Replay | 3413.331 | 1811.939 | 48.000 | 0 | 0 | 1.816x | 1.828x |
| 8 | 1 | Delta Journal | 1867.096 | 538.056 | 6.524 | 1.49011612e-08 | 1.06800866e-07 | 1.816x | 1.828x |
| 8 | 4 | Snapshot | 12844.888 | 6945.767 | 192.000 | 0 | 0 | 4.965x | 6.140x |
| 8 | 4 | Rollback Replay | 15884.547 | 8657.043 | 48.000 | 0 | 0 | 4.965x | 6.140x |
| 8 | 4 | Delta Journal | 2587.128 | 707.999 | 8.971 | 1.49011612e-08 | 1.06800866e-07 | 4.965x | 6.140x |

HBM model is analytical requested bytes, **not profiler DRAM counters**.
Snapshot/Replay numerical equality here is relative to the same sequential
reference; delta preserves numerical tolerance rather than bitwise state equality.

## Persistent islands: CUDA-event timings

`selected A=64 B vocab_rows=8 rows_per_pass=4`. Tiles are selected from SM count/shared-memory capability.

| Island A tile rows | Unfused (µs) | Fused (µs) | Speedup |
|---:|---:|---:|---:|
| 16 | 88.0990447998 | 32.6409606934 | 2.69903349876× |
| 32 | 88.0990447998 | 21.3632011414 | 4.12386894226× |
| 64 | 88.0990447998 | 15.3356800079 | 5.74471092224× |
| 64 | 88.0990447998 | 15.3012809753 | 5.75762557983× |

The repeated tile row is the independently timed capability-selected configuration.

| Island B weights | M | Accepted | Unfused (µs) | Fused (µs) | Speedup |
|---|---:|---:|---:|---:|---:|
| real | 1 | 1 | 44.7740783691 | 14.2239999771 | 3.14778399467× |
| real | 1 | 0 | 44.7416000366 | 14.2292795181 | 3.144333601× |
| real | 2 | 2 | 78.8600006104 | 16.1897602081 | 4.87098026276× |
| real | 2 | 0 | 45.5337600708 | 16.122718811 | 2.82419872284× |
| real | 4 | 4 | 148.548156738 | 20.1392002106 | 7.37607049942× |
| real | 4 | 0 | 48.1897621155 | 19.9534397125 | 2.41511058807× |
| real | 8 | 8 | 289.121276855 | 38.0249595642 | 7.60346031189× |
| real | 8 | 0 | 54.631362915 | 37.6774406433 | 1.44997537136× |
| synthetic | 1 | 1 | 44.7027206421 | 14.2227201462 | 3.14304995537× |
| synthetic | 1 | 0 | 44.6830406189 | 14.2116794586 | 3.14410686493× |
| synthetic | 2 | 2 | 78.7032012939 | 16.1910400391 | 4.86091089249× |
| synthetic | 2 | 0 | 45.4665641785 | 16.1209602356 | 2.82033848763× |
| synthetic | 4 | 4 | 148.141281128 | 20.1193599701 | 7.36312103271× |
| synthetic | 4 | 0 | 48.1060791016 | 19.9347190857 | 2.41318058968× |
| synthetic | 8 | 8 | 287.727844238 | 38.0345611572 | 7.56490516663× |
| synthetic | 8 | 0 | 54.5382423401 | 37.6555213928 | 1.44834649563× |

Numerical and replay checks (exact emitted values):

```text
A/16/y max_abs=0 R=5.57945775986 rel_l2=0
A/16/S max_abs=0 R=1 rel_l2=0
A/16/tail max_abs=0 R=4.52998638153 rel_l2=0
A/32/y max_abs=0 R=5.57945775986 rel_l2=0
A/32/S max_abs=0 R=1 rel_l2=0
A/32/tail max_abs=0 R=4.52998638153 rel_l2=0
A/64/y max_abs=0 R=5.57945775986 rel_l2=0
A/64/S max_abs=0 R=1 rel_l2=0
A/64/tail max_abs=0 R=4.52998638153 rel_l2=0
A/64/y max_abs=0 R=5.57945775986 rel_l2=0
A/64/S max_abs=0 R=1 rel_l2=0
A/64/tail max_abs=0 R=4.52998638153 rel_l2=0
A/BF16/null/y max_abs=0 R=4.79598426819 rel_l2=0
A/BF16/null/S max_abs=0 R=1 rel_l2=0
A/BF16/null/tail max_abs=0 R=4.52998638153 rel_l2=0
A/inplace/S max_abs=0 R=1 rel_l2=0
B/real cases=114 max_abs_logit=0 exact heads/prefix PASS; graph replay bit-exact; allocations=0
B/synthetic cases=114 max_abs_logit=0 exact heads/prefix PASS; graph replay bit-exact; allocations=0
```

## Extension ABI verification

DecisionProbe uses synthetic FP32 weights. Router uses 35 real tensors under
the reconstructed contract. MTP uses 15 real BF16 tensors. Exact emitted results:

```text
PASS DecisionProbeHead: results_max_abs=7.15255737305e-07 diagnostics_max_abs=7.15255737305e-07 m1_us=6.2044801712 decode_tokens=0 typed/polymorphic=bitwise_equal
PASS HybridRetinaVisualRouter CONTRACT K=880 score_cos=1 score_max_abs=1.54972076416e-06 state_cos=1 state_max_abs=6.10947608948e-07 us_with_state_reset=377.984283447 exact_indices/coordinates/embeddings=yes
PASS HybridRetinaVisualRouter CONTRACT K=200 score_cos=1 score_max_abs=1.54972076416e-06 state_cos=1 state_max_abs=5.51342964172e-07 us_with_state_reset=334.458251953 exact_indices/coordinates/embeddings=yes
PASS HybridRetinaVisualRouter CONTRACT K=64 score_cos=1 score_max_abs=1.54972076416e-06 state_cos=1 state_max_abs=5.06639480591e-07 us_with_state_reset=327.292785645 exact_indices/coordinates/embeddings=yes
PASS router transactions: abort bitwise canonical rollback; commit fast-publish
PASS MtpHead step=0 cos=0.999999997895 rel_l2=6.48871711352e-05 max_abs=0.0078125 position=11
PASS MtpHead step=1 cos=0.999990651784 rel_l2=0.00432468281372 max_abs=0.0625 position=12
PASS MtpHead single_step_us=1223.02929688 (CUDA Graph replay, CUDA Events)
PASS MtpProposalSource + IReadoutHead + MotorGrammar: proposals=3 sequence_us_including_host_sync=4203.16796875 tokens=10,18,22,
ALL IMPLEMENTED CONTRACT CHECKS PASS. Router original-v62 equivalence remains UNVERIFIED: forward source unavailable.
```

## Coverage boundaries

- This is the requested M5 module integration and its executable checks, not
  completion of every aspirational Gate 4 item in ROADMAP.md. No three-task
  OSWorld rerun, full-model 256K latency study, physical actuator deployment,
  or Nsight byte-counter audit was performed.
- Delta/islands are separately callable libraries and standalone benchmarks;
  the production Session still uses its M4 execution path. The GDN island
  fuses convolution, recurrence and gated normalization, not journal Apply2.
  No end-to-end P1 speedup is established by these local measurements.
- Delta traffic is a logical analytical request model (decimal MB), including
  assumed payload reuse; it is **not measured HBM/DRAM traffic**. Extra VRAM is
  method backing, excluding common canonical/input/output storage. The delta
  layout includes reserved branch-KV capacity even in the GDN-only ablation.
  Latency uses 3 warmups and 12 CUDA-event samples per method/configuration.
- Island timings average 200 CUDA-event iterations after 20 warmups, on one GPU.
  A uses synthetic activations/weights; B uses real final-norm/compact weights
  with generated hidden inputs and both real/synthetic correctness controls.
  B's unfused timing is norm + compact head + a device prefix verifier; it
  excludes production host synchronization. These are local fixed-model shapes,
  with capability-selected tiles, not arbitrary-model kernels or cross-GPU data.
- Island allocation checks use the existing allocation interposer and a canary;
  graph replays compare outputs bitwise. Extension tests inspect captured graphs
  for allocation/free nodes; this is narrower than a full runtime API interposer.
- DecisionProbe reference weights are synthetic. Router exports 35 real tensors,
  but its state-only selection/scoring/GRU reference is an explicit reconstruction.
  The published training wrapper imports an unavailable `hybrid_retina_router`
  forward and contains temporal/rod/global-token paths outside this contract.
  Exact indices, coordinates and gathers therefore certify the implemented
  contract only, **not original-v62 forward equivalence**.
- MTP uses 15 real preserved BF16 tensors, independent PyTorch evaluation,
  offset norms, gated attention, and embedding-first concatenation. The
  `MtpProposalSource` adapter lives in the test composition, outside `cortex/`;
  its three legal proposals are not an acceptance-rate or throughput claim.
- CUDA portable verification is compilation for five architecture targets;
  execution and all timings are from the RTX 5060 Ti. Numbers are a single
  verification run, not confidence intervals or general latency guarantees.

After recording results, build directories, generated fixtures, Python caches,
temporary integration artifacts, and the three merged worktrees/branches were
removed. The release commit is local on `main`; nothing was pushed.
