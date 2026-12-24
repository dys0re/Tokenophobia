# M6 Performance Sprint

## Reproduction

Measured on 2026-12-24 on a GeForce RTX 5060 Ti (16,311 MiB, SM 120), NVIDIA driver 615.78.08, CUDA 13.3.73 and GCC 15. The native-perf preset inherits the native checkpoint and Python settings. Both real checkpoints and the offline Python dependencies in the README are required.

```sh
cmake --preset native-perf
cmake --build --preset native-perf --clean-first -j 4
ctest --test-dir build/native-perf --output-on-failure
cmake --preset portable-multiarch
cmake --build --preset portable-multiarch --clean-first -j 4
```

For a focused rerun use `ctest --test-dir build/native-perf -V -R 'tp_m4_engine_e2e|tp_m6_'`. CTest brings in the setup fixtures and serializes GPU workloads. The projection test reads the four real M1 projection matrices. The sequence test supplies its own reference cases. The M3 Transformers fixture generator now also processes the checked-in desktop capture. The vision test checks that its BGRX bytes match the oracle input.

## Production path

- All 168 NVFP4 projections use the small-M decode path through eight rows. Longer inputs select a pre-tuned cuBLASLt plan by projection shape and row count. Four shapes share one 32 MiB BF16 tile and library workspace on the trunk stream. Only projection rows can be padded. The sequence layers, positions, tape and transaction operate on the actual length.
- Each GDN layer caches its FP32 gate constants at initialization. Convolution applies the BF16 boundary before recurrence. One to eight tokens use sequential small-M GDN, longer inputs use the 32-token WY scan. The FP8 tape adapter and default mixed-compensated vision encoder run in the production Session.
- Preallocated pinned decode staging keeps IDs and positions alive across asynchronous submissions. Frame-ready and egress events order the streams. The CPU still waits for grammar decisions and burst verification, and dispatch waits for committed egress. Timing events are created before SEAL.
- The trunk has no motor or clock dependency. The engine composes them. The benchmark targets do not enter the runtime DAG.

## Product-923 protocol

The input is one recorded 1280×720 BGRX desktop, a 923-token prompt including 880 visual rows, and a 14-token action. The benchmark uses a stateless window and a mock actuator. It runs a warmup in each mode followed by nine alternating sequential/burst pairs in the same sealed runtime. Each cell is an independent median. Stage medians need not sum to the median total.

The CUDA interval starts on ingress before frame-ring capture and ends on compute after the last decoded row. It includes transfers, stream dependencies and idle time during host decisions. It is elapsed time, not a sum of kernel durations. Wall time covers the full synchronous step including reset, dispatch and reconciliation. Both exclude checkpoint loading, plan tuning and boot warmup. M4 recorded individual host timings with stage synchronizations. Only wall totals are used for historical speedup.

| Product-923, ms | M4 sequential | M4 burst | M6 sequential P50 | M6 burst P50 |
|---|---:|---:|---:|---:|
| Capture and preprocessing | 0.892 | 0.851 | 0.851 | 0.855 |
| Vision and merger | 480.547 | 480.159 | 158.907 | 158.908 |
| Prefill, 923 tokens | 20,910.970 | 20,877.914 | 379.573 | 379.204 |
| Decode, 14 tokens | 2,753.054 | 1,370.764 | 210.928 | 117.817 |
| Decode weight sweeps | 14 | 7 | 14 | 7 |
| GPU event total | — | — | 750.220 | **656.847** |
| Full Session wall time | 24,146.593 | 22,730.830 | 751.011 | **657.647** |
| Wall speedup vs same M4 mode | — | — | **32.15×** | **34.56×** |

Both modes cleared 850 ms GPU P50. Burst also cleared 700 ms. Burst sped up M6 decode by 1.790× and wall time by 1.142×. [M4](M4_VERIFICATION.md) used native Debug on the same GPU. M6 uses Release, so these ratios include the build change. The older report has no matching CUDA-event total. The legacy `exec_ms` host interval includes waiting for egress and overlaps the last decode work. It is excluded from the stage sum.

The test checked the entire 48-byte ActionPacket after normalizing transaction and receipt IDs, plus identical wire text and token IDs. The two initial calls used transaction/receipt IDs 2/1 and 3/2. Each subsequent call receives fresh IDs. Final tape position was 937. The first burst accepted eight of eight candidates.

```text
dx=10 dy=-1 wheel=0 motor_class=0 token_begin=923 token_count=14 flags=0 reserved=0
tokens=[248077,16,15,471,16,220,15,248079,248079,248079,248079,248079,248079,248078]
```

Project-owned peak device memory was **12,885,380,832 bytes** under a 14,600,164,352-byte plan with 262,144 tape slots. The linker wrappers track project allocations, excluding the CUDA context and private driver memory. Runtime/driver audit calls during the measured steps, project allocation/free calls after SEAL, free-memory drift and owned bytes after teardown were all zero. This GPU audit does not measure CPU heap activity.

### Scope

[Roadmap §3.1](ROADMAP.md) reports vLLM 0.35.0 at 3,186 ms step P50 over 66 OSWorld steps with five-frame recomputation, encoded inputs and VM actuation. Product-923 reuses one recorded frame with mock execution and resets context each step. The separate five-frame vision benchmark repeats the encoder and merger on resident patches. Neither establishes a same-workload speedup over vLLM, persistent multi-step inference performance or OSWorld success.

## Numerical verification

The independent 32-layer BF16-cache O4 check used a 10-token prefill and four teacher-forced decode steps. The existing bounds remained max absolute error divided by R ≤ 0.08, relative L2 ≤ 0.03 and cosine ≥ 0.999. All five passed with zero forward allocations. The errors differ from the historical M2 measurements.

| O4 | Max absolute / R | Relative L2 | Cosine |
|---|---:|---:|---:|
| Prefill | 0.020209581 | 0.016952244 | 0.999856703 |
| Decode 0 | 0.007407407 | 0.014909310 | 0.999888850 |
| Decode 1 | 0.004310345 | 0.014881369 | 0.999892109 |
| Decode 2 | 0.003984064 | 0.013445826 | 0.999912370 |
| Decode 3 | 0.005868545 | 0.015070796 | 0.999887653 |

O1 passed all 35 projection cases with exact dequantization and graph replay. O2 passed all seven vision cases with exact positions. O3 exercised FP8 tape addressing through 256K. O5 passed 44 distinct length/acceptance combinations, 63 bucket cases and 252 host/device checks. O6 matched all output and control bytes over 50 graph steps in six buckets and 20/20 pipeline frames. Graph coverage is limited to the tested operations. The 10,000-step recorded replay exercises the control plane.

## Integrated benchmark results

These are measurements from the same Release CTest run. Standalone timings are not additive estimates of Session time. For example, the default 1,024-row trunk uses buckets 16, 32, 64, 128, 256, 512 and 1,024, so the Session computes 1,024 independent GEMM rows for 923 inputs. The projection microbenchmark uses exactly 923.

| Benchmark | Statistic | ms |
|---|---|---:|
| 168 projections, M=1, cold weight pool | P50 | 9.456000 |
| 168 projections, M=8 | P50 | 17.901537 |
| 168 projections, M=923 | P50 | 275.593567 |
| 24 GDN layers with prior state, T=1 / 8 / 923 | Mean | 0.6709 / 2.4337 / 36.9208 |
| 8 FP8 GQA layers, T=923 / 5,563, no past | Mean | 4.2092 / 100.6258 |
| 8 FP8 GQA layers, one query at context 923 | Mean | 0.2425 |
| ViT and merger, one / five frames | P50 | 158.553467 / 792.739319 |

## Build and test record

**34/34 passed in 265.24 s** on native-perf, including all 31 prior tests and the three M6 benchmarks. No acceptance thresholds were relaxed. All three clean builds reported zero warnings and zero errors. The initial Release build exposed three counters used only in debug assertions in the delta code. They are now marked `[[maybe_unused]]`. CMake verified the runtime DAG and source ownership.

| Preset | Configuration | Verification |
|---|---|---|
| native-perf | Release, native, offline ON | Clean build and full CTest |
| native | Debug, native, offline ON | Clean build |
| portable-multiarch | Release, 80/89/90/100/120, offline OFF | Clean build only |

All presets use phase 4 and GCC 15.3.1. Native-perf uses neither CUDA device debugging nor fast math. Only SM 120 was executed. The portable preset omits checkpoint-dependent offline targets.
