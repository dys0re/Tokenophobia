# Tokenophobia

**Tokenophobia** is a clean-room C++20/CUDA transactional neural motor runtime specialized for single-stream Computer-Use Agents (CUA) running **OpenSkydive-9B** (Qwen3.5 Hybrid: 24 Gated DeltaNet layers + 8 Gated Full-Attention layers + 27-layer ViT, NVFP4 weights, 248,320 vocabulary).

Built from scratch (~11.3K LOC C++20/CUDA, zero Python on the serving hot path), Tokenophobia replaces general-purpose batching abstractions with a statically sealed GPU arena, a persistent 256K FP8 KV tape, motor-grammar-guided speculative burst execution, and transactional state control (`Anchor` rollback + `Shadow` pre-commit IPC).

---

## Design Thesis

General-purpose LLM serving engines (vLLM, SGLang) are architected around multi-tenant throughput, dynamic paged KV allocation, and stateless multi-frame prompt recomputation. For a single-stream interactive desktop agent, those abstractions leave massive latency on the table:

1. **Persistent 256K Multimodal Tape vs. Multi-Frame Recomputation**
   Maintains a 262,144-token FP8 KV tape alongside persistent FP32 GDN recurrent states across turns, eliminating sliding-window multi-frame re-prefill while keeping 1.27 GiB free VRAM on a 16 GiB GPU with the full 248K LM head resident.
2. **Zero Post-SEAL GPU Allocation**
   All weights, KV tape, GDN banks, vision buffers, and workspace slots are planned offline/at startup and sealed before step 1. Every GPU CTest runs under `CUDA_MODULE_LOADING=LAZY TP_REQUIRE_M1_AUDIT=1` verifying **0 post-SEAL GPU allocations** and **0 B VRAM drift**.
3. **Motor-Aware Readout & Speculative Burst Decoding**
   Desktop action emission is highly structured (`0 0 0 <sep> ...`, repeated actions, symmetric keydown/keyup). Tokenophobia compacts the 248,320-token LM head to a 132-token motor lexicon (`CompactHead`) during action decoding, performs known-first preverification before any 50 MiB GDN bank copy, drafts multi-token action suffixes deterministically (`BurstVerifier`), and verifies up to `qlen=8` tokens in parallel with split-KV FP8 attention.
4. **First-Class Transactional State & Observability**
   Exposes 3-bank GDN + tape `Anchor` checkpoints/rollbacks, pre-commit `Shadow` IPC execution, and zero-overhead online telemetry (logit margin, entropy, GDN state norms, burst acceptance) to support higher-level agent control and future model–runtime co-design.
5. **Model-Specialized, Hardware-Portable**
   Specialized to the OpenSkydive-9B architecture, never hardcoded to a single GPU SKU. Compiles with **0 NVCC warnings and 0 host warnings** across `CMAKE_CUDA_ARCHITECTURES="80;89;90;100;120"` and uses pre-SEAL startup self-calibration (split-KV thresholds, BF16 GEMM algorithms, NVFP4 dequant overlap) to adapt to the host GPU.

---

## Benchmarks

All live benchmarks ran on a single **NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7, SM120, ~448 GB/s, ~58 TFLOPs sustained BF16, CUDA 13.3)** running the same **OpenSkydive-9B-Single256K-NVFP4** checkpoint against live OSWorld Ubuntu VMs.

### 1. Live OSWorld `test_small` (36 Tasks End-to-End)

| Engine | Tasks | Steps | Mean Infer / Step | Median Infer / Step | Total Inference | Total Wall (incl. VM) | Speedup vs. Engine (Median Infer) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** | 36 | 1,079 | 2,702.5 ms | 2,723.5 ms | 2,915.96 s | 3,700.62 s | 1.00× |
| **SGLang** | 36 | 1,018 | 2,864.8 ms | 2,902.5 ms | 2,916.38 s | 3,622.84 s | 0.94× |
| **Tokenophobia (M8)** | 36 | 1,133 | **976.9 ms** | **930.0 ms** | **1,106.84 s** | **1,930.30 s** | **2.93× vs vLLM / 3.12× vs SGLang** |

### 2. Apples-to-Apples Fixed-Trajectory Progression (M8 → M14 → M15)

On **`multi_apps/2b9493d7`** (deterministic 35-step trajectory, **PASS** across all engines):

| Engine / Milestone | Steps | Decode | Prefill + Vision | Total Inference | Total Wall (incl. VM) | Inference Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** | 35 | 31.82 s | 67.51 s | 99.34 s | 119.53 s | 1.00× |
| **SGLang** | 35 | 36.90 s | 71.01 s | 107.91 s | 127.71 s | 0.92× |
| **Tokenophobia M8** | 35 | 16.51 s | 23.37 s | 39.88 s | 60.33 s | 2.49× vs vLLM |
| **Tokenophobia M14** | 35 | **9.10 s** | **21.41 s** | **30.51 s** | **48.90 s** | **3.26× vs vLLM / 3.54× vs SGLang** |

On **`vs_code/53ad5833`** (9-step trajectory, **PASS** on Tokenophobia):

| Engine / Milestone | Steps | Prefill | Decode | Vision | Total Inference | Total Wall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** | 9 | 14.23 s | 6.17 s | (in prefill) | 20.40 s | 26.05 s |
| **SGLang** | 9 | 15.18 s | 6.92 s | (in prefill) | 22.10 s | 27.82 s |
| **Tokenophobia M14** | 9 | 3.76 s | 2.22 s | 1.42 s | 7.40 s | 12.47 s |
| **Tokenophobia M15** | 9 | **3.65 s** | 2.23 s | 1.42 s | **7.30 s** | 12.76 s |

### 3. Kernel & Subsystem Highlights

- **Single-frame `Product-923` latency**: `22,730.8 ms` (M4 unoptimized) → `657.6 ms` (M6, **34.6×**) → `343.4 ms` 892-token prefill in M15 (**-9.01 ms/step** from Layer 31 last-row specialization alone, +0 MiB VRAM).
- **Known-first + Action-Aware Burst (M14)**: Offline 36-task replay drops foreground decode weight sweeps from **12.18 → 7.76 sweeps/step (-36.3%)**; live `multi_apps` decode drops **-33.6% (-131 ms/step)**.
- **`qlen=8` Split-KV FP8 Attention (M14)**: `342.0 µs → 165.6 µs` (**2.06×**) at 4K context and `1,637.2 µs → 802.3 µs` (**2.04×**) at 16K context, with 0 incremental production VRAM.

---

## Roofline Analysis & Where the Pure-Runtime Ceiling Lies

On RTX 5060 Ti (`~58 TFLOPs` sustained BF16, `~448 GB/s` GDDR7), the current per-step breakdown shows why pure runtime-only optimization is now near the physical hardware ceiling:

- **Prefill (`892 tokens × 32L`) ≈ 343 ms**: `892 × 9B × 2 ≈ 16 TFLOPs` → theoretical BF16 compute floor is **~275 ms** (~80% MFU already achieved; M15.1 self-calibrated NVFP4 dequant double-buffering confirmed SM saturation on 36-SM cards and automatically releases its 104 MiB slot before SEAL).
- **Decode (`~15–18 tokens/step`) ≈ 260 ms**: `7.76` foreground sweeps/step with ~5 GB NVFP4 weights + FP8 tape + GDN state; further compression below ~2–3 sweeps/step requires a learned draft head / MTP.
- **Vision (`27L ViT`, 880 merged tokens) ≈ 50 ms** on cache miss (0 ms on 5-slot cache hit).
- **External VM (`exec + capture`) ≈ 728 ms/step**: >55% of end-to-end wall time is outside the inference engine.

Breaking past this roofline requires **model–runtime–agent co-design** (delta-patch ViT training, action chunking / Decision API, learned motor draft heads, or W4A4/W4A8 calibrated activation quantization). Tokenophobia's extension ABIs (`DecisionProbe`, `MTP`, `Anchor`/`Shadow Tx`, and online telemetry) are already wired to support that next layer.

---

## Architecture

Module dependencies form a strict acyclic graph enforced at CMake configure time by [`cmake/VerifyRuntimeDAG.cmake`](cmake/VerifyRuntimeDAG.cmake) (exact allowed edges, cycle rejection, source ownership, and forbidden includes):

```text
                        ┌────────────────────────────────────┐
                        │  engine (bootstrap, session, IPC)  │
                        └─────────────────┬──────────────────┘
                                          │
              ┌───────────────────────────┼───────────────────────────┐
              ▼                           ▼                           ▼
   ┌───────────────────┐       ┌─────────────────────┐      ┌──────────────────┐
   │  clock (shadow_tx │       │   islands (GDN /    │      │  motor (grammar, │
   │  receipt, sched)  │       │   motor persistent) │      │  burst, readout) │
   └─────────┬─────────┘       └──────────┬──────────┘      └────────┬─────────┘
             │                            │                          │
             └──────────────┬─────────────┴─────────────┬────────────┘
                            ▼                           ▼
                 ┌────────────────────┐      ┌─────────────────────┐
                 │  cortex (32L GDN + │      │  retina (27L ViT,   │
                 │  FullAttn, FP8 KV, │      │  Q15 bicubic, SHM   │
                 │  NVFP4/BF16, MTP)  │      │  ring, merger)      │
                 └─────────┬──────────┘      └──────────┬──────────┘
                           └──────────────┬─────────────┘
                                          ▼
                            ┌───────────────────────────┐
                            │  arena (static residency, │
                            │  SEAL audit, staging)     │
                            └─────────────┬─────────────┘
                                          ▼
                            ┌───────────────────────────┐
                            │  core (ABI, device probe, │
                            │  CUDA primitives/handles) │
                            └───────────────────────────┘

Offline tooling (Python): forge/ (pack, memory colorer, lexicon) · oracle/ (golden fixtures)
```

For full design details, see [`ARCHITECTURE.md`](ARCHITECTURE.md) and [`ROADMAP.md`](ROADMAP.md).

---

## Milestone Progression (M0 → M15)

| Milestone | Scope | Verification |
| :--- | :--- | :--- |
| **M0 – M3** | ABI, static arena + SEAL audit, portable NVFP4/GDN/FullAttn kernels, 256K FP8 KV tape, 32L trunk, 27L ViT, SHM frame ring, shadow transactions | [`M0`](docs/milestones/M0_VERIFICATION.md) · [`M1`](docs/milestones/M1_VERIFICATION.md) · [`M2`](docs/milestones/M2_VERIFICATION.md) · [`M3`](docs/milestones/M3_VERIFICATION.md) |
| **M4 – M5** | Suffix burst verifier, 10K-step control replay, FP32 GDN delta journal, branch-local KV/conv overlays, persistent islands, `DecisionProbe` / `MTP` extension ABIs | [`M4`](docs/milestones/M4_VERIFICATION.md) · [`M5`](docs/milestones/M5_VERIFICATION.md) |
| **M6 – M7** | Production projection/sequence/vision engines (`Product-923` 34.6× speedup), persistent multimodal IPC (`tp_engine --mode serve-ipc`), live OSWorld integration | [`M6`](docs/milestones/M6_VERIFICATION.md) · [`M7`](docs/milestones/M7_VERIFICATION.md) |
| **M8** | Q15 desktop bicubic parity, 5-slot vision cache, partial burst rejection fix, VRAM-adaptive full 248K LM head residency | Live OSWorld `test_small` (36 tasks) |
| **M10** | Online GDN state telemetry, 3-bank `Anchor` rollback/attenuation, pre-commit `Shadow` IPC protocol | `tp_m10_observability_tx_e2e` |
| **M11 – M13** | Batched burst replay, 896-row NVFP4 prefill, grouped FP8 tape attention, residual-RMSNorm/GDN micro-fusion, async session tail overlap | GPU CTest suite + live OSWorld |
| **M14** | Known-first burst preverification, `qlen=8` split-KV FP8 attention with startup 4K calibration, transaction-safe `ActionHistory` & action-aware deterministic drafter | 7/7 GPU CTests (`TP_REQUIRE_M1_AUDIT=1`), -33.6% live decode |
| **M15** | Self-calibrated NVFP4 dequant double-buffering (auto-releases 104 MiB slot if SM-saturated) + Layer 31 last-row prefill specialization | `tp_m15_prefill_e2e`, `tp_m15_seal_e2e`, -9 to -13 ms/step prefill |

*(Note: M9 experimented with the upstream checkpoint's temporal visual router, found it caused live trajectory drift, and was intentionally reverted to preserve dense-880 parity.)*

---

## Build, Test & Run

### Requirements
- Linux, CMake ≥ 3.24, Ninja, GCC 15 (C++20), CUDA Toolkit 13.x (verified on GCC 15.3.1 + CUDA 13.3.73)
- Python 3 (only for offline `forge` lexicon/bundle packing and `oracle` reference fixtures)
- `OpenSkydive-9B-Single256K-NVFP4` checkpoint for runtime execution and offline fixture tests

### Configure & Build

```sh
# Release build for the local GPU (with offline test fixtures)
cmake --preset native-perf \
  -DTP_MODEL_DIR=/path/to/OpenSkydive-9B-Single256K-NVFP4 \
  -DPython3_EXECUTABLE=/path/to/python
cmake --build --preset native-perf -j $(nproc)

# Portable multi-architecture build (SM 80;89;90;100;120, no offline fixtures required)
cmake --preset portable-multiarch
cmake --build --preset portable-multiarch -j $(nproc)
```

### Run Zero-Allocation Audited GPU Tests

```sh
CUDA_MODULE_LOADING=LAZY TP_REQUIRE_M1_AUDIT=1 \
  ctest --test-dir build/native-perf --output-on-failure
```

### Pack Motor Lexicon & Launch IPC Server

```sh
# 1. Pack the compact motor lexicon offline
python -m forge pack-lexicon \
  --model-dir /path/to/OpenSkydive-9B-Single256K-NVFP4 \
  --output motor.tplexicon

# 2. Start the persistent multimodal C++/CUDA IPC server
./build/native-perf/tp_engine \
  --mode serve-ipc \
  --model-dir /path/to/OpenSkydive-9B-Single256K-NVFP4 \
  --lexicon motor.tplexicon \
  --enable-thought
```

---

## Repository Layout

```text
core/        ABI contracts, device capability probing, CUDA numeric/vector primitives
arena/       Static VRAM residency solver, SEAL allocation audit, staging & image loaders
cortex/      32L hybrid trunk (NVFP4/BF16 GEMM, GDN chunkwise scan, 256K FP8 KV tape, MTP, delta journal)
retina/      27L ViT encoder, spatial merger, Q15 bicubic preprocessor, SHM frame ring
motor/       Compact 132-token readout head, motor grammar, known-first burst verifier, DecisionProbe
clock/       Shadow transactions, receipts, reconciler, pipeline scheduler
islands/     Parameterized persistent GDN & motor verification kernel islands
engine/      Composition root, bootstrap/self-calibration, persistent Session, IPC server
forge/       Offline Python tooling: checkpoint inspection, memory coloring, lexicon packing
oracle/      Offline PyTorch/NumPy golden reference exporters and comparison metrics
cmake/       Strict DAG verification (VerifyRuntimeDAG.cmake)
docs/        Milestone verification records (M0–M7)
tests/       C++/CUDA unit, stress, SEAL-audit, and end-to-end tests
```

---

## Scope & Limitations

- **Single-stream specialization**: Designed for low-latency single-agent interactive desktop loops, not multi-tenant continuous batching.
- **Checkpoint contract**: Hard-specialized to the OpenSkydive-9B (Qwen3.5 Hybrid NVFP4) layer layout and motor action grammar.
- **Validation hardware**: `portable-multiarch` compiles cleanly for SM `80;89;90;100;120`, while runtime GPU execution and OSWorld benchmarks were validated on RTX 5060 Ti (SM120).
