# Tokenophobia

**Tokenophobia** is a clean-room C++20/CUDA transactional neural motor runtime specialized for single-stream Computer-Use Agents (CUA) running **OpenSkydive-9B** (Qwen3.5 Hybrid: 24 Gated DeltaNet layers + 8 Gated Full-Attention layers + 27-layer ViT, NVFP4 weights, 248,320 vocabulary).

Built from scratch (~11.3K LOC C++20/CUDA, zero Python on the serving hot path), Tokenophobia replaces general-purpose batching abstractions with a statically sealed GPU arena, a persistent 256K FP8 KV tape, motor-grammar-guided speculative burst execution, and transactional state control (`Anchor` rollback + `Shadow` pre-commit IPC).

---

## Design Thesis

General-purpose LLM serving engines (vLLM, SGLang) are architected around multi-tenant throughput, dynamic paged KV allocation, and stateless multi-frame prompt recomputation. For a single-stream interactive desktop agent, those abstractions leave substantial latency on the table:

1. **Persistent 256K Multimodal Tape & FP32 GDN State**
   Maintains a 262,144-token FP8 KV tape alongside persistent FP32 GDN recurrent states across turns, eliminating sliding-window multi-frame re-prefill while keeping **1.27 GiB free VRAM** on a 16 GiB GPU with the full 248K LM head resident.
2. **Zero Post-SEAL GPU Allocation**
   All weights, KV tape, GDN banks, vision buffers, and workspace slots are planned at startup and sealed before step 1. Every GPU test runs under `CUDA_MODULE_LOADING=LAZY TP_REQUIRE_M1_AUDIT=1` enforcing **0 post-SEAL GPU allocations** and **0 B VRAM drift**.
3. **Motor-Aware Readout & Speculative Burst Execution**
   Desktop action streams are highly structured (zero-motion prefixes, repeated actions, symmetric keydown/keyup). Tokenophobia compacts the 248,320-token LM head to a 132-token motor lexicon (`CompactHead`) during action decoding, runs known-first preverification before any 50 MiB GDN bank copy, drafts multi-token action suffixes deterministically (`BurstVerifier`), and verifies up to `qlen=8` tokens in parallel using split-KV FP8 attention.
4. **Prefill Specialization & Async Tail Overlap**
   Fuses residual-RMSNorm/GDN paths, computes Layer 31 attention/FFN/norm strictly for the final prefill row (while still appending all K/V tokens to the tape), caches recent desktop frame embeddings in a 5-slot vision cache, and overlaps session tail work asynchronously with external VM actuation.
5. **First-Class Transactional State & Observability**
   Exposes 3-bank GDN + tape `Anchor` checkpoints/rollbacks, pre-commit `Shadow` IPC execution, and zero-overhead online telemetry (logit margin, entropy, GDN state norms, burst acceptance) for higher-level agent control.
6. **Model-Specialized, Hardware-Portable**
   Specialized to the OpenSkydive-9B architecture, never hardcoded to a single GPU SKU. Compiles with **0 NVCC warnings and 0 host warnings** across `CMAKE_CUDA_ARCHITECTURES="80;89;90;100;120"` and uses pre-SEAL startup self-calibration (split-KV thresholds, BF16 GEMM algorithms, NVFP4 dequant double-buffering) to adapt to the host GPU.

---

## Benchmarks

All live benchmarks ran on a single **NVIDIA GeForce RTX 5060 Ti (16 GiB GDDR7, SM120, ~448 GB/s, ~58 TFLOPs sustained BF16, CUDA 13.3)** running the same **OpenSkydive-9B-Single256K-NVFP4** checkpoint against live OSWorld Ubuntu VMs.

### 1. Fixed-Trajectory Live OSWorld Comparison

**`multi_apps/2b9493d7`** (deterministic 35-step trajectory, **PASS** on all three engines):

| Engine | Steps | Decode | Prefill + Vision | Total Inference | Total Wall (incl. VM) | Inference Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** | 35 | 31.82 s | 67.51 s | 99.34 s | 119.53 s | 1.00× |
| **SGLang** | 35 | 36.90 s | 71.01 s | 107.91 s | 127.71 s | 0.92× |
| **Tokenophobia** | 35 | **9.10 s** | **21.41 s** | **30.51 s** | **48.90 s** | **3.26× vs vLLM / 3.54× vs SGLang** |

**`vs_code/53ad5833`** (9-step trajectory, **PASS** on Tokenophobia):

| Engine | Steps | Prefill | Decode | Vision | Total Inference | Total Wall (incl. VM) | Inference Speedup |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** | 9 | 14.23 s | 6.17 s | (in prefill) | 20.40 s | 26.05 s | 1.00× |
| **SGLang** | 9 | 15.18 s | 6.92 s | (in prefill) | 22.10 s | 27.82 s | 0.92× |
| **Tokenophobia** | 9 | **3.65 s** | **2.23 s** | **1.42 s** | **7.30 s** | **12.76 s** | **2.79× vs vLLM / 3.03× vs SGLang** |

### 2. Full OSWorld `test_small` Suite (36 Tasks End-to-End)

| Engine | Tasks | Steps | Mean Infer / Step | Median Infer / Step | Total Inference | Total Wall (incl. VM) | Speedup (Median Infer) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **vLLM** | 36 | 1,079 | 2,702.5 ms | 2,723.5 ms | 2,915.96 s | 3,700.62 s | 1.00× |
| **SGLang** | 36 | 1,018 | 2,864.8 ms | 2,902.5 ms | 2,916.38 s | 3,622.84 s | 0.94× |
| **Tokenophobia** | 36 | 1,133 | **976.9 ms** | **930.0 ms** | **1,106.84 s** | **1,930.30 s** | **2.93× vs vLLM / 3.12× vs SGLang** |

*(The 36-task full sweep above was captured prior to the latest burst-decode and Layer 31 prefill optimizations shown in the fixed-trajectory table.)*

### 3. Subsystem Performance Highlights

- **892-token multimodal prefill** (880 visual + 12 text, 32 layers): **343.4 ms** (~80% sustained BF16 MFU; Layer 31 last-row specialization saves ~9–13 ms/step with 0 additional VRAM).
- **Speculative motor burst decoding**: **7.76 foreground weight sweeps/step** across 36-task replay (**-36.3%** sweeps vs. sequential motor readout; **-33.6%** live decode latency).
- **`qlen=8` split-KV FP8 attention**: **165.6 µs @ 4K** (**2.06×** over unsplit) and **802.3 µs @ 16K** (**2.04×** over unsplit) with 0 incremental production VRAM.
- **Startup self-calibration**: Automatically probes split-KV thresholds and NVFP4 dequant double-buffering pre-SEAL; on 36-SM GPUs where cuBLASLt BF16 GEMM already saturates SMs, the secondary 104 MiB dequant slot is released before SEAL.

---

## Roofline Analysis & Co-Design Boundary

On RTX 5060 Ti (`~58 TFLOPs` sustained BF16, `~448 GB/s` GDDR7), the current per-step budget illustrates why pure runtime-only optimization is now near the physical hardware ceiling:

- **Prefill (`892 tokens × 32L`) ≈ 343 ms**: `892 × 9B × 2 ≈ 16 TFLOPs` → theoretical BF16 compute floor is **~275 ms** (~80% MFU).
- **Decode (`~15–18 tokens/step`) ≈ 260 ms**: `7.76` foreground sweeps/step over ~5 GB NVFP4 weights + FP8 tape + GDN state.
- **Vision (`27L ViT`, 880 merged tokens) ≈ 50 ms** on cache miss (0 ms on 5-slot cache hit).
- **External VM (`exec + capture`) ≈ 728 ms/step**: >55% of end-to-end wall time lies outside the inference runtime.

Breaking past this ceiling requires **model–runtime–agent co-design** (incremental delta-patch ViT training, action chunking / Decision API, learned motor draft heads, or calibrated W4A4/W4A8 activation quantization). Tokenophobia's extension ABIs (`DecisionProbe`, `MTP`, `Anchor`/`Shadow Tx`, and online telemetry) are already wired to support that next layer.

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

For deep architectural details, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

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
docs/        Archived engineering verification notes
tests/       C++/CUDA unit, stress, SEAL-audit, and end-to-end tests
```

---

## Scope & Limitations

- **Single-stream specialization**: Designed for low-latency single-agent interactive desktop loops, not multi-tenant continuous batching.
- **Checkpoint contract**: Specialized to the OpenSkydive-9B (Qwen3.5 Hybrid NVFP4) layer layout and motor action grammar.
- **Validation hardware**: `portable-multiarch` compiles cleanly for SM `80;89;90;100;120`; runtime GPU execution and live OSWorld benchmarks were validated on RTX 5060 Ti (SM120).
