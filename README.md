# Tokenophobia

Tokenophobia is a model-specialized C++20/CUDA inference and transaction runtime
for OpenSkydive-9B. It implements a 32-layer hybrid GDN/attention trunk, FP8 KV
tape, vision encoder, compact action readout, and speculative action transactions.
Python handles offline checkpoint preparation, independent test references and
the external OSWorld harness. The inference server runs in C++/CUDA.

The dependency layers run from `core/abi`, host/device utilities and `arena`,
through `cortex/ops`, model kernels, `retina`, and `motor`, to `clock` and the
`engine` composition root. M5 adds a transactional FP32 GDN delta journal,
branch-local KV/convolution overlays, two parameterized local kernel islands,
and DecisionProbe, visual-router and MTP extensions. CMake checks exact module
edges, cycles, source ownership and forbidden includes. MTP has no motor dependency;
test-side composition connects it to readout and grammar.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the design and
[ROADMAP.md](ROADMAP.md) for planned work. Roadmap targets are not benchmark results.

## Build and test

Verified toolchain: Linux, CMake/Ninja, GCC 15.3.1 and CUDA 13.3.73. Native tests
ran on an RTX 5060 Ti (16,311 MiB). The native preset uses GCC 15 and
`$HOME/.venvs/tokenophobia-vllm/bin/python`; override these paths as needed.
Offline tests require PyTorch, NumPy, safetensors, the tokenizer dependencies,
and both real checkpoints; tests do not silently skip missing data.

```sh
cmake --preset native \
  -DTP_MODEL_DIR=/path/to/OpenSkydive-9B-Single256K-NVFP4 \
  -DTP_EXTENSION_MODEL_DIR=/path/to/OpenSkydive-9B-preview \
  -DPython3_EXECUTABLE=/path/to/python
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure

cmake --preset native-perf
cmake --build --preset native-perf --clean-first -j 4
ctest --test-dir build/native-perf --output-on-failure

cmake --preset portable-multiarch
cmake --build --preset portable-multiarch -j 4
```

All three presets select `TP_PHASE=4`. `-DTP_PHASE=0`, `1`, `2`, or `3` retains the
earlier build stages. `native-perf` uses Release and inherits the native offline defaults.
`-DTP_BUILD_OFFLINE=OFF` omits checkpoint fixture tests and
the portable preset defaults to this. Portable targets compile for
`80;89;90;100;120`; this is not execution validation on five GPU generations.
CTest generates fixtures in `build/` and serializes GPU tests with `tp_gpu`.
Some older Python regression tests still use the recorded local checkpoint paths.

## Verified milestones

| Milestone | Verified scope | Original milestone CTests |
|---|---|---:|
| [M0](M0_VERIFICATION.md) | ABI, capability probing, arena/Forge interoperability, Oracle fixtures | 7/7 |
| [M1](M1_VERIFICATION.md) | Portable kernels, attention/GDN references, compact-head comparison | 12/12 |
| [M2](M2_VERIFICATION.md) | 256K tape addressing, full trunk reference, grammar and ActionPacket | 17/17 |
| [M3](M3_VERIFICATION.md) | ViT, frame ring, transactions, recorded desktop closed loop | 22/22 |
| [M4](M4_VERIFICATION.md) | Suffix burst, graph/pipeline checks, 10,000-step control replay | 27/27 |
| [M5](M5_VERIFICATION.md) | Delta ablation, local islands, three extension contracts | 31/31 |
| [M6](M6_VERIFICATION.md) | Production projection, sequence and vision engines, warmed Product-923 | 34/34 |
| [M7](M7_VERIFICATION.md) | Persistent and stateless IPC, real three-task OSWorld evaluation | 2/2 targeted |

## M7 live OSWorld results

On the RTX 5060 Ti, persistent tape finished the three task loops in 156.94 s
and passed two official checks. It repeated clicks through the step limit,
including 21 clicks on the Ubuntu switch. Fair-5 stopped cleanly on Ubuntu
and failed both Chrome tasks. Both modes missed Chrome light mode.

| Backend | Do Not Disturb | Light mode | Password manager | Pass | Steps | Inference (s) | Wall (s) | Step P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tokenophobia persistent | 1 | 0 | 1 | 2/3 | 105 | 90.48677 | 156.94 | 1401.56 |
| Tokenophobia Fair-5 stateless | 1 | 0 | 0 | 1/3 | 88 | 276.59591 | 334.49 | 3786.92 |
| vLLM 0.35.0 | 1 | 1 | 1 | 3/3 | 66 | 171.79766 | 212.27 | 3185.88 |
| SGLang 1.0.1 | 0 | 0 | 1 | 1/3 | 85 | 232.02893 | 283.31 | 3266.33 |

`tp_engine --mode serve-ipc --enable-thought` served both live runs with no
post-action settle sleep. Fair-5 rebuilt up to five JPEG frames per step.
The archived baselines used 45 ms settling and client-side streaming timers.
Tokenophobia inference sums engine vision, prefill and decode. The step
and wall columns include VM interaction. All six live trajectories differed
from vLLM on step 1. See [M7 verification](M7_VERIFICATION.md) for the aligned
actions, timing breakdowns, protocol fixes, evaluator limits and run commands.
Repack older motor lexicons to include space-prefixed protocol keys.

## Product-923 Session latency

On the RTX 5060 Ti, suffix burst went from **22.73 s to 0.658 s** per step.
The largest change was prefill, which fell from 20.88 s to 379.204 ms.
The input was one recorded desktop frame, 880 visual tokens and 43 text
tokens. Both modes emitted the same 14 tokens and ActionPacket payload
(`dx=10, dy=-1, wheel=0`) with zero audited post-SEAL GPU allocations.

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

[M4](M4_VERIFICATION.md) reported individual Debug host timings. [M6](M6_VERIFICATION.md)
reports Release medians from nine warmed runs per mode. The speedups compare
full wall times and include the build change. M6 stage times use CUDA events.
This stateless fixture uses mock actuation. The [vLLM baseline](ROADMAP.md)
uses five-frame recomputation and VM interaction across 66 OSWorld steps,
so a direct speedup against it would mix different workloads.

## Coverage limits

M4 graph coverage is limited to the tested operations. The 10,000-step
recorded replay exercises the control plane.

M5 preserved `core/abi/` and `cortex/trunk/` byte-for-byte from M4. Its delta and
island benchmarks are standalone kernel tests; they are not yet selected by the
production Session. Island A fuses convolution/GDN/norm and does not fuse the
separate delta journal. Router checks use 35 real checkpoint tensors against an
explicit reconstructed contract; equivalence to the unavailable original v62
forward remains unverified. DecisionProbe uses synthetic linear weights, and MTP
uses 15 preserved real tensors. M7 covers only three selected OSWorld tasks.
Physical desktop actuation, full-model P1 speedup and Nsight DRAM reduction
remain unverified.
