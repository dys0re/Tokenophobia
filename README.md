# Tokenophobia

Tokenophobia is a model-specialized C++20/CUDA inference and transaction runtime
for OpenSkydive-9B. It implements a 32-layer hybrid GDN/attention trunk, FP8 KV
tape, vision encoder, compact action readout, and speculative action transactions.
Python is used offline for checkpoint preparation and independent test references.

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

cmake --preset portable-multiarch \
  -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4
```

Both presets select `TP_PHASE=4`. `-DTP_PHASE=0`, `1`, `2`, or `3` retains the
earlier build stages. `-DTP_BUILD_OFFLINE=OFF` omits checkpoint fixture tests;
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

The M5 integration rerun passed all **31 CTests in 506.01 seconds**, with zero
warnings/errors in native and five-architecture builds.

The verification reports contain exact numerical errors, timing tables and coverage
limits. M4 measured approximately 2× decode speedup on one fixture, but only about
1.062× total-step speedup. Its graph test does not capture full-model inference,
and its 10,000-step replay is control-plane stress, not 10,000 inference steps.

M5 preserves `core/abi/` and `cortex/trunk/` byte-for-byte from M4. Its delta and
island benchmarks are standalone kernel tests; they are not yet selected by the
production Session. Island A fuses convolution/GDN/norm and does not fuse the
separate delta journal. Router checks use 35 real checkpoint tensors against an
explicit reconstructed contract; equivalence to the unavailable original v62
forward remains unverified. DecisionProbe uses synthetic linear weights, and MTP
uses 15 preserved real tensors. No OSWorld success rate, physical desktop
actuation, full-model P1 speedup or measured Nsight DRAM reduction is claimed.
