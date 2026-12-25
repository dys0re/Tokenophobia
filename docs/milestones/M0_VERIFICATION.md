# M0 Foundation — Gate 0

Verified on 2026-12-24 against the real checkpoint at
`/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4`.
The three implementation tracks were merged into `main`, followed by the
integration changes below. Nothing was pushed.

## Integration decisions

- `TP_BUILD_OFFLINE=ON` builds `tp_fixture` as a pure C++20 static library,
  without CUDA dependencies. CTest generates eight real-checkpoint Oracle
  fixtures on CPU and runs `tp_fixture_e2e`; runtime libraries do not link it.
- Canonical Forge image structs now live in `core/abi/memory.hpp` under
  `tp::abi::offline`. GCC/NVCC ABI checks cover every added field, and Forge's
  Python test compiles those actual shared declarations.
- Forge plans now include eleven arena partitions, a 256-byte control payload,
  and 256-byte guards on both sides of each allocation. The external runtime
  reserve remains outside the arena. Budget selection includes all guards.
  C++ uses exact checkpoint weight counts and the same delta sizing as Forge.
- `tp_arena` directly loads Forge `.tpmemory` and `.tpmanifest` files, checking
  envelopes, CRCs, counts, padding, bounds, shapes, partition sizes, workspace
  lifetimes/aliasing, and memory/manifest linkage. Source tensor records carry
  shard file sizes in POD, keeping JSON out of runtime bounds validation.
- Checkpoint source descriptors and packed-device descriptors remain distinct
  types. The original FNV-based runtime allocation snapshots have distinct
  magic and remain supported; they are not the Forge artifact format.
  Offline `validate_bundle` verifies all companion SHA256 digests. The C++
  loader validates the supplied memory and manifest, not every companion file
  or the opaque descriptive JSON metadata.
- The native preset selects GCC 15 for both C++ and NVCC's host compiler, uses
  `CMAKE_CUDA_ARCHITECTURES=native`, and enables the offline tests. The portable
  preset retains its architecture list and no machine-specific compiler or
  Python path. No GPU identity, fixed SM, or host VRAM capacity was added to
  `core/` or `arena/`; model constants describe checkpoint data only.
- Removed raw Oracle pytest output and replaced stale per-branch verification
  transcripts with this concise integrated record.

## Commands and results

From the repository root:

```sh
cmake --preset native
cmake --build --preset native --clean-first -j 4
ctest --test-dir build/native --output-on-failure
/home/dry/.venvs/tokenophobia-vllm/bin/python -m unittest -v tests/test_forge_e2e.py
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/tmp/tokenophobia-pytest-deps /home/dry/.venvs/tokenophobia-vllm/bin/python -m pytest -v tests/test_oracle_e2e.py
```

Configuration used Ninja, GCC **15.3.1**, CUDA **13.3.73**, and Python **3.11.15**.
Clean native configuration/build: **0 warnings, 0 errors**, no unsupported
compiler override. All commands exited **0**.

| Gate | Result |
|---|---|
| `tp_abi_check` | Passed; host/CUDA ABI sizes, alignments and offsets |
| `tp_device_probe_test` | Passed; live capability probing |
| `tp_arena_smoke` | Passed; GPU allocation, bindings, canaries, SEAL, pinned staging |
| `tp_forge_prepare` | Passed; fresh real-checkpoint bundle, including weight slice and SHA256 validation |
| `tp_oracle_prepare` | Passed; eight fresh CPU golden fixtures |
| `tp_forge_arena_e2e` | Passed; 1,096 tensors, eleven guarded allocations, C++ rebuild equality, linkage and corruption rejection |
| `tp_fixture_e2e` | Passed; eight Python-produced fixtures and C++ corruption checks |
| Full Forge unittest suite | **8 passed**, 64.414 seconds; all subtests included, none skipped |
| Full Oracle pytest suite | **56 passed**, 8.77 seconds; none skipped |

CTest total: **7/7 passed**, **33.97 seconds**. The full production-size plans
are validated on the CPU; the existing arena smoke test performs actual GPU
allocation using an explicitly marked scaled test profile. These checks do not
claim full-model GPU inference.

Additional portable build check (compiler selection supplied at invocation,
not embedded in the portable preset):

```sh
cmake --preset portable-multiarch -DCMAKE_CXX_COMPILER=g++-15 -DCMAKE_CUDA_HOST_COMPILER=g++-15
cmake --build --preset portable-multiarch -j 4
```

Portable configuration/build also exited **0**, with **0 warnings and 0 errors**,
for architectures `80;89;90;100;120`.

Generated test fixtures and build outputs are disposable and removed after
verification. Raw execution logs were kept under `/tmp/tokenophobia-m0-*`,
not committed. Re-running CTest regenerates its inputs automatically.
