# CPU Oracle (M0 Track C)

Export the eight compact fixtures with the existing vLLM environment:

```sh
CUDA_VISIBLE_DEVICES="" /home/dry/.venvs/tokenophobia-vllm/bin/python oracle/export_goldens.py \
  --model-dir /home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4 \
  --out-dir /tmp/tokenophobia-goldens
```

No checkpoint tensor reaches a GPU. Only selected safetensors slices are loaded;
no full model is instantiated. All reference accumulation is FP32. Exported
files total about 14 MB, including nonzero full-size GDN states.

The layer 0 and layer 3 fixtures cover their attention branches on full-width
hidden states with only the first 64 coordinates nonzero. Input normalization
and all Q/K/V/gate heads are retained. The output projection retains real rows
0:32. MLP is excluded. The ViT fixture explicitly covers a reduced block 0
subcircuit: first 64 patch-embedding outputs, head 0 (72 channels), and first
64 MLP neurons; omitted channels are zero. These are early operator/branch
goldens, not full-decoder or full-ViT equivalence claims. Source names, full
checkpoint shapes/dtypes, shard names, and selected coordinates are recorded in
metadata. BF16 and FP8 source bytes are preserved exactly. A five-dimensional
patch kernel is reshaped to `[64,3,512]` to honor the fixture rank limit.

## Wire ABI

Both structs are exactly 128 bytes, without packed-struct compiler extensions.
All integers and numeric payloads are little-endian. Header offsets:

| Offset | Field |
|---:|---|
| 0 | 8-byte magic `TPFIXT01` |
| 8 | version, flags, header_size, tensor_count (four uint32) |
| 24 | table offset/bytes (two uint64) |
| 40 | metadata offset/bytes |
| 56 | string table offset/bytes |
| 72 | payload region offset/bytes |
| 88 | model fingerprint (16 bytes) |
| 104 | input fingerprint (16 bytes) |
| 120 | IEEE CRC32 (uint32; this field zeroed during calculation) |
| 124 | reserved (uint32) |

Tensor record offsets:

| Offset | Field |
|---:|---|
| 0 | name_offset (uint64, relative to string table) |
| 8 | name_len (uint32, UTF-8 byte count) |
| 12 | dtype (uint16), rank (uint16) |
| 16 | dims[4] (uint64; unused dimensions zero) |
| 48 | payload_offset (uint64, absolute, 256-byte aligned) |
| 56 | payload_bytes (uint64) |
| 64 | payload_crc32 (uint32), flags (uint32) |
| 72 | reserved (56 bytes) |

Dtypes 0:6 match architecture §4.2; extensions I64=7, F64=8, U32=9,
U64=10. NVFP4 shape counts logical nibbles, and payload bytes are
`ceil(element_count/2)`. Raw packed checkpoint matrices are exported as U8
with their actual physical shape. Scalars have rank zero and one element;
zero dimensions produce empty payloads. Metadata is a UTF-8 JSON object with
maximum value nesting depth 256 (root depth zero). Readers reject invalid
Unicode, duplicate tensor names, overflow, out-of-bounds or overlapping regions,
misalignment, wrong sizes, and either CRC mismatch. C++ throws
`std::runtime_error` on malformed input. No CUDA or external library is used.

The model fingerprint is BLAKE2b-128 of the exact config bytes followed by the
index bytes: it identifies the checkpoint manifest, rather than hashing all
9 GB of shard contents. The input fingerprint is BLAKE2b-128 of named input
payloads (all tensors for traps without an input field). Per-payload CRC32
checks the bytes of every exported tensor.

## Frozen mathematical conventions

- NVFP4: E2M1 codes `[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6]`,
  adjacent low nibble first, 16 logical values per block, multiplication by
  E4M3 block scale and FP32 `weight_scale_2`. Verified against the installed
  vLLM ModelOpt CPU decode contract and real checkpoint scale shapes/shared
  QKV/Z scale. No hardware-specific scale swizzle is applied.
- Backbone and Q/K RMSNorm use `1+w`; GDN gated RMSNorm uses `w` before SiLU
  gating. Visual block normalization is LayerNorm, epsilon `1e-6`.
- Text Q/Gate rows are interleaved **per head**, 256 Q then 256 gate channels.
  Sigmoid gating precedes the output projection.
- M-RoPE axes interleave `[T,H,W]*10+[T,H]`. The 64 rotary channels rotate as
  two halves of 32 channels; 192 channels pass through. Theta is `10000000`.
- FP8 KV: E4M3FN, RN-even, finite saturation at 448; each token/head uses
  stored RN-FP16 `amax/448` (minimum subnormal `2^-24`; zero heads use 1).
  Normalization uses that stored scale. Optional BF16 output uses RN-even.
- GDN: normalize Q/K with `rsqrt(sum(x*x)+1e-6)`; repeat each of 16 Q/K heads
  onto two consecutive V heads, scale Q by `1/sqrt(128)`, decay state before
  delta prediction/update. State layout is `[32,128,128] = [H_v,K,V]`.
  Causal depthwise convolution weights run oldest to newest, followed by SiLU;
  its persistent tail holds three unactivated inputs. Z/A/B bypass convolution.

`compare.check_gate` requires explicit discrete-invariant evidence, appropriate
operator kinds for O1/O3/O5, depth for Delta, delta for O4, and >=10,000 steps
for O7. Passing these helpers does not itself demonstrate a runtime gate.

## Verification

```sh
CUDA_VISIBLE_DEVICES="" /home/dry/.venvs/tokenophobia-vllm/bin/python -m pytest -v tests/test_oracle_e2e.py
```

This environment lacks pytest in the required venv. Verification used a copy of
the existing host's pure-Python pytest and dependencies under
`/tmp/tokenophobia-pytest-deps` via `PYTHONPATH`, with plugin autoload disabled.
The venv was neither installed into nor modified. Cache/bytecode output was
kept outside the source tree. Integrated Gate 0 commands and results are
in [../M0_VERIFICATION.md](../M0_VERIFICATION.md).

The suite exports the actual checkpoint on CPU, verifies all eight fixtures and
byte-preserving round trips, independently checks math using Torch CPU, and
compiles/runs the standalone C++20 ABI and corruption test with:

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror \
  oracle/fixture/fixture_reader.cpp tests/fixture_e2e_test.cpp -o /tmp/tp_fixture_e2e
/tmp/tp_fixture_e2e /tmp/tokenophobia-goldens
```

With `TP_BUILD_OFFLINE=ON`, CMake builds the pure C++20 `tp_fixture` static
library and registers `tp_fixture_e2e`. CTest automatically generates the eight
real-checkpoint fixtures on CPU through its `oracle_goldens` setup fixture.
The native preset enables this; runtime targets do not link `tp_fixture`.
