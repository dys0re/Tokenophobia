# Forge offline image ABI — version 1

All integers are **unsigned little-endian fixed-width POD** unless explicitly
marked signed. Python `struct` formats always start with `<`. Offsets and byte
counts are **uint64**, never pointers or `size_t`. Reserved bytes and padding
are zero. No native Python, PyTorch, pickle, STL or CUDA object is serialized.
Dimensions describe checkpoint logical order, independent of device capability.

The canonical C++20 declarations live in `core/abi/memory.hpp`, namespace
`tp::abi::offline`. The Forge suite compiles those actual headers; `tp_abi_check`
compares every field under GCC and NVCC. `tp_arena` reads these images directly:
`deserialize_memory_plan` accepts the Forge envelope, and the
`CheckpointManifest` overload of `deserialize_manifest` validates source tensor
bounds using POD shard sizes, without interpreting JSON at runtime.
`validate_forge_bundle` also checks the manifest/memory CRC and length linkage
and the exact M0 checkpoint tensor/payload totals. Offline `validate_bundle`
verifies **all** companion SHA256 digests and their full contents.

The older runtime `MemoryPlanHeader` / `ManifestHeader` formats are **internal
allocation snapshots**, with different magic and FNV checksums. They are not
Forge artifact declarations. A packed-device `ManifestTensorRecord` refers to
a separate packed weights image; a Forge `SourceTensorRecord` refers to a
checkpoint shard. The types and loader overloads intentionally prevent treating
source offsets as device offsets. Both memory loaders yield the same validated,
guarded `MemoryPlan`; CTest compares every resulting allocation with the C++
builder. Version 1 native C++ decoding requires a little-endian host.

## Shared ImageHeader (64 bytes)

Python: `<8sIIIIQQ24s`. Every artifact starts with this header.

| Offset | Type | Field |
|---:|---|---|
| 0 | char[8] | magic (table below) |
| 8 | uint32 | version = 1 |
| 12 | uint32 | header_size = 64 |
| 16 | uint32 | flags = 0 (unknown flags rejected) |
| 20 | uint32 | crc32 |
| 24 | uint64 | payload_size = file_size - 64 |
| 32 | uint64 | file_size, exact, no trailing bytes |
| 40 | uint8[24] | reserved = 0 |

CRC32 is IEEE/zlib CRC32 over the **entire image**, with bytes 20–23 zeroed.
Thus corruption in both the header and the payload is covered. The CRC field is
written little-endian. Readers reject incorrect magic/version/size/flags,
nonzero reserved bytes, truncation, trailing data and checksum mismatches.
CRC provides corruption detection, not authenticity.

| Extension | Exact 8-byte magic |
|---|---|
| `.tpmemory` | `TPMEMRY\0` |
| `.tplexicon` | `TPLEXIC\0` |
| `.tpmanifest` | `TPMANIF\0` |
| `.tpweights` | `TPWEIGH\0` |

Minimal C++20 envelope (no packing pragmas required):

```cpp
struct ImageHeader {
    char magic[8];
    std::uint32_t version, header_size, flags, crc32;
    std::uint64_t payload_size, file_size;
    std::uint8_t reserved[24];
};
static_assert(sizeof(ImageHeader) == 64);
static_assert(offsetof(ImageHeader, crc32) == 20);
```

## `.tpmemory`

Immediately following the shared header:

1. PlanHeader, 64 bytes, at absolute file offset 64.
2. TargetProfile, 64 bytes, at absolute file offset 128.
3. `region_count` RegionDescriptors, each 64 bytes, at offset 192.
4. `workspace_count` WorkspaceDescriptors, each 64 bytes.

PlanHeader (`<QQQQIIII16s`), offsets relative to its beginning:

| Offset | Type | Field |
|---:|---|---|
| 0 | uint64 | arena_bytes (excludes external reserve) |
| 8 | uint64 | total_bytes (arena + external reserve) |
| 16 | uint64 | required_headroom_bytes |
| 24 | uint64 | free_bytes = budget - total_bytes |
| 32 | uint32 | region_count = 12 |
| 36 | uint32 | workspace_count = 9 |
| 40 | uint32 | region_alignment = 256 |
| 44 | uint32 | flags = 0 |
| 48 | uint8[16] | reserved |

TargetProfile (`<QQQIIIIIIII8s`) matches the architecture's `alignas(16)`
64-byte TargetProfile. Explicitly zero its tail padding when producing images.

| Offset | Type | Field |
|---:|---|---|
| 0 | uint64 | vram_budget_bytes |
| 8 | uint64 | external_reserve |
| 16 | uint64 | workspace_bytes |
| 24 | uint32 | max_tape_len (1–262144) |
| 28 | uint32 | delta_max_nodes |
| 32 | uint32 | delta_max_depth = 8 |
| 36 | uint32 | frame_ring_slots = 4 |
| 40 | uint32 | residency: CompactOnly=1, FullLmHeadResident=2, HotEmbedTiered=3 |
| 44 | uint32 | enable_p1_delta = 1 |
| 48 | uint32 | enable_islands = 0 |
| 52 | uint32 | reserved = 0 |
| 56 | uint8[8] | zero tail padding |

The M0 solver supports policies 1 and 2. It rejects a budget too small to keep
full embeddings and at least one tape token; it does not silently tier embeddings.

RegionDescriptor (`<32sQQII8s`):

| Offset | Type | Field |
|---:|---|---|
| 0 | char[32] | NUL-terminated name, zero-padded |
| 32 | uint64 | offset relative to arena base |
| 40 | uint64 | size (includes 256B allocation padding) |
| 48 | uint32 | kind: 0=arena, 1=external reserve |
| 52 | uint32 | alignment = 256 |
| 56 | uint8[8] | reserved |

Canonical order: `W_BASE`, `W_LEXICON`, `KV_DATA`, `KV_SCALE`,
`FRONTIER_BANKS`, `DELTA_PRIMARY`, `DELTA_AUX`, `FRAME_RING`,
`WORKSPACE_COLORED`, `WEIGHT_LAYOUT_META`, `CONTROL`, `GRAPH_RUNTIME`.
`GRAPH_RUNTIME` is an accounting reservation, **not an allocation inside the
arena**; its offset equals `arena_bytes`. All offsets and sizes are multiples of
256. Each of the 11 arena allocations has a 256-byte guard before and after
its payload. `W_BASE` begins at 256; subsequent payloads begin 512 bytes after
the previous payload ends. `CONTROL` reserves 256 payload bytes. Guard bytes
are included in arena/budget/headroom accounting. `W_BASE` includes `lm_head` only under `FullLmHeadResident`; `W_LEXICON`
always contains the 4 MiB compact head. Map arrays live in layout metadata.

WorkspaceDescriptor (`<32sQQIIII`):

| Offset | Type | Field |
|---:|---|---|
| 0 | char[32] | NUL-terminated name |
| 32 | uint64 | offset relative to WORKSPACE_COLORED |
| 40 | uint64 | size |
| 48 | uint32 | first_use, inclusive |
| 52 | uint32 | last_use, exclusive |
| 56 | uint32 | physical slot/color ID |
| 60 | uint32 | reserved |

Phase intervals are **compute completion events**: vision `[0,1)`, dequant
`[1,2)`, MLP `[2,3)`, attention `[3,4)`, GDN `[4,5)`; GEMM, hidden,
control and guards span `[0,5)`. Runtime must preserve these happens-before
edges in sequential eager execution and captured graphs. Aliasing is legal
only for disjoint half-open lifetimes. The concurrent ingress/egress streams
may not use this workspace. A new schedule requires a newly compiled plan.
The weighted interval colorer assigns fixed slots and validates every pair;
unused reservation space remains available for future verified schedules.

Default sizing depends only on usable capacity: workspace is budget/8 rounded
up to 512 MiB, bounded to [2048,4096] MiB. Delta nodes are 64 for workspace at
2048 MiB, otherwise 128; the primary reservation rounds node payload plus
256B/node metadata up to 16 MiB, and auxiliary reserves 256 KiB/node rounded up
to 16 MiB. External reserve is 512 MiB; required headroom is 9% rounded up to
256B. Full-head residency is chosen only if the requested tape and all reserves
fit; otherwise CompactOnly maximizes tape length using byte-exact bisection.
JSON is an auxiliary human-readable summary, not the binary plan format.

## `.tplexicon`

LexiconHeader (`<IIIIQQQQ16s`), 64 bytes at absolute offset 64:

| Offset | Type | Field |
|---:|---|---|
| 0 | uint32 | row_count = 512 |
| 4 | uint32 | hidden_size = 4096 |
| 8 | uint32 | vocab_size = 248320 |
| 12 | uint32 | weight_dtype = 0 (BF16) |
| 16 | uint64 | local_to_global_offset = 256 |
| 24 | uint64 | global_to_local_offset = 2304 |
| 32 | uint64 | weights_offset = 995584 |
| 40 | uint64 | weights_bytes = 4194304 |
| 48 | uint8[16] | reserved |

All offsets are **absolute file offsets** and 256B aligned. The forward table
is 512 uint32 IDs; the reverse table is 248320 **int32**, with `-1` meaning
absent. Weights are row-major `[512][4096]` raw little-endian BF16 bit patterns,
not IEEE FP16 values. Bytes 128–255 are zero. Total file size is 5,189,888 bytes.
Rows are ordered by ascending global ID. Mandatory native protocol and
contextual BPE tokens are selected by the frozen corpus in `pack/lexicon.py`,
then filled with the smallest unused valid tokenizer IDs up to exactly 512.
M7 adds the case-sensitive OpenSkydive slice keys both standalone and after
a space. Repack older lexicons to include merged mouse and keyboard tokens.

## Shared manifest/weights ObjectHeader

64 bytes at absolute offset 64, Python `<32sIIIIQQ`:

| Offset | Type | Field |
|---:|---|---|
| 0 | uint8[32] | model SHA256 fingerprint |
| 32 | uint32 | tensor_count |
| 36 | uint32 | artifact_count (0 for weights) |
| 40 | uint32 | tensor_descriptor_size = 176 |
| 44 | uint32 | artifact_descriptor_size = 128 (0 for weights) |
| 48 | uint64 | tensor_offset = 256, absolute |
| 56 | uint64 | JSON offset (manifest), weight data offset (weights), absolute |

The fingerprint is SHA256 of `config.json`, `model.safetensors.index.json`,
`tokenizer.json`, then sorted shard filenames and **all their contents**. Each
file contributes uint32 UTF-8 filename length, filename, uint64 file length,
and file bytes. No filesystem timestamps, absolute paths or GPU properties
enter this fingerprint. All artifact bytes are deterministic for the same
model, selected tensor set and profile.

TensorDescriptor (`<96sIIQQ8II4sQ8s`), 176 bytes:

| Offset | Type | Field |
|---:|---|---|
| 0 | char[96] | NUL-terminated checkpoint tensor name |
| 96 | uint32 | dtype (ABI enum widened from uint16 to a POD uint32 field) |
| 100 | uint32 | rank (1–8) |
| 104 | uint64 | absolute byte offset in source shard (manifest) or .tpweights |
| 112 | uint64 | exact payload bytes, excluding allocation padding |
| 120 | uint32[8] | extents; unused dimensions zero |
| 152 | uint32 | shard index in JSON shard list (manifest); zero in weights |
| 156 | uint8[4] | reserved |
| 160 | uint64 | source shard file bytes (manifest); zero in weights |
| 168 | uint8[8] | reserved |

DType IDs match architecture §4.2: BF16=0, FP16=1, FP32=2, FP8_E4M3=3,
NVFP4=4, I32=5, U8=6. Source safetensors `F32` maps to FP32; `F8_E4M3`
maps to FP8_E4M3; packed `weight` bytes map to U8. Logical NVFP4 projection
relationships and format conventions appear in model contract metadata. M0
source descriptors use only BF16, FP32, FP8_E4M3 and U8.

### `.tpmanifest`

Tensor descriptors are sorted by name. Artifact descriptors start at
`align256(tensor_offset + tensor_count * 176)`. JSON begins at
`align256(artifact_offset + artifact_count * 128)`. All intervening padding is
zero. JSON is UTF-8, sorted keys, compact separators, no trailing newline; it
contains the weight map, circuit/norm/rope/quantization contracts, shard names
and shard sizes. The binary header and descriptors provide POD framing;
metadata is explicitly a versioned JSON section, never an in-memory C++ object.

ArtifactDescriptor (`<32s32sQQII40s`), 128 bytes:

| Offset | Type | Field |
|---:|---|---|
| 0 | char[32] | companion basename, no directory components |
| 32 | uint8[32] | SHA256 of the whole companion file, including its CRC |
| 64 | uint64 | companion file size |
| 72 | uint64 | companion payload size |
| 80 | uint32 | companion CRC32 |
| 84 | uint32 | kind: 1=memory, 2=lexicon, 3=weights |
| 88 | uint8[40] | reserved |

Memory and lexicon artifacts are mandatory; weights are optional. No
self-referential manifest hash is stored. Bundle validation checks hashes,
companion headers, binary semantics and the weights' model fingerprint.

### `.tpweights`

After TensorDescriptors, the data section begins at
`align256(256 + tensor_count * 176)`. Each tensor payload begins at the next
256B boundary; padding is zero. Final tensor ends exactly at end-of-file.
Supports arbitrary named slices and the full checkpoint, streaming output,
CRC validation and descriptor reads without materializing all weights in RAM.
This logical order is portable, not an architecture-specific swizzle.

NVFP4 packed `weight` is U8 `[rows, cols/2]`; low nibble is even K and high
nibble odd K. `weight_scale` stores raw E4M3FN `[rows, cols/16]` bytes and
`weight_scale_2` stores one FP32 scalar. Formula:

```
W[row,k] = E2M1(nibble[row,k]) * E4M3FN(scale[row,k/16]) * scale_2[0]
```

The scalar is **multiplied exactly once**, and gate/up and GDN qkv/z pairs
share identical scalar bits. E2M1 magnitudes are `0,.5,1,1.5,2,3,4,6`, with
the sign in bit 3 (including negative zero). E4M3FN has bias 7, subnormal
quantum `2^-9`, finite exponent-15 values through 448 and NaNs at magnitude
bits `0x7f`. No activation quantization is implied by W4A16.

The in-memory reversible NVFP4 matrix codec (`NVFP4Matrix.pack`) is not a
standalone image extension. It consists of `<IIII>` rows, columns,
group_size=16, layout=1 (row-major, low-first), followed by packed bytes,
scale bytes, then 4 scalar bytes. When persisted in a bundle, original tensor
components use the `.tpweights` envelope and descriptors above.

## Usage and gates

```sh
/home/dry/.venvs/tokenophobia-vllm/bin/python -m forge inspect
/home/dry/.venvs/tokenophobia-vllm/bin/python -m forge pack-lexicon --output head.tplexicon
/home/dry/.venvs/tokenophobia-vllm/bin/python -m forge plan-memory --vram-budget 15923MiB --output model.tpmemory
/home/dry/.venvs/tokenophobia-vllm/bin/python -m forge emit --vram-budget 24000MiB --output-dir /tmp/tp-bundle --weights slice
/home/dry/.venvs/tokenophobia-vllm/bin/python -m unittest -v tests/test_forge_e2e.py
```

`--model` is accepted before or after the subcommand. Budgets are integer bytes
or have explicit KiB/MiB/GiB (binary) or KB/MB/GB (decimal) suffixes. Use
`--weights all` for a streamed full bundle; `--weights slice --weight-tensor
NAME` can be repeated to select exact source components. With no explicit
slice list, the CLI emits layer-0 GDN `in_proj_z` and its two scales.

The standard-library unittest gate remains pytest-discoverable and needs no
pytest installation in the model virtualenv. It exercises the full catalog,
all six NVFP4 projection types, all byte/nibble codebooks, compact BF16 rows,
three full-tape profiles, constrained tapes, shared C++20 POD layout,
all CLI commands, deterministic bundle output and corruption rejection.
