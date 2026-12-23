"""M0 O0 acceptance gates against the REAL OpenSkydive checkpoint, CPU only."""
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys

import numpy as np
import tempfile
import unittest
import torch
from safetensors import safe_open

# The pytest console launcher need not place the workspace root on sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge import DEFAULT_MODEL
from forge.binary import HEADER, read_image, write_image
from forge.emit.bundle import (MANIFEST_MAGIC, WEIGHTS_MAGIC, emit_bundle, read_manifest,
                               read_weights, validate_bundle)
from forge.inspect.model_catalog import MIB, ModelCatalog, PREFIX
from forge.pack.lexicon import (MAGIC as LEXICON_MAGIC, PROTOCOL_CORPUS, SPECIAL_TOKENS,
                                build_lexicon, read_lexicon, write_lexicon)
from forge.pack.nvfp4 import (E2M1, NVFP4Matrix, e4m3_decode, pack_nibbles, read_nvfp4,
                              unpack_nibbles)
from forge.plan.memory_colorer import (MAGIC as MEMORY_MAGIC, DeviceSpec, ResidencyPolicy,
                                       color_workspace, overlap, read_memory, solve_memory, write_memory)

PYTHON = '/home/dry/.venvs/tokenophobia-vllm/bin/python'
ROOT = Path(__file__).resolve().parents[1]


def load_catalog():
    assert Path(DEFAULT_MODEL).is_dir(), 'M0 gate requires the real checkpoint; never skip it'
    torch.set_num_threads(2)
    return ModelCatalog(DEFAULT_MODEL)


def check_full_model_catalog(case, catalog):
    summary = catalog.summary()
    assert summary['tensor_count'] == 1096
    assert summary['unrecognized_count'] == 0
    assert summary['nvfp4_matrix_count'] == 168
    assert summary['total_bytes'] == 9558604928
    assert sum(g['tensor_count'] for g in summary['subsystems'].values()) == 1096
    assert sum(g['nvfp4_matrices'] for g in summary['subsystems'].values()) == 168
    c = summary['contracts']
    assert (c['decoder_layers'], c['gdn_layers'], c['full_attention_layers'], c['vit_blocks']) == (32, 24, 8, 27)
    assert c['q_rows'] == 8192 and c['gate_layout'] == 'PER_HEAD_Q256_GATE256'
    assert c['qkv_rows'] == c['conv_channels'] == 8192
    assert c['mrope_section'] == [11, 11, 10] and c['partial_rotary_factor'] == .25
    assert [c['rope_axis_map'].count(i) for i in range(3)] == [11, 11, 10]
    assert c['rope_axis_map'][:6] == [0, 1, 2, 0, 1, 2]
    assert len(c['inv_freq']) == 32 and c['inv_freq'][0] == 1
    assert len(c['shared_scale_2']) == 56
    assert len(c['norms']) == 160  # 81 trunk/QK, 24 gated, 55 visual
    for name, norm in c['norms'].items():
        assert norm['accum_dtype'] == 'FP32'
        assert norm['weight_offset'] == (0 if name.startswith('model.visual.') or '.linear_attn.norm.' in name else 1)
    for i in range(32):
        p = PREFIX + f'layers.{i}.'
        if i % 4 == 3:
            assert catalog.tensors[p + 'self_attn.k_proj.weight'].shape == (1024, 4096)
            assert catalog.tensors[p + 'self_attn.v_proj.weight'].shape == (1024, 4096)
            assert catalog.tensors[p + 'self_attn.o_proj.weight'].shape == (4096, 4096)
        else:
            assert catalog.tensors[p + 'linear_attn.conv1d.weight'].shape == (8192, 1, 4)
    print('\nWEIGHT MAP (exact checkpoint payload)')
    for subsystem, group in summary['subsystems'].items():
        print(f"  {subsystem:26} {group['bytes']:12d} B {group['MiB']:16.9f} MiB "
              f"tensors={group['tensor_count']:3d} NVFP4={group['nvfp4_matrices']:3d}")
    print(f"  TOTAL {summary['total_bytes']} B = {summary['total_MiB']:.12f} MiB")


def check_nvfp4_exhaustive_codebooks(case):
    raw = np.arange(256, dtype=np.uint8).reshape(1, 256)
    nibbles = unpack_nibbles(raw)
    np.testing.assert_array_equal(nibbles[0, 0::2], raw[0] % 16)
    np.testing.assert_array_equal(nibbles[0, 1::2], raw[0] // 16)
    assert pack_nibbles(nibbles).tobytes() == raw.tobytes()
    assert E2M1.view(np.uint32)[8] == 0x80000000  # preserve negative zero
    torch_scale = torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn).float().numpy()
    np.testing.assert_array_equal(e4m3_decode(raw).view(np.uint32)[np.isfinite(torch_scale)],
                                  torch_scale.view(np.uint32)[np.isfinite(torch_scale)])
    assert np.array_equal(np.isnan(e4m3_decode(raw)), np.isnan(torch_scale))
    for invalid in (np.array([16, 0]), np.array([-1, 0]), np.array([0]), np.array([0., 1.])):
        with case.assertRaises(ValueError):
            pack_nibbles(invalid)
    # Distinct neighboring scales and non-unit shared scalar lock k=15 -> k=16.
    matrix = NVFP4Matrix(np.full((1, 16), 0x22, np.uint8),
                         np.array([[0x38, 0x40]], np.uint8), np.array([.25], '<f4'))
    assert matrix.decode()[0, 15] == .25
    assert matrix.decode()[0, 16] == .5


def check_nvfp4_real_o0_and_reference_decode(case, catalog, projection):
    name = PREFIX + 'layers.0.' + projection
    matrix = read_nvfp4(catalog, name)
    packed = matrix.pack()
    restored = NVFP4Matrix.unpack(packed)
    assert restored.pack() == packed
    for suffix, data in [('.weight', restored.weight_packed), ('.weight_scale', restored.weight_scale),
                         ('.weight_scale_2', restored.weight_scale_2)]:
        assert data.tobytes() == catalog.tensor_bytes(name + suffix)
    # A separate torch reference computes the E2M1 exponent/sign formula instead
    # of using the production codebook or E4M3 software decoder.
    raw = catalog.tensor(name + '.weight')[:3]
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).reshape(3, -1).int()
    exponent, mantissa = (codes >> 1) & 3, codes & 1
    magnitude = torch.where(exponent == 0, mantissa.float() * .5,
                            (1 + mantissa.float() / 2) * torch.exp2(exponent.float() - 1))
    values = torch.where((codes & 8) != 0, -magnitude, magnitude)
    scales = catalog.tensor(name + '.weight_scale')[:3].float().repeat_interleave(16, dim=1)
    reference = values * scales * catalog.tensor(name + '.weight_scale_2')
    actual = restored.decode(0, 3)
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(actual.view(np.uint32), reference.numpy().view(np.uint32))
    assert pack_nibbles(unpack_nibbles(matrix.weight_packed)).tobytes() == matrix.weight_packed.tobytes()
    for damaged in (packed[:8], packed[:-1], packed + b'X'):
        with case.assertRaises(ValueError):
            NVFP4Matrix.unpack(damaged)


def check_compact_lexicon_o0(case, catalog, tmp_path):
    from tokenizers import Tokenizer
    lexicon = build_lexicon(catalog)
    assert lexicon.weight_bytes == 4 * MIB
    assert len(set(lexicon.local_to_global.tolist())) == 512
    assert catalog.tensors['lm_head.weight'].nbytes == 1940 * MIB
    assert catalog.tensors['lm_head.weight'].nbytes // lexicon.weight_bytes == 485
    tokenizer = Tokenizer.from_file(str(catalog.model_dir / 'tokenizer.json'))
    for text in PROTOCOL_CORPUS:
        for token_id in tokenizer.encode(text, add_special_tokens=False).ids:
            assert lexicon.global_to_local[token_id] >= 0, text
    for text, global_id in SPECIAL_TOKENS.items():
        assert tokenizer.token_to_id(text) == global_id
        assert lexicon.local_to_global[lexicon.global_to_local[global_id]] == global_id
    source = catalog.tensors['lm_head.weight']
    with safe_open(catalog.model_dir / source.shard, framework='pt', device='cpu') as f:
        # Gather from an mmap-backed BF16 source with an independent extraction path.
        rows = f.get_tensor(source.name).index_select(0, torch.from_numpy(lexicon.local_to_global.astype(np.int64)))
    assert rows.dtype == torch.bfloat16
    assert rows.view(torch.uint16).numpy().tobytes() == lexicon.weights.tobytes()
    path = tmp_path / 'head.tplexicon'
    write_lexicon(path, lexicon)
    restored = read_lexicon(path)
    assert restored.weights.tobytes() == lexicon.weights.tobytes()
    assert restored.local_to_global.tobytes() == lexicon.local_to_global.tobytes()
    assert restored.global_to_local.tobytes() == lexicon.global_to_local.tobytes()
    assert build_lexicon(catalog).local_to_global.tobytes() == lexicon.local_to_global.tobytes()
    print('\nCompactLexiconHead: 1940.0 MiB -> 4.0 MiB, exactly 485x, BF16 O0 bit-exact')


def check_memory_profiles(case, catalog, tmp_path, budget, policy, workspace, nodes):
    plan = solve_memory(catalog, DeviceSpec(vram_bytes=budget * MIB, usable_vram_bytes=budget * MIB))
    plan.validate()
    assert plan.profile.residency == policy
    assert plan.profile.max_tape_len == 262144
    assert plan.profile.workspace_bytes == workspace * MIB
    assert plan.profile.delta_max_nodes == nodes
    assert plan.free_bytes >= plan.required_headroom
    assert all(r.offset % 256 == r.size % 256 == 0 for r in plan.regions)
    for i, r in enumerate(plan.regions):
        for other in plan.regions[i + 1:]:
            assert not overlap(r, other)
    by_name = {r.name: r for r in plan.regions}
    assert by_name['KV_DATA'].size == 4294967296  # cannot fit in uint32
    assert by_name['KV_SCALE'].size == 33554432
    assert by_name['GRAPH_RUNTIME'].offset == plan.arena_bytes
    assert by_name['GRAPH_RUNTIME'].size == 512 * MIB
    w = {r.name: r for r in plan.workspace_regions}
    assert w['WS_VISION'].size == workspace * MIB // 4
    assert w['WS_DEQUANT'].offset == w['WS_MLP'].offset == w['WS_ATTN'].offset == w['WS_GDN'].offset
    assert sum(r.size for r in plan.workspace_regions) == workspace * MIB
    path = tmp_path / 'plan.tpmemory'
    write_memory(path, plan, tmp_path / 'plan.json')
    assert read_memory(path).summary() == plan.summary()
    assert json.loads((tmp_path / 'plan.json').read_text()) == plan.summary()
    print(f'\nPROFILE {budget} MiB: {policy.name}; tape={plan.profile.max_tape_len}; '
          f'workspace={workspace} MiB; delta_nodes={nodes}; arena={plan.arena_bytes / MIB:.12f} MiB; '
          f'external=512 MiB; total={plan.total_bytes / MIB:.12f} MiB; free={plan.free_bytes / MIB:.12f} MiB')
    print('  ' + ', '.join(f'{r.name}={r.size / MIB:.9f}' for r in plan.regions))


def check_tight_budget_and_memory_rejection(case, catalog, tmp_path):
    plan = solve_memory(catalog, vram_budget=13000 * MIB)
    assert 1 <= plan.profile.max_tape_len < 262144
    plan.validate()
    next_length = plan.profile.max_tape_len + 1
    assert plan.free_bytes - plan.required_headroom < 16512 + 512
    assert solve_memory(catalog, vram_budget=15923 * MIB, max_tape_len=32768).profile.max_tape_len == 32768
    with case.assertRaises(ValueError):
        solve_memory(catalog, vram_budget=1000 * MIB)
    with case.assertRaises(ValueError):
        solve_memory(catalog, vram_budget=15923 * MIB, max_tape_len=262145)
    with case.assertRaises(ValueError):
        solve_memory(catalog, DeviceSpec(1000 * MIB), vram_budget=2000 * MIB)
    # A correctly checksummed but semantically invalid POD descriptor is rejected too.
    path = tmp_path / 'bad.tpmemory'
    write_memory(path, plan)
    payload = bytearray(read_image(path, MEMORY_MAGIC))
    struct.pack_into('<Q', payload, 128 + 32, 256)  # W_BASE must start at offset 0
    write_image(path, MEMORY_MAGIC, payload)
    with case.assertRaisesRegex(ValueError, 'alignment/overlap/gap'):
        read_memory(path)


def cli(*args):
    result = subprocess.run([PYTHON, '-m', 'forge', *map(str, args)], cwd=ROOT,
                            text=True, capture_output=True, timeout=180)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def check_emit_cli_and_bundle_roundtrip(case, catalog, tmp_path):
    p = PREFIX + 'layers.0.linear_attn.in_proj_z'
    names = [p + s for s in ('.weight', '.weight_scale', '.weight_scale_2')]
    result = emit_bundle(DEFAULT_MODEL, tmp_path / 'api', vram_budget=15923 * MIB, weights=names, catalog=catalog)
    manifest = validate_bundle(result['manifest'])
    assert len(manifest['tensors']) == 1096
    assert len(manifest['fingerprint']) == 64 and manifest['fingerprint'] == result['fingerprint']
    assert manifest['metadata']['model'] == catalog.summary()
    weight_path = tmp_path / 'api' / 'model.tpweights'
    weights = read_weights(weight_path)
    assert weights['fingerprint'] == manifest['fingerprint']
    with weight_path.open('rb') as f:
        for record in weights['tensors']:
            f.seek(record['offset'])
            assert record['offset'] % 256 == 0
            assert f.read(record['nbytes']) == catalog.tensor_bytes(record['name'])
    inspect_result = cli('inspect', '--model', DEFAULT_MODEL, '--output', tmp_path / 'inspect.json')
    assert inspect_result == catalog.summary()
    assert json.loads((tmp_path / 'inspect.json').read_text()) == inspect_result
    lex_result = cli('--model', DEFAULT_MODEL, 'pack-lexicon', '--output', tmp_path / 'cli.tplexicon')
    assert lex_result['weight_bytes'] == 4 * MIB
    assert read_lexicon(tmp_path / 'cli.tplexicon').weights.tobytes() == build_lexicon(catalog).weights.tobytes()
    memory_result = cli('plan-memory', '--vram-budget', '24000MiB', '--output', tmp_path / 'cli.tpmemory')
    assert memory_result['profile']['residency'] == 'FullLmHeadResident'
    assert read_memory(tmp_path / 'cli.tpmemory').summary() == memory_result
    cli_result = cli('emit', '--vram-budget', '15923MiB', '--output-dir', tmp_path / 'cli-bundle', '--weights', 'slice')
    assert validate_bundle(cli_result['manifest'])['fingerprint'] == manifest['fingerprint']
    # Every output is deterministic across fresh processes, including content hashes.
    for suffix in ('tpmemory', 'tplexicon', 'tpmanifest', 'tpweights'):
        assert (tmp_path / 'api' / f'model.{suffix}').read_bytes() == (tmp_path / 'cli-bundle' / f'model.{suffix}').read_bytes()
    # Whole-image CRC detects header AND payload corruption and truncated/appended data.
    for suffix, reader in [('tpmemory', read_memory), ('tplexicon', read_lexicon),
                           ('tpmanifest', lambda p: read_manifest(p, verify_artifacts=False)),
                           ('tpweights', read_weights)]:
        original = (tmp_path / 'api' / f'model.{suffix}').read_bytes()
        for offset in (16, 80, len(original) - 1):
            damaged = bytearray(original)
            damaged[offset] ^= 1
            bad = tmp_path / f'bad.{suffix}'
            bad.write_bytes(damaged)
            with case.assertRaises(ValueError):
                reader(bad)
        for truncated in (original[:12], original[:-1], original + b'X'):
            bad.write_bytes(truncated)
            with case.assertRaises(ValueError):
                reader(bad)
    # A valid manifest must also reject a corrupt companion image.
    companion = tmp_path / 'api' / 'model.tplexicon'
    data = bytearray(companion.read_bytes())
    data[-1] ^= 1
    companion.write_bytes(data)
    with case.assertRaisesRegex(ValueError, 'artifact checksum'):
        validate_bundle(result['manifest'])
    print(f"\nBundle fingerprint: {manifest['fingerprint']}; all four CLI commands and corruption gates passed")


def check_pod_cpp20_layout(case, tmp_path):
    compiler = shutil.which('g++') or shutil.which('clang++')
    assert compiler, 'C++20 compiler required for ABI conformance gate'
    source = tmp_path / 'abi.cpp'
    source.write_text(r'''
#include <cstddef>
#include <cstdint>
#include <type_traits>
using u32 = std::uint32_t; using u64 = std::uint64_t;
struct ImageHeader { char magic[8]; u32 version, header_size, flags, crc32;
                     u64 payload_size, file_size; char reserved[24]; };
struct ObjectHeader { char fingerprint[32]; u32 tensors, artifacts, tensor_size, artifact_size;
                      u64 tensor_offset, json_or_data_offset; };
struct Tensor { char name[96]; u32 dtype, rank; u64 offset, bytes; u32 extent[8], shard; char reserved[4]; };
struct Region { char name[32]; u64 offset, size; u32 kind, alignment; char reserved[8]; };
struct Workspace { char name[32]; u64 offset, size; u32 first_use, last_use, color, reserved; };
struct alignas(16) TargetProfile { u64 budget, external, workspace;
    u32 tape_len, nodes, depth, slots, residency, delta, islands, reserved; };
static_assert(sizeof(ImageHeader)==64 && offsetof(ImageHeader,crc32)==20);
static_assert(sizeof(ObjectHeader)==64 && sizeof(Tensor)==160);
static_assert(sizeof(Region)==64 && sizeof(Workspace)==64 && sizeof(TargetProfile)==64);
static_assert(std::is_trivially_copyable_v<ImageHeader> && std::is_standard_layout_v<Tensor>);
int main() {}
''')
    subprocess.run([compiler, '-std=c++20', '-Wall', '-Wextra', '-pedantic', str(source), '-o', str(tmp_path / 'abi')],
                   check=True, capture_output=True, text=True)
    subprocess.run([str(tmp_path / 'abi')], check=True)


class ForgeE2ETest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_catalog()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='tokenophobia-forge-')
        self.addCleanup(self.temporary.cleanup)
        self.tmp_path = Path(self.temporary.name)

    def test_full_model_catalog(self):
        check_full_model_catalog(self, self.catalog)

    def test_nvfp4_exhaustive_codebooks(self):
        check_nvfp4_exhaustive_codebooks(self)

    def test_nvfp4_real_o0_and_reference_decode(self):
        for projection in ('mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj',
                           'linear_attn.in_proj_qkv', 'linear_attn.in_proj_z', 'linear_attn.out_proj'):
            with self.subTest(projection=projection):
                check_nvfp4_real_o0_and_reference_decode(self, self.catalog, projection)

    def test_compact_lexicon_o0(self):
        check_compact_lexicon_o0(self, self.catalog, self.tmp_path)

    def test_memory_profiles(self):
        for budget, policy, workspace, nodes in (
                (15923, ResidencyPolicy.CompactOnly, 2048, 64),
                (24000, ResidencyPolicy.FullLmHeadResident, 3072, 128),
                (80000, ResidencyPolicy.FullLmHeadResident, 4096, 128)):
            with self.subTest(budget_MiB=budget):
                check_memory_profiles(self, self.catalog, self.tmp_path, budget, policy, workspace, nodes)

    def test_tight_budget_and_memory_rejection(self):
        check_tight_budget_and_memory_rejection(self, self.catalog, self.tmp_path)

    def test_emit_cli_and_bundle_roundtrip(self):
        check_emit_cli_and_bundle_roundtrip(self, self.catalog, self.tmp_path)

    def test_pod_cpp20_layout(self):
        check_pod_cpp20_layout(self, self.tmp_path)


if __name__ == '__main__':
    unittest.main()
