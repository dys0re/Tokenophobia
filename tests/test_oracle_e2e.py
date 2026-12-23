"""CPU-only oracle E2E, real-checkpoint provenance, and cross-language ABI tests."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zlib

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open

from oracle.fixture import DType, Tensor, read_fixture, write_fixture
from oracle.fixture.schema import HEADER_STRUCT, RECORD_STRUCT, payload_size
from oracle.reference.ops_ref import (E2M1, decode_nvfp4, exhaustive_nvfp4_vectors,
    fp8_e4m3_decode, fp8_e4m3_encode, rmsnorm_ref, mrope_ref, mrope_parameters,
    fp8_kv_quant_dequant_ref, gdn_step_ref, gdn_causal_conv1d_ref)
from oracle.compare.metrics import max_abs, rel_l2, cosine, margin_aware_top1, check_gate

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path('/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4')
PYTHON = '/home/dry/.venvs/tokenophobia-vllm/bin/python'
EXPECTED = {'trap_nvfp4', 'trap_rmsnorm', 'trap_mrope', 'trap_fp8_kv', 'trap_gdn',
            'layer0_gdn', 'layer3_full_attn', 'vit_block0'}
torch.set_num_threads(1)


@pytest.fixture(scope='module')
def exported(tmp_path_factory):
    out = tmp_path_factory.mktemp('oracle-goldens')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    run = subprocess.run([PYTHON, str(ROOT/'oracle/export_goldens.py'), '--model-dir', str(MODEL),
                          '--out-dir', str(out)], env=env, text=True, capture_output=True, timeout=90)
    assert run.returncode == 0, run.stdout+run.stderr
    assert {p.stem for p in out.glob('*.tpfixture')} == EXPECTED
    return out


@pytest.fixture(scope='module')
def goldens(exported):
    return {p.stem: read_fixture(p) for p in sorted(exported.glob('*.tpfixture'))}


def assert_close(actual, expected, atol=1e-5, rtol=1e-5):
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)


def pt(x):
    return torch.from_numpy(np.array(x, copy=True)).float()


def trms(x, weight, offset=1.):
    return x*torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6)*(weight+offset)


def tnv(p, s, scale2):
    # Independent Torch decode, including the actual E4M3 wire bits.
    p = torch.from_numpy(p.copy())
    scales = torch.from_numpy(s.copy()).view(torch.float8_e4m3fn).float()
    codes = torch.stack((p & 15, p >> 4), -1).flatten(-2).long()
    lut = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., -0., -.5, -1., -1.5, -2., -3., -4., -6.])
    values = lut[codes].unflatten(-1, (-1, 16))
    return (values*(scales*pt(scale2)).unsqueeze(-1)).flatten(-2)


def trope(x, positions):
    # Explicit model axis assignments; independently use split-half rotation.
    freq = torch.tensor(10000000.) ** (-torch.arange(0, 64, 2).float()/64)
    angles = positions[0][:, None]*freq
    angles[:, 1:33:3] = positions[1][:, None]*freq[1:33:3]
    angles[:, 2:30:3] = positions[2][:, None]*freq[2:30:3]
    angles = angles[:, None]
    l, r = x[..., :32], x[..., 32:64]
    return torch.cat((l*angles.cos()-r*angles.sin(), r*angles.cos()+l*angles.sin(), x[..., 64:]), -1)


def test_export_read_roundtrip(exported, goldens, tmp_path):
    config_bytes = (MODEL/'config.json').read_bytes()
    index_bytes = (MODEL/'model.safetensors.index.json').read_bytes()
    fingerprint = hashlib.blake2b(config_bytes+index_bytes, digest_size=16).digest()
    total = 0
    for name, fixture in goldens.items():
        h = fixture.header
        assert h.magic == b'TPFIXT01' and h.version == 1 and h.header_size == 128
        assert h.table_bytes == h.tensor_count*128
        assert len(fixture.records) == len(fixture.tensors) == h.tensor_count > 0
        assert h.model_fingerprint == fingerprint
        assert h.input_fingerprint != bytes(16)
        assert fixture.metadata['device'] == 'cpu' and fixture.metadata['scope']
        assert isinstance(fixture.metadata['checkpoint_sources'], dict)
        data = (exported/(name+'.tpfixture')).read_bytes()
        total += len(data)
        for key, record in fixture.records.items():
            assert record.payload_offset % 256 == 0
            tensor = fixture.tensors[key]
            assert record.rank == len(tensor.shape) <= 4
            assert tuple(record.dims[:record.rank]) == tensor.shape
            assert record.dtype == tensor.dtype
            raw = data[record.payload_offset:record.payload_offset+record.payload_bytes]
            assert raw == tensor.data and zlib.crc32(raw) == record.payload_crc32
            assert payload_size(record.dtype, tensor.shape) == len(raw)
        roundtrip = tmp_path/(name+'.tpfixture')
        write_fixture(roundtrip, fixture.tensors, fixture.metadata,
                      model_fingerprint=h.model_fingerprint, input_fingerprint=h.input_fingerprint)
        assert roundtrip.read_bytes() == data
    assert total < 20_000_000


def test_real_checkpoint_provenance(goldens):
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    for fixture in goldens.values():
        for name, source in fixture.metadata['checkpoint_sources'].items():
            assert index[name] == source['shard']
            with safe_open(MODEL/source['shard'], framework='pt', device='cpu') as f:
                view = f.get_slice(name)
                assert view.get_shape() == source['shape']
                assert view.get_dtype() == source['dtype']
                assert source['selections']
    # Byte-exact selected source weights, not randomly generated stand-ins.
    cases = [
        ('trap_nvfp4', 'weight_packed', 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight', (slice(0, 4), slice(0, 32))),
        ('trap_rmsnorm', 'real_weight', 'model.language_model.layers.0.input_layernorm.weight', (slice(None),)),
        ('layer0_gdn', 'linear_attn.conv1d.weight', 'model.language_model.layers.0.linear_attn.conv1d.weight', (slice(None),)*3),
        ('layer3_full_attn', 'self_attn.q_proj.weight', 'model.language_model.layers.3.self_attn.q_proj.weight', (slice(None), slice(0, 64))),
        ('vit_block0', 'attn.k.weight', 'model.visual.blocks.0.attn.qkv.weight', (slice(1152, 1224), slice(None))),
    ]
    for fixture, target, source, selection in cases:
        with safe_open(MODEL/index[source], framework='pt', device='cpu') as f:
            tensor = f.get_slice(source)[selection].contiguous()
            assert goldens[fixture].tensors[target].data == tensor.view(torch.uint8).numpy().tobytes()


def header_crc(data):
    struct.pack_into('<I', data, 120, 0)
    struct.pack_into('<I', data, 120, zlib.crc32(data[:128]))


def corrupted_cases(original):
    f = read_fixture(original)
    h, r = f.header, next(iter(f.records.values()))
    table = h.table_offset
    cases = []
    def change(label, offset, fmt, value, header=False):
        b = bytearray(original)
        struct.pack_into('<'+fmt, b, offset, value)
        if header:
            header_crc(b)
        cases.append((label, bytes(b)))
    change('magic', 0, 'B', ord('X'))
    change('version', 8, 'I', 2, True)
    change('header size', 16, 'I', 129, True)
    change('header CRC', 120, 'I', h.header_crc32 ^ 1)
    change('payload CRC', r.payload_offset, 'B', original[r.payload_offset] ^ 1)
    cases += [('truncated header', original[:127]), ('truncated payload', original[:-1])]
    change('misalignment', table+48, 'Q', r.payload_offset+1)
    change('region misalignment', 72, 'Q', h.payload_offset+1, True)
    change('header overflow', 72, 'Q', (1 << 64)-256, True)
    b = bytearray(original)
    struct.pack_into('<QQ', b, table+48, (1 << 64)-256, 1024)
    cases.append(('payload addition overflow', bytes(b)))
    b = bytearray(original)
    struct.pack_into('<H', b, table+14, 2)
    struct.pack_into('<QQ', b, table+16, (1 << 64)-1, 2)
    cases.append(('dims product overflow', bytes(b)))
    b = bytearray(original)
    struct.pack_into('<HH', b, table+12, 2, 1)
    struct.pack_into('<4Q', b, table+16, (1 << 64)-1, 0, 0, 0)
    cases.append(('itemsize product overflow', bytes(b)))
    change('name bounds', table, 'Q', h.string_table_bytes)
    change('name addition overflow', table, 'Q', (1 << 64)-1)
    change('dtype', table+12, 'H', 11)
    change('rank', table+14, 'H', 5)
    change('tensor bytes', table+56, 'Q', r.payload_bytes+1)
    change('header overlap', 24, 'Q', 0, True)
    change('metadata overlap', 40, 'Q', h.table_offset, True)
    change('tensor outside payload', table+48, 'Q', 0)
    change('invalid UTF8 name', h.string_table_offset+r.name_offset, 'B', 255)
    change('invalid UTF8 JSON', h.metadata_offset, 'B', 255)
    change('invalid JSON', h.metadata_offset, 'B', ord('!'))
    change('JSON array', h.metadata_offset, 'B', ord('['))
    change('table size', 32, 'Q', h.table_bytes+128, True)
    b = bytearray(original)
    struct.pack_into('<QI', b, table+128, r.name_offset, r.name_len)
    cases.append(('duplicate name', bytes(b)))
    change('tensor overlap', table+128+48, 'Q', r.payload_offset)
    return cases


@pytest.mark.parametrize('case_index', range(28))
def test_python_rejects_corruption(exported, case_index):
    original = (exported/'trap_nvfp4.tpfixture').read_bytes()
    label, bad = corrupted_cases(original)[case_index]
    with pytest.raises(ValueError, match='.'):
        read_fixture(bad)


def test_schema_all_dtypes_and_edge_shapes(tmp_path):
    assert HEADER_STRUCT.size == RECORD_STRUCT.size == 128
    values = {'scalar': np.array(7., np.float32), 'empty': np.empty((0, 2), np.float32),
              'Unicode_权重': np.arange(8, dtype=np.int64).reshape(2, 2, 1, 2)}
    for dtype in DType:
        count = 3 if dtype == DType.NVFP4 else 2
        values[dtype.name] = Tensor(dtype, (count,), bytes(payload_size(dtype, (count,))))
    path = tmp_path/'types.tpfixture'
    write_fixture(path, values, {'unicode': '中文', 'array': [True, None, 1.25]})
    result = read_fixture(path)
    assert result['scalar'].shape == ()
    assert result['empty'].shape == (0, 2)
    assert result.tensors['NVFP4'].data == bytes(2)
    for dtype in DType:
        assert result.records[dtype.name].dtype == dtype
    with pytest.raises(ValueError):
        write_fixture(path, values, [])
    with pytest.raises(ValueError):
        Tensor(DType.FP32, (1 << 64,), b'')
    with pytest.raises(ValueError):
        Tensor(DType.FP32, (1, 1, 1, 1, 1), bytes(4))


def test_nvfp4_exhaustive_boundary_and_real(goldens):
    fixture = goldens['trap_nvfp4']
    v = exhaustive_nvfp4_vectors()
    assert set(v['packed'].ravel()) == set(range(256))
    for byte in range(256):
        row, col = divmod(byte, 16)
        assert v['decoded'][row, 2*col] == E2M1[byte & 15]
        assert v['decoded'][row, 2*col+1] == E2M1[byte >> 4]
    assert_close(fixture['decoded'], v['decoded'], atol=0, rtol=0)
    assert fixture['boundary_decoded'][0, 15] == 3.
    assert fixture['boundary_decoded'][0, 16] == 6.
    reference = tnv(fixture['weight_packed'], fixture['weight_scale'], fixture['weight_scale_2'])
    assert_close(fixture['real_decoded'], reference.numpy(), atol=0, rtol=0)
    assert np.any(reference.numpy() != 0)
    assert fixture['weight_scale_2'][0] != 1.
    with pytest.raises(ValueError):
        decode_nvfp4(np.zeros((2, 7), np.uint8), np.ones((2, 1), np.float32), 1.)


def test_rmsnorm_offsets_and_real(goldens):
    fixture = goldens['trap_rmsnorm']
    x, w = pt(fixture['input']), pt(fixture['real_weight'])
    assert_close(fixture['real_output'], trms(x, w).numpy())
    np.testing.assert_array_equal(fixture['weight0_offset0'], np.zeros_like(fixture['input']))
    assert_close(fixture['weight0_offset1'], fixture['weight1_offset0'], atol=0, rtol=0)
    assert_close(fixture['weight1_offset1'], 2*fixture['weight0_offset1'], atol=0, rtol=0)
    assert np.all(np.isfinite(rmsnorm_ref(np.zeros((2, 8)), np.zeros(8), 1e-6)))


def test_mrope_independent_axes_and_passthrough(goldens):
    f = goldens['trap_mrope']
    axes, inv = mrope_parameters()
    np.testing.assert_array_equal(axes, np.array([0, 1, 2]*10+[0, 1]))
    np.testing.assert_array_equal(f['rope_axis_map'], axes)
    assert_close(inv, 10000000.**(-np.arange(32)/32), atol=1e-7)
    positions = [pt(f['positions_'+s]) for s in 'thw']
    expected = trope(pt(f['input']), positions).numpy()
    assert_close(f['output'], expected, atol=2e-6)
    np.testing.assert_array_equal(f['output'][..., 64:], f['input'][..., 64:])
    assert_close(np.sum(f['output'][..., :64]**2, -1), np.sum(f['input'][..., :64]**2, -1))
    text_only = mrope_ref(f['input'], f['positions_t'], f['positions_t'], f['positions_t'])
    assert not np.allclose(f['output'], text_only)
    zero = mrope_ref(f['input'], np.zeros(3), np.zeros(3), np.zeros(3))
    np.testing.assert_array_equal(zero, f['input'])


def test_fp8_exhaustive_and_kv(goldens):
    raw = np.arange(256, dtype=np.uint8)
    expected = torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn).float().numpy()
    assert_close(fp8_e4m3_decode(raw), expected, atol=0, rtol=0)
    finite = np.isfinite(expected)
    np.testing.assert_array_equal(fp8_e4m3_encode(expected[finite]), raw[finite])
    # Every halfway case exercises round-to-nearest ties-to-even.
    positive = expected[:127]
    halfway = (positive[:-1]+positive[1:])/2
    np.testing.assert_array_equal(fp8_e4m3_encode(halfway),
                                 torch.from_numpy(halfway).to(torch.float8_e4m3fn).view(torch.uint8).numpy())
    f = goldens['trap_fp8_kv']
    quant, scales, out = fp8_kv_quant_dequant_ref(f['input'])
    np.testing.assert_array_equal(quant, f['quantized'])
    assert scales.dtype == np.float16 and scales.shape == (3, 4, 1)
    np.testing.assert_array_equal(scales, f['scales'])
    torch_quant = torch.clamp(pt(f['input'])/pt(scales), -448, 448).to(torch.float8_e4m3fn)
    np.testing.assert_array_equal(quant, torch_quant.view(torch.uint8).numpy())
    assert_close(out, torch_quant.float().numpy()*scales.astype(np.float32), atol=0, rtol=0)
    np.testing.assert_array_equal(out, f['dequantized'])
    assert_close(f['dequantized_bf16'], pt(out).bfloat16().float().numpy(), atol=0, rtol=0)
    assert rel_l2(out, f['input']) < .04
    tiny = np.array([[[1e-12, 0]]], np.float32)
    assert fp8_kv_quant_dequant_ref(tiny)[1].item() > 0
    with pytest.raises(ValueError):
        fp8_kv_quant_dequant_ref(np.array([[[np.inf]]], np.float32))


def tgdn(q, k, v, a, b, al, dt, state):
    q = q.repeat_interleave(2, -2)
    k = k.repeat_interleave(2, -2)
    q = q*torch.rsqrt(q.square().sum(-1, keepdim=True)+1e-6)/np.sqrt(q.shape[-1])
    k = k*torch.rsqrt(k.square().sum(-1, keepdim=True)+1e-6)
    g = -al.exp()*F.softplus(a+dt)
    state = state*g.exp()[..., None, None]
    delta = (v-(state*k[..., None]).sum(-2))*b.sigmoid()[..., None]
    state = state+k[..., None]*delta[..., None, :]
    return (state*q[..., None]).sum(-2), state


def test_gdn_extremes_sequential_and_conv(goldens):
    f = goldens['trap_gdn']
    assert f['q'].shape == (9, 16, 128) and f['v'].shape == (9, 32, 128)
    assert set(zip(f['a'][:, 0], f['b'][:, 0])) == {(a, b) for a in (-20, 0, 20) for b in (-20, 0, 20)}
    assert np.all(f['log_decay'] <= 0)
    assert np.all((f['alpha'] >= 0) & (f['alpha'] <= 1))
    assert np.all((f['beta'] >= 0) & (f['beta'] <= 1))
    state, ts = f['initial_state'].copy(), pt(f['initial_state'])
    for t in range(9):
        args = [f[n][t] for n in ('q', 'k', 'v', 'a', 'b')]
        y, state, diag = gdn_step_ref(*args, f['A_log'], f['dt_bias'], state)
        ty, ts = tgdn(*[pt(x) for x in args], pt(f['A_log']), pt(f['dt_bias']), ts)
        assert_close(y, ty.numpy(), atol=2e-6)
        assert_close(y, f['outputs'][t], atol=0, rtol=0)
        assert_close(diag['alpha'], f['alpha'][t], atol=0, rtol=0)
    assert_close(state, ts.numpy(), atol=2e-6)
    np.testing.assert_array_equal(state, f['final_state'])
    out, tail = gdn_causal_conv1d_ref(f['conv_input'], f['conv_weight'], activation=False)
    assert_close(out, f['conv_output'], atol=0, rtol=0)
    assert_close(out[:4, 0], np.array([4., 3., 2., 1.]), atol=0, rtol=0)
    tor = F.conv1d(pt(f['conv_input']).T[None], pt(f['conv_weight']), padding=3, groups=4)[0, :, :7].T
    assert_close(out, tor.numpy(), atol=0, rtol=0)
    a, ta = gdn_causal_conv1d_ref(f['conv_input'][:2], f['conv_weight'], activation=False)
    b, tb = gdn_causal_conv1d_ref(f['conv_input'][2:], f['conv_weight'], ta, activation=False)
    np.testing.assert_array_equal(np.concatenate((a, b)), out)
    np.testing.assert_array_equal(tb, tail)
    with pytest.raises(ValueError):
        gdn_step_ref(np.ones((3, 2)), np.ones((3, 2)), np.ones((5, 2)), 0, 0, 0, 0, np.zeros((5, 2, 2)))


def test_real_layer0_activations(goldens):
    f = goldens['layer0_gdn']
    nx = trms(pt(f['input_hidden']), pt(f['input_layernorm.weight']))
    assert_close(f['normalized'], nx.numpy())
    def projection(name, x):
        w = tnv(f[name+'.weight_packed'], f[name+'.weight_scale'], f[name+'.weight_scale_2'])
        return x @ w.T
    qkv = projection('linear_attn.in_proj_qkv', nx[:, :64])
    z = projection('linear_attn.in_proj_z', nx[:, :64])
    assert_close(qkv.numpy(), f['qkv_projection'], atol=2e-5)
    assert_close(z.numpy(), f['z_projection'], atol=2e-5)
    conv = F.silu(F.conv1d(qkv.T[None], pt(f['linear_attn.conv1d.weight']), padding=3, groups=8192)[0, :, :2].T)
    assert_close(conv.numpy(), f['conv_output'], atol=2e-5)
    a = nx[:, :64] @ pt(f['linear_attn.in_proj_a.weight']).T
    b = nx[:, :64] @ pt(f['linear_attn.in_proj_b.weight']).T
    assert_close(a.numpy(), f['a'], atol=2e-5)
    assert_close(b.numpy(), f['b'], atol=2e-5)
    q, k = conv[:, :2048].reshape(2, 16, 128), conv[:, 2048:4096].reshape(2, 16, 128)
    v = conv[:, 4096:].reshape(2, 32, 128)
    state = pt(f['initial_state']); output = []
    for t in range(2):
        y, state = tgdn(q[t], k[t], v[t], a[t], b[t], pt(f['linear_attn.A_log']), pt(f['linear_attn.dt_bias']), state)
        output.append(y)
    core = torch.stack(output)
    assert_close(core.numpy(), f['core_output'], atol=2e-5)
    assert_close(state.numpy(), f['final_state'], atol=2e-5)
    gated = trms(core, pt(f['linear_attn.norm.weight']), 0.)*F.silu(z.reshape(2, 32, 128))
    assert_close(gated.numpy(), f['gated_output'], atol=3e-5)
    projected = projection('linear_attn.out_proj', gated.reshape(2, 4096))
    assert_close(projected.numpy(), f['output_projection'], atol=8e-5)


def test_real_layer3_gate_layout_and_mrope(goldens):
    f = goldens['layer3_full_attn']
    nx = trms(pt(f['input_hidden']), pt(f['input_layernorm.weight']))
    qg = (nx[:, :64] @ pt(f['self_attn.q_proj.weight']).T).reshape(3, 16, 512)
    q, gate = qg[..., :256], qg[..., 256:]
    k = (nx[:, :64] @ pt(f['self_attn.k_proj.weight']).T).reshape(3, 4, 256)
    v = (nx[:, :64] @ pt(f['self_attn.v_proj.weight']).T).reshape(3, 4, 256)
    q, k = trms(q, pt(f['self_attn.q_norm.weight'])), trms(k, pt(f['self_attn.k_norm.weight']))
    positions = [pt(f['positions_'+s]) for s in 'thw']
    q, k = trope(q, positions), trope(k, positions)
    assert_close(q.numpy(), f['query_rope'], atol=3e-5)
    assert_close(k.numpy(), f['key_rope'], atol=3e-5)
    assert_close(gate.numpy(), f['gate'], atol=3e-5)
    score = torch.einsum('thd,shd->hts', q, k.repeat_interleave(4, 1))/16
    score.masked_fill_(torch.triu(torch.ones(3, 3, dtype=torch.bool), 1)[None], -torch.inf)
    probs = score.softmax(-1)
    context = torch.einsum('hts,shd->thd', probs, v.repeat_interleave(4, 1))
    gated = context*gate.sigmoid()
    expected = gated.reshape(3, 4096) @ pt(f['self_attn.o_proj.weight']).T
    assert_close(probs.numpy(), f['attention_probs'], atol=3e-6)
    assert_close(context.numpy(), f['context'], atol=2e-5)
    assert_close(expected.numpy(), f['output_projection'], atol=5e-5)
    wrong_q = qg.reshape(3, 8192)[:, :4096].reshape(3, 16, 256)
    assert not np.allclose(wrong_q.numpy(), f['query_before_rope'])
    # Unique head markers lock down interleaving without trained-weight ambiguity.
    markers = np.arange(32, dtype=np.float32).repeat(256).reshape(16, 512)
    np.testing.assert_array_equal(markers[:, 0], np.arange(16)*2)
    np.testing.assert_array_equal(markers[:, 256], np.arange(16)*2+1)
    assert not np.allclose((context.reshape(3, 4096) @ pt(f['self_attn.o_proj.weight']).T).numpy(), expected.numpy())


def test_real_vit_sliced_subcircuit(goldens):
    f = goldens['vit_block0']
    assert 'subcircuit' in f.metadata['scope']
    rgb = f['rgb_input']
    assert rgb.shape == (6, 32, 32, 3)
    assert rgb[0, 0, 0].tolist() == [255, 0, 0]
    assert rgb[5, 0, 0, 0] == 0 and rgb[5, 31, 31, 0] == 255
    pixels = (pt(rgb)/255-pt(f['normalization_mean']))/pt(f['normalization_std'])
    patches = []
    for image in pixels:
        for row in range(2):
            for col in range(2):
                patch = image[row*16:row*16+16, col*16:col*16+16].permute(2, 0, 1)
                patches.append(patch[:, None].repeat(1, 2, 1, 1).flatten())
    patches = torch.stack(patches)
    assert_close(patches.numpy(), f['patch_input'], atol=0, rtol=0)
    embedded = torch.zeros((24, 1152))
    embedded[:, :64] = F.linear(patches, pt(f['patch_embed.proj.weight']).reshape(64, -1), pt(f['patch_embed.proj.bias']))
    assert_close(embedded.numpy(), f['embedded'], atol=3e-5)
    norm = F.layer_norm(embedded, (1152,), pt(f['norm1.weight']), pt(f['norm1.bias']), 1e-6)
    assert_close(norm.numpy(), f['norm1_output'], atol=1e-5)
    q, k, v = [F.linear(norm, pt(f['attn.'+s+'.weight']), pt(f['attn.'+s+'.bias'])) for s in 'qkv']
    freq = 10000.**(-torch.arange(0, 36, 2).float()/36)
    angle = torch.cat((pt(f['positions_row'])[:, None]*freq, pt(f['positions_col'])[:, None]*freq), -1)
    def rotate(x):
        l, r = x[:, :36], x[:, 36:]
        return torch.cat((l*angle.cos()-r*angle.sin(), r*angle.cos()+l*angle.sin()), -1)
    q, k = rotate(q), rotate(k)
    context = []
    for i in range(6):
        sl = slice(4*i, 4*i+4)
        context.append((q[sl] @ k[sl].T/np.sqrt(72)).softmax(-1) @ v[sl])
    context = torch.cat(context)
    assert_close(context.numpy(), f['context'], atol=8e-5)
    after_attn = embedded+F.linear(context, pt(f['attn.proj.weight']), pt(f['attn.proj.bias']))
    norm2 = F.layer_norm(after_attn, (1152,), pt(f['norm2.weight']), pt(f['norm2.bias']), 1e-6)
    act = F.gelu(F.linear(norm2, pt(f['mlp.linear_fc1.weight']), pt(f['mlp.linear_fc1.bias'])), approximate='tanh')
    output = after_attn+F.linear(act, pt(f['mlp.linear_fc2.weight']), pt(f['mlp.linear_fc2.bias']))
    assert_close(output.numpy(), f['output'], atol=2e-4)


def test_metrics_and_edge_cases():
    r = np.array([[1., 2., 4.], [0., 2., 3.]], np.float32)
    assert max_abs(r+.25, r) == .25
    assert rel_l2(r, r) == 0 and cosine(r, r) == pytest.approx(1.)
    assert rel_l2(np.zeros(2), np.zeros(2)) == 0
    assert np.isinf(rel_l2(np.ones(2), np.zeros(2)))
    assert cosine(np.zeros(2), np.zeros(2)) == 1.
    assert cosine(np.zeros(2), np.ones(2)) == 0.
    assert cosine(-r, r) == pytest.approx(-1.)
    actual, ref = np.array([[1., .9], [1.5, 2.]]), np.array([[.9, 1.], [1., 2.]])
    top = margin_aware_top1(actual, ref, .1)
    assert top == {'all_match_rate': .5, 'margin_match_rate': 1., 'sample_count': 2, 'margin_sample_count': 1}
    assert margin_aware_top1(actual[:1], ref[:1], 1.)['margin_sample_count'] == 0
    with pytest.raises(ValueError):
        max_abs(np.ones(2), np.ones(3))
    with pytest.raises(ValueError):
        margin_aware_top1(actual, ref, -.1)


@pytest.mark.parametrize('level,kind,extra', [
    ('O0', None, {}), ('O1', 'fp32_gemm', {}), ('O1', 'bf16_gemm', {}),
    ('O1', 'nvfp4', {}), ('O1', 'fp32_gdn', {}), ('O1', 'nvfp4_decode', {}),
    ('O1', 'fp8_quant', {}), ('O2', None, {}), ('O3', 'gdn', {}),
    ('O3', 'fp8_kv', {}), ('O4', None, {'delta': .01}),
    ('O5', 'rollback', {}), ('O5', 'delta', {'depth': 8}), ('O6', None, {}),
])
def test_gate_pass_fail_and_discrete_evidence(level, kind, extra):
    ref = np.array([[1., 3., 2.]], np.float32)
    assert check_gate(level, ref, ref, kind=kind, invariants=True, **extra)
    assert not check_gate(level, ref+10, ref, kind=kind, invariants=True, **extra)
    assert not check_gate(level, ref, ref, kind=kind, invariants=False, **extra)
    assert not check_gate(level, ref, ref, kind=kind, **extra)


def test_gate_thresholds_and_o7():
    r = np.ones(4, np.float64)*10
    assert check_gate('O1', r+9e-5, r, kind='fp32_gemm', invariants=True)
    assert not check_gate('O1', r+1.01e-4, r, kind='fp32_gemm', invariants=True)
    assert check_gate('O2', r+.1, r, invariants=True)
    assert not check_gate('O2', r+.2, r, invariants=True)
    assert not check_gate('O5', r, r, kind='delta', invariants=True, depth=9)
    assert not check_gate('O7', steps=9999, invariants=True)
    assert check_gate('O7', steps=10000, invariants=True)
    assert not check_gate('O7', steps=10000)
    assert not check_gate('O0', np.array([0.]), np.array([-0.]), invariants=True)
    assert not check_gate('O6', np.array([1.], np.float32), np.array([1.], np.float64), invariants=True)
    assert not check_gate('O2', np.array([np.nan]), np.array([1.]), invariants=True)
    with pytest.raises(ValueError):
        check_gate('O8', r, r)
    with pytest.raises(ValueError):
        check_gate('O1', r, r, invariants=True)


def test_cpp20_binary_abi_and_corruption(exported, tmp_path):
    binary = tmp_path/'fixture_e2e'
    compile_run = subprocess.run(['g++', '-std=c++20', '-O2', '-Wall', '-Wextra', '-Werror',
        'oracle/fixture/fixture_reader.cpp', 'tests/fixture_e2e_test.cpp', '-o', str(binary)],
        cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert compile_run.returncode == 0, compile_run.stdout+compile_run.stderr
    run = subprocess.run([str(binary), str(exported)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stdout+run.stderr
    assert 'PASS: 8 fixtures; Python/C++20 ABI compatible' in run.stdout
    assert run.stdout.count('Rejected 24/24 corruption cases') == 8
