#!/usr/bin/env python3
"""Export compact R1/R2 CPU goldens from the actual safetensors checkpoint.

No model construction, CUDA, pickle, or full-matrix dequantization. Text-layer
projections are exact on a sparse full-width input (64 nonzero coordinates).
Decoder output projection exports 32 real rows. ViT is explicitly a sliced
one-head/64-neuron subcircuit, not a full block equivalence claim.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from safetensors import safe_open
from oracle.fixture.io import Tensor, write_fixture
from oracle.fixture.schema import DType
from oracle.reference.ops_ref import (decode_nvfp4, exhaustive_nvfp4_vectors,
    rmsnorm_ref, mrope_ref, mrope_parameters, fp8_kv_quant_dequant_ref,
    gdn_step_ref, gdn_causal_conv1d_ref, sigmoid, silu)

DEFAULT_MODEL = '/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4'


class Checkpoint:
    def __init__(self, path):
        self.path = Path(path)
        self.config_bytes = (self.path/'config.json').read_bytes()
        self.index_bytes = (self.path/'model.safetensors.index.json').read_bytes()
        self.config = json.loads(self.config_bytes)
        self.index = json.loads(self.index_bytes)['weight_map']
        self.sources = {}
        self.handles = {}
        self.fingerprint = hashlib.blake2b(self.config_bytes+self.index_bytes, digest_size=16).digest()

    def get(self, name, slices=None):
        shard = self.index[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(self.path/shard, framework='pt', device='cpu')
        view = self.handles[shard].get_slice(name)
        shape, dtype = view.get_shape(), view.get_dtype()
        if slices is None:
            slices = tuple(slice(None) for _ in shape)
        t = view[slices].contiguous()
        self.sources.setdefault(name, {'shard': shard, 'shape': shape, 'dtype': dtype})
        self.sources[name].setdefault('selections', []).append(
            [[s.start or 0, shape[i] if s.stop is None else s.stop, s.step or 1]
             for i, s in enumerate(slices)])
        return t

    def tensor(self, name, slices=None):
        t = self.get(name, slices)
        dtypes = {torch.bfloat16: DType.BF16, torch.float16: DType.FP16,
                  torch.float32: DType.FP32, torch.float8_e4m3fn: DType.FP8_E4M3,
                  torch.uint8: DType.U8, torch.int32: DType.I32, torch.int64: DType.I64}
        return Tensor(dtypes[t.dtype], tuple(t.shape), t.view(torch.uint8).numpy().tobytes())


def softmax(x):
    x = np.asarray(x, np.float32)
    e = np.exp(x-x.max(axis=-1, keepdims=True))
    return e/e.sum(axis=-1, keepdims=True, dtype=np.float32)


def export(model_dir, out_dir):
    torch.set_num_threads(1)
    ck = Checkpoint(model_dir)
    cfg = ck.config['text_config']
    assert (cfg['hidden_size'], cfg['head_dim'], cfg['linear_num_key_heads'], cfg['linear_num_value_heads']) == (4096, 256, 16, 32)
    assert cfg['rope_parameters']['mrope_section'] == [11, 11, 10]
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261224)
    eps = cfg['rms_norm_eps']
    root0 = 'model.language_model.layers.0.'
    root3 = 'model.language_model.layers.3.'
    emitted = []

    def emit(name, tensors, scope, **extra):
        meta = {'format': 'TPFIXT01', 'reference': 'R1/R2 independent FP32 CPU',
                'model': Path(model_dir).name, 'device': 'cpu', 'scope': scope,
                'model_fingerprint_convention': 'BLAKE2b-128(config.json bytes || index.json bytes)',
                'checkpoint_sources': dict(ck.sources), 'text_config': cfg, **extra}
        # Fingerprint actual synthetic inputs (fall back to all tensors for traps).
        input_items = [(k, v) for k, v in tensors.items() if any(s in k for s in ('input', 'positions', 'initial', 'rgb'))]
        if not input_items:
            input_items = list(tensors.items())
        digest = hashlib.blake2b(digest_size=16)
        for k, v in input_items:
            v = v if isinstance(v, Tensor) else Tensor.from_array(v)
            digest.update(k.encode()); digest.update(v.data)
        write_fixture(out/(name+'.tpfixture'), tensors, meta,
                      model_fingerprint=ck.fingerprint, input_fingerprint=digest.digest())
        emitted.append(out/(name+'.tpfixture'))
        ck.sources = {}

    nvname = root0+'linear_attn.in_proj_qkv.'
    packed = ck.tensor(nvname+'weight', (slice(0, 4), slice(0, 32)))
    scale = ck.tensor(nvname+'weight_scale', (slice(0, 4), slice(0, 4)))
    s2 = ck.tensor(nvname+'weight_scale_2')
    vectors = exhaustive_nvfp4_vectors()
    boundary_packed = np.full((1, 16), 0x22, np.uint8)
    boundary_scale = np.array([[0x38, 0x40]], np.uint8)
    # Verify the checkpoint's declared shared multiplicative scalar.
    z2 = ck.get(root0+'linear_attn.in_proj_z.weight_scale_2').float().numpy()
    assert np.array_equal(s2.numpy(), z2)
    emit('trap_nvfp4', {**vectors, 'boundary_packed': boundary_packed,
         'boundary_scale': boundary_scale, 'boundary_decoded': decode_nvfp4(boundary_packed, boundary_scale, 3.),
         'weight_packed': packed, 'weight_scale': scale, 'weight_scale_2': s2,
         'real_decoded': decode_nvfp4(packed.numpy(), scale.numpy(), s2.numpy())},
         'exhaustive E2M1 codes and checkpoint slice', nibble_order='low_then_high',
         scale_2_convention='multiply', boundary_scale_2=3.,
         convention_source='vllm modelopt.py NVFP4 embedding CPU fallback; raw safetensors group-16 shapes')

    norm = ck.tensor(root0+'input_layernorm.weight')
    x = rng.normal(size=(2, 4096)).astype(np.float32)
    nt = {'input': x, 'real_weight': norm, 'real_output': rmsnorm_ref(x, norm.numpy(), eps)}
    for w in (0, 1):
        for offset in (0, 1):
            nt[f'weight{w}_offset{offset}'] = rmsnorm_ref(x, np.full(4096, w, np.float32), eps, offset)
    emit('trap_rmsnorm', nt, 'backbone 1+w versus gated norm w', eps=eps)

    positions = [np.array([1, 7, 13], np.int32), np.array([2, 11, 17], np.int32), np.array([3, 19, 23], np.int32)]
    rx = rng.normal(size=(3, 2, 256)).astype(np.float32)
    axes, inv = mrope_parameters()
    rope_tensors = {'rope_axis_map': axes, 'inv_freq': inv,
                    **{f'positions_{axis}': p for axis, p in zip('thw', positions)}}
    emit('trap_mrope', {**rope_tensors, 'input': rx, 'output': mrope_ref(rx, *positions)},
         '64 split-half rotary channels, 192 passthrough', rotary_axis_interleaving=True,
         mrope_section=[11, 11, 10], partial_rotary_factor=.25, rope_theta=10000000.)

    kv = rng.normal(size=(3, 4, 256)).astype(np.float32)*np.array([0., .001, 17.], np.float32)[:, None, None]
    raw, scales, decoded = fp8_kv_quant_dequant_ref(kv)
    emit('trap_fp8_kv', {'input': kv, 'quantized': Tensor(DType.FP8_E4M3, raw.shape, raw.tobytes()),
         'scales': scales, 'dequantized': decoded,
         'dequantized_bf16': fp8_kv_quant_dequant_ref(kv, 'bfloat16')[2]},
         'R2 per-token per-head FP16 stored scales', rounding='nearest_even', saturation=448,
         scale_rule='RN_FP16(max_abs/448), minimum 2^-24, zero-head scale 1')

    q = rng.normal(size=(9, 16, 128)).astype(np.float32)
    k = rng.normal(size=q.shape).astype(np.float32)
    v = rng.normal(size=(9, 32, 128)).astype(np.float32)
    aa = np.repeat(np.array([-20., 0., 20.], np.float32), 3)
    bb = np.tile(np.array([-20., 0., 20.], np.float32), 3)
    a, b = np.broadcast_to(aa[:, None], (9, 32)).copy(), np.broadcast_to(bb[:, None], (9, 32)).copy()
    al, dt = np.linspace(-.7, .8, 32, dtype=np.float32), np.linspace(-1., 1., 32, dtype=np.float32)
    initial = rng.normal(0, .01, size=(32, 128, 128)).astype(np.float32)
    state = initial.copy(); outputs, logs, alpha, beta = [], [], [], []
    for t in range(9):
        y, state, diag = gdn_step_ref(q[t], k[t], v[t], a[t], b[t], al, dt, state)
        outputs.append(y); logs.append(diag['log_decay']); alpha.append(diag['alpha']); beta.append(diag['beta'])
    cx = np.zeros((7, 4), np.float32); cx[0, 0] = 1; cx[1, 1] = 2
    cw = np.arange(1, 17, dtype=np.float32).reshape(4, 1, 4)
    cy, tail = gdn_causal_conv1d_ref(cx, cw, activation=False)
    emit('trap_gdn', {'q': q, 'k': k, 'v': v, 'a': a, 'b': b, 'A_log': al, 'dt_bias': dt,
         'initial_state': initial, 'final_state': state, 'outputs': np.stack(outputs),
         'log_decay': np.stack(logs), 'alpha': np.stack(alpha), 'beta': np.stack(beta),
         'conv_input': cx, 'conv_weight': cw, 'conv_output': cy, 'conv_tail': tail},
         '16/16/32 heads, all nine extreme (a,b) pairs, sequential FP32 state',
         conv_activation=False, state_layout='H_v,K,V', qk_l2norm_eps=1e-6)

    # Real GDN: full qkv/z/a/b rows, exact sparse hidden-state projections.
    hidden = np.zeros((2, 4096), np.float32)
    hidden[:, :64] = rng.normal(0, .2, (2, 64))
    g = {'input_hidden': hidden}
    for n in ('input_layernorm.weight', 'post_attention_layernorm.weight', 'linear_attn.norm.weight',
              'linear_attn.A_log', 'linear_attn.dt_bias', 'linear_attn.conv1d.weight'):
        g[n] = ck.tensor(root0+n)
    normalized = rmsnorm_ref(hidden, g['input_layernorm.weight'].numpy(), eps)
    g['normalized'] = normalized

    def nvproj(tensors, root, name, x, rows, columns):
        pre = root+name+'.'
        p = ck.tensor(pre+'weight', (slice(0, rows), slice(0, columns//2)))
        sc = ck.tensor(pre+'weight_scale', (slice(0, rows), slice(0, columns//16)))
        s = ck.tensor(pre+'weight_scale_2')
        tensors[name+'.weight_packed'], tensors[name+'.weight_scale'], tensors[name+'.weight_scale_2'] = p, sc, s
        return x @ decode_nvfp4(p.numpy(), sc.numpy(), s.numpy()).T

    mixed = nvproj(g, root0, 'linear_attn.in_proj_qkv', normalized[:, :64], 8192, 64)
    z = nvproj(g, root0, 'linear_attn.in_proj_z', normalized[:, :64], 4096, 64)
    for name in ('a', 'b'):
        w = ck.tensor(root0+f'linear_attn.in_proj_{name}.weight', (slice(None), slice(0, 64)))
        g[f'linear_attn.in_proj_{name}.weight'] = w
        g[name] = normalized[:, :64] @ w.numpy().T
    convolved, conv_tail = gdn_causal_conv1d_ref(mixed, g['linear_attn.conv1d.weight'].numpy())
    query, key, value = convolved[:, :2048].reshape(2, 16, 128), convolved[:, 2048:4096].reshape(2, 16, 128), convolved[:, 4096:].reshape(2, 32, 128)
    state0 = rng.normal(0, .001, (32, 128, 128)).astype(np.float32)
    state = state0.copy(); outputs = []
    for t in range(2):
        y, state, _ = gdn_step_ref(query[t], key[t], value[t], g['a'][t], g['b'][t],
                                 g['linear_attn.A_log'].numpy(), g['linear_attn.dt_bias'].numpy(), state)
        outputs.append(y)
    core = np.stack(outputs)
    gated = rmsnorm_ref(core, g['linear_attn.norm.weight'].numpy(), eps, 0.)*silu(z.reshape(2, 32, 128))
    projected = nvproj(g, root0, 'linear_attn.out_proj', gated.reshape(2, 4096), 32, 4096)
    g.update(qkv_projection=mixed, z_projection=z, conv_output=convolved, conv_tail=conv_tail,
             initial_state=state0, final_state=state, core_output=core, gated_output=gated,
             output_projection=projected, residual_output=hidden[:, :32]+projected)
    emit('layer0_gdn', g, 'exact full-head GDN attention branch on sparse full-width hidden; output rows [0:32]; MLP excluded',
         sparse_input_columns=[0, 64], qkv_split=[2048, 2048, 4096], output_rows=[0, 32])

    # Real full attention: all 16 Q/Gate heads and four KV heads.
    hidden = np.zeros((3, 4096), np.float32); hidden[:, :64] = rng.normal(0, .2, (3, 64))
    att = {'input_hidden': hidden, **rope_tensors}
    for name in ('input_layernorm.weight', 'post_attention_layernorm.weight', 'self_attn.q_norm.weight', 'self_attn.k_norm.weight'):
        att[name] = ck.tensor(root3+name)
    nx = rmsnorm_ref(hidden, att['input_layernorm.weight'].numpy(), eps)
    projs = {}
    for name in ('q', 'k', 'v'):
        w = ck.tensor(root3+f'self_attn.{name}_proj.weight', (slice(None), slice(0, 64)))
        att[f'self_attn.{name}_proj.weight'] = w
        projs[name] = nx[:, :64] @ w.numpy().T
    qg = projs['q'].reshape(3, 16, 512)
    query, gate = qg[..., :256], qg[..., 256:]
    query = rmsnorm_ref(query, att['self_attn.q_norm.weight'].numpy(), eps)
    key = rmsnorm_ref(projs['k'].reshape(3, 4, 256), att['self_attn.k_norm.weight'].numpy(), eps)
    qr, kr = mrope_ref(query, *positions), mrope_ref(key, *positions)
    value = projs['v'].reshape(3, 4, 256)
    scores = np.einsum('thd,shd->hts', qr, np.repeat(kr, 4, axis=1), dtype=np.float32)/16
    scores = np.where(np.triu(np.ones((3, 3), bool), 1)[None], -np.inf, scores)
    probs = softmax(scores)
    context = np.einsum('hts,shd->thd', probs, np.repeat(value, 4, axis=1), dtype=np.float32)
    gated = context*sigmoid(gate)
    ow = ck.tensor(root3+'self_attn.o_proj.weight', (slice(0, 32), slice(None)))
    projected = gated.reshape(3, 4096) @ ow.numpy().T
    att.update(normalized=nx, q_gate_projection=projs['q'], k_projection=projs['k'], v_projection=projs['v'],
               query_before_rope=query, key_before_rope=key, query_rope=qr, key_rope=kr, gate=gate,
               attention_probs=probs, context=context, gated_context=gated,
               output_projection=projected, residual_output=hidden[:, :32]+projected)
    att['self_attn.o_proj.weight'] = ow
    emit('layer3_full_attn', att, 'exact full-head causal attention branch on sparse hidden; output rows [0:32]; MLP excluded',
         gate_layout='[Q0,G0,Q1,G1,...] each Q/G is 256 channels', gate_placement='W_o(context * sigmoid(gate))',
         sparse_input_columns=[0, 64], output_rows=[0, 32])

    # Real ViT weights: four patches in spatial-merge order, temporal repeat.
    # Keep 64 patch output rows, head 0 (72 channels), 64 MLP neurons.
    yy, xx = np.mgrid[:32, :32]
    rgb = np.zeros((6, 32, 32, 3), np.uint8)
    for channel in range(3):
        rgb[channel, :, :, channel] = 255
    rgb[3] = np.broadcast_to((xx*255//31)[..., None], (32, 32, 3))
    rgb[4] = np.broadcast_to((yy*255//31)[..., None], (32, 32, 3))
    rgb[5] = (((yy//16)*2+xx//16)*85)[..., None]
    mean = np.array([.48145466, .4578275, .40821073], np.float32)
    std = np.array([.26862954, .26130258, .27577711], np.float32)
    pixels = (rgb.astype(np.float32)/255-mean)/std
    patches = []
    for image in pixels:
        for row in range(2):
            for col in range(2):
                patch = image[row*16:(row+1)*16, col*16:(col+1)*16].transpose(2, 0, 1)
                patches.append(np.repeat(patch[:, None], 2, axis=1).reshape(-1))
    patches = np.stack(patches)
    vt = {'rgb_input': rgb, 'patch_input': patches, 'normalization_mean': mean, 'normalization_std': std}
    visual = 'model.visual.'
    pw = ck.get(visual+'patch_embed.proj.weight', (slice(0, 64), slice(None), slice(None), slice(None), slice(None)))
    # Fixture rank limit is four: flatten patch kernel's final three axes.
    vt['patch_embed.proj.weight'] = Tensor(DType.BF16, (64, 3, 512), pw.view(torch.uint8).numpy().tobytes())
    pb = ck.tensor(visual+'patch_embed.proj.bias', (slice(0, 64),))
    vt['patch_embed.proj.bias'] = pb
    embedded = np.zeros((24, 1152), np.float32)
    embedded[:, :64] = patches @ pw.float().numpy().reshape(64, -1).T + pb.numpy()
    block = visual+'blocks.0.'
    for name in ('norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias'):
        vt[name] = ck.tensor(block+name)

    def ln(x, n):
        mu = x.mean(-1, keepdims=True, dtype=np.float32)
        var = ((x-mu)**2).mean(-1, keepdims=True, dtype=np.float32)
        return (x-mu)/np.sqrt(var+np.float32(1e-6))*vt[n+'.weight'].numpy()+vt[n+'.bias'].numpy()

    nx = ln(embedded, 'norm1')
    pieces = []
    for i, name in enumerate(('q', 'k', 'v')):
        sel = (slice(i*1152, i*1152+72), slice(None))
        w = ck.tensor(block+'attn.qkv.weight', sel)
        bias = ck.tensor(block+'attn.qkv.bias', (sel[0],))
        vt[f'attn.{name}.weight'], vt[f'attn.{name}.bias'] = w, bias
        pieces.append(nx @ w.numpy().T + bias.numpy())
    # Axial vision RoPE: 36 pairs; first 18 row frequencies then 18 col.
    rowpos = np.tile([0, 0, 1, 1], 6).astype(np.int32)
    colpos = np.tile([0, 1, 0, 1], 6).astype(np.int32)
    vinv = np.power(np.float32(10000), -np.arange(0, 36, 2, dtype=np.float32)/36)
    angle = np.concatenate((rowpos[:, None]*vinv, colpos[:, None]*vinv), axis=-1)
    def vrotate(x):
        c, s = np.cos(angle), np.sin(angle)
        return np.concatenate((x[:, :36]*c-x[:, 36:]*s, x[:, 36:]*c+x[:, :36]*s), axis=-1)
    vq, vk = vrotate(pieces[0]), vrotate(pieces[1])
    ctx = []
    for image in range(6):
        sl = slice(image*4, image*4+4)
        ctx.append(softmax(vq[sl] @ vk[sl].T/np.float32(np.sqrt(72))) @ pieces[2][sl])
    ctx = np.concatenate(ctx)
    w = ck.tensor(block+'attn.proj.weight', (slice(None), slice(0, 72)))
    bias = ck.tensor(block+'attn.proj.bias')
    vt['attn.proj.weight'], vt['attn.proj.bias'] = w, bias
    after_attn = embedded+ctx @ w.numpy().T+bias.numpy()
    nx2 = ln(after_attn, 'norm2')
    w1 = ck.tensor(block+'mlp.linear_fc1.weight', (slice(0, 64), slice(None)))
    b1 = ck.tensor(block+'mlp.linear_fc1.bias', (slice(0, 64),))
    w2 = ck.tensor(block+'mlp.linear_fc2.weight', (slice(None), slice(0, 64)))
    b2 = ck.tensor(block+'mlp.linear_fc2.bias')
    preact = nx2 @ w1.numpy().T+b1.numpy()
    act = .5*preact*(1+np.tanh(np.float32(np.sqrt(2/np.pi))*(preact+np.float32(.044715)*preact**3)))
    final = after_attn+act @ w2.numpy().T+b2.numpy()
    for name, value in zip(('linear_fc1.weight', 'linear_fc1.bias', 'linear_fc2.weight', 'linear_fc2.bias'), (w1, b1, w2, b2)):
        vt['mlp.'+name] = value
    vt.update(embedded=embedded, norm1_output=nx, norm2_output=nx2, query_rope=vq, key_rope=vk,
              vision_inv_freq=vinv, positions_row=rowpos, positions_col=colpos, context=ctx,
              after_attention=after_attn, mlp_preact=preact, mlp_activation=act, output=final)
    emit('vit_block0', vt, 'explicit reduced ViT block0 subcircuit: patch rows 0:64, head0, MLP neurons 0:64; omitted channels zero',
         vision_config=ck.config['vision_config'], patch_order='image,row,col; [C,T,H,W] with temporal repeat',
         layernorm_eps=1e-6, rgb_cases=['R', 'G', 'B', 'horizontal_gradient', 'vertical_gradient', 'numbered_checkerboard'])
    for path in emitted:
        print(f'{path.name}: {path.stat().st_size} bytes')
    return emitted


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', default=DEFAULT_MODEL)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    export(args.model_dir, args.out_dir)
