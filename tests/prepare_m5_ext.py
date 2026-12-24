#!/usr/bin/env python3
"""Offline M5 extension references; run under flock /tmp/tokenophobia-gpu.lock.

Runtime files are little-endian, dependency-free binary records. Router v1 is an
explicit contract reconstruction, NOT a certified reproduction of the original
v62 forward: SiLU salience/surprise MLPs, gated goal/action query, softplus surprise
scale, selected-token mean -> routed_proj, PyTorch GRUCell (r,z,n). Original
base router forward source is required to certify these choices. The published
OpenSkydive-9B-v0.1-pre-alpha/scripts/train_skydive_fullft_9b_ddp.py wrapper
imports the missing hybrid_retina_router module, consumes previous-frame visual
projections and routed summary, and includes rod/global-token branches. That
wrapper differs from the requested state-only K-global-plus-4 top-K contract. All 35 real tensors are
exported; global/background synthetic-token branches are outside this grid-token
selection contract. MTP is independently evaluated from the real 15 tensors;
Gemma/Qwen3.5 offset norms and embedding-first concatenation follow upstream
vllm/models/qwen3_5/nvidia/mtp.py and fused_pre_fc_norms.py.

Reference format TPM5REF1: u32 count; repeated u32 name_len, name UTF8,
 u32 dtype (0=f32,1=bf16,2=i32,3=u32), u32 rank, u32 dims[rank],
 u64 payload_bytes, payload. Router image TPM5RTR1: u32 count; repeated
 u32 name_len, name, u32 float_count, float32 data (checkpoint insertion order).
"""
import argparse
import json
from pathlib import Path
import struct
import sys
import warnings

warnings.filterwarnings('ignore', message='The pynvml package is deprecated')
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

MODEL = Path('/home/dry/data/models/OpenSkydive-9B-preview')
BF = torch.bfloat16


def write_records(path, tensors):
    with path.open('wb') as f:
        f.write(b'TPM5REF1' + struct.pack('<I', len(tensors)))
        for name, t in tensors.items():
            t = t.detach().cpu().contiguous()
            dtype = {torch.float32: 0, BF: 1, torch.int32: 2, torch.uint32: 3}[t.dtype]
            raw = t.view(torch.uint16).numpy().tobytes() if t.dtype == BF else t.numpy().tobytes()
            encoded = name.encode()
            f.write(struct.pack('<I', len(encoded)) + encoded)
            f.write(struct.pack('<II', dtype, t.ndim))
            f.write(struct.pack('<'+'I'*t.ndim, *t.shape))
            f.write(struct.pack('<Q', len(raw)) + raw)
    print(f'Wrote {path} ({path.stat().st_size} bytes)', flush=True)


def norm(x, w):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True)+1e-6) * (1+w.float())).to(BF)


def decision_reference(output):
    torch.manual_seed(5103)
    dim, m, temp = 12, 4, 1.7
    w = torch.randn(dim, 4096)*.015
    b = torch.linspace(-.5, .6, dim)
    x = torch.randn(m, 4096).to(BF)
    raw = F.linear(x.float(), w, b)
    calibrated = raw/temp
    probs = raw.clone()
    probs[:, :3] = calibrated[:, :3].sigmoid()
    probs[:, 7:] = calibrated[:, 7:].softmax(-1)
    thresholds = torch.tensor([.4, .6, .5])
    flags = ((probs[:, :3] >= thresholds).int() * torch.tensor([1, 2, 4])).sum(-1).int()
    top = probs[:, 7:].topk(2, -1)
    results = torch.cat((top.values[:, :1], (top.values[:, :1]-top.values[:, 1:]), raw[:, 3:7]), -1)
    write_records(output/'m5_decision_ref.bin', {
        'weights': w, 'bias': b, 'hidden': x, 'temperature': torch.tensor([temp]),
        'thresholds': thresholds, 'classes': top.indices[:, 0].int(), 'flags': flags,
        'results': results, 'diagnostics': torch.cat((raw, calibrated, probs), -1)})


def router_reference(model, output):
    ckpt = torch.load(model/'recurrent_router.pt', map_location='cpu', weights_only=True)
    assert ckpt['router_version'] == 'v62_hybrid_retina'
    w = ckpt['state_dict']
    assert len(w) == 35 and all(t.dtype == torch.float32 for t in w.values())
    assert (ckpt['hidden_dim'], ckpt['state_dim']) == (4096, 256)
    assert ckpt['meta']['cursor_anchor_patches'] == 4
    with (output/'m5_router_weights.bin').open('wb') as f:
        f.write(b'TPM5RTR1'+struct.pack('<I', len(w)))
        for name, t in w.items():
            name = name.encode()
            f.write(struct.pack('<I', len(name))+name+struct.pack('<I', t.numel()))
            f.write(t.contiguous().numpy().tobytes())
    torch.manual_seed(5104)
    visual = torch.randn(880, 4096).to(BF)
    goal, action = torch.randn(4096).to(BF), torch.randn(4096).to(BF)
    state = torch.randn(256)*.15
    ln = lambda x, p: F.layer_norm(x.float(), (x.shape[-1],), w[p+'.weight'], w[p+'.bias'], 1e-5)
    linear = lambda x, p: F.linear(x, w[p+'.weight'], w.get(p+'.bias'))
    vp = linear(ln(visual, 'vis_norm'), 'vis_proj')
    context = linear(ln(goal, 'goal_norm'), 'goal_proj') + linear(ln(action, 'act_norm'), 'act_proj')
    query = linear(ln(state, 'state_to_query.0'), 'state_to_query.1') + w['gate_alpha'].sigmoid()*context
    base = linear(F.silu(linear(vp, 'salience_head.0')), 'salience_head.2').flatten()
    trip = torch.cat((linear(vp, 'surprise_in'), linear(query, 'surprise_in').expand(880, -1),
                      linear(context, 'surprise_in').expand(880, -1)), -1)
    surprise = linear(F.silu(linear(trip, 'surprise_mlp.0')), 'surprise_mlp.2').flatten()
    score = base + (vp*query).sum(-1)/16 + F.softplus(w['surprise_scale'])*surprise
    result = {'visual': visual, 'goal': goal, 'action': action, 'state': state, 'scores': score,
              'cursor': torch.tensor([19.25, 10.75]), 'time': torch.tensor([37], dtype=torch.int32)}
    for k in (880, 200, 64):
        indices = torch.arange(880) if k == 880 else torch.argsort(score, descending=True, stable=True)[:k]
        avg = visual[indices].float().mean(0)
        inp = torch.cat((linear(avg, 'routed_proj'), context))
        gi = F.linear(inp, w['gru.weight_ih'], w['gru.bias_ih'])
        gh = F.linear(state, w['gru.weight_hh'], w['gru.bias_hh'])
        ir, iz, inn = gi.chunk(3); hr, hz, hn = gh.chunk(3)
        r, z = (ir+hr).sigmoid(), (iz+hz).sigmoid()
        new = (1-z)*(inn+r*hn).tanh()+z*state
        selected = torch.cat((indices, torch.tensor([419, 420, 459, 460])))
        result[f'indices{k}'] = selected.int()
        result[f'state{k}'] = new
    write_records(output/'m5_router_ref.bin', result)
    print('Router: real 35 tensors; reference implements documented contract reconstruction (original v62 source unavailable).', flush=True)


def mtp_reference(model, output):
    with safe_open(model/'model-mtp-preserved.safetensors', framework='pt', device='cpu') as f:
        w = {n: f.get_tensor(n).cuda() for n in f.keys()}
    assert len(w) == 15 and all(t.dtype == BF for t in w.values())
    config = json.loads((model/'config.json').read_text())['text_config']
    assert config.get('attn_output_gate', True) and config['hidden_size'] == 4096
    for n, t in w.items():
        if 'norm' in n:
            print(f'{n}: mean={t.float().mean().item():.8f}, min={t.min().item():.8f}, max={t.max().item():.8f}; mode=1+weight', flush=True)
    def wt(n): return w['mtp.'+n+'.weight']
    def linear(x, n): return F.linear(x.float(), wt(n).float()).to(BF)
    def rope(x, pos):
        phase = pos * (1e7 ** (-torch.arange(32, device='cuda').float()/32))
        a, b = x[..., :32].float(), x[..., 32:64].float()
        y = x.clone()
        y[..., :32] = (a*phase.cos()-b*phase.sin()).to(BF)
        y[..., 32:64] = (b*phase.cos()+a*phase.sin()).to(BF)
        return y
    torch.manual_seed(5105)
    hidden = torch.randn(4096, device='cuda').to(BF)
    embeds = torch.randn(2, 4096, device='cuda').to(BF)
    tensors = {'hidden': hidden, 'embeddings': embeds, 'positions': torch.tensor([11, 12], dtype=torch.int32)}
    keys, values = [], []
    for step, pos in enumerate((11, 12)):
        x = linear(torch.cat((norm(embeds[step], wt('pre_fc_norm_embedding')), norm(hidden, wt('pre_fc_norm_hidden')))), 'fc')
        nx = norm(x, wt('layers.0.input_layernorm'))
        qg = linear(nx, 'layers.0.self_attn.q_proj').reshape(16, 512)
        q, gate = qg.chunk(2, -1)
        q = rope(norm(q, wt('layers.0.self_attn.q_norm')), pos)
        k = rope(norm(linear(nx, 'layers.0.self_attn.k_proj').reshape(4, 256), wt('layers.0.self_attn.k_norm')), pos)
        v = linear(nx, 'layers.0.self_attn.v_proj').reshape(4, 256)
        keys.append(k); values.append(v)
        kk = torch.stack(keys).repeat_interleave(4, 1).float()
        vv = torch.stack(values).repeat_interleave(4, 1).float()
        probs = torch.einsum('hd,thd->ht', q.float(), kk).div(16).softmax(-1)
        ctx = torch.einsum('ht,thd->hd', probs, vv).to(BF)
        gated = (ctx.float()*gate.float().sigmoid()).to(BF).flatten()
        x = (x.float()+linear(gated, 'layers.0.self_attn.o_proj').float()).to(BF)
        nx = norm(x, wt('layers.0.post_attention_layernorm'))
        gate, up = linear(nx, 'layers.0.mlp.gate_proj'), linear(nx, 'layers.0.mlp.up_proj')
        activated = (F.silu(gate.float())*up.float()).to(BF)
        x = (x.float()+linear(activated, 'layers.0.mlp.down_proj').float()).to(BF)
        hidden = norm(x, wt('norm'))
        tensors[f'output{step}'] = hidden
    # Real compact LM rows and corresponding token embeddings for composition.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from forge.pack.lexicon import select_token_ids
    ids = select_token_ids(model)
    index = json.loads((model/'model.safetensors.index.json').read_text())['weight_map']
    tensors['compact_ids'] = torch.tensor(ids, dtype=torch.int32)
    for name, label in [('lm_head.weight', 'compact_weights'),
                        ('model.language_model.embed_tokens.weight', 'compact_embeddings')]:
        with safe_open(model/index[name], framework='pt', device='cpu') as f:
            view = f.get_slice(name)
            tensors[label] = torch.cat([view[int(i):int(i)+1] for i in ids])
    write_records(output/'m5_mtp_ref.bin', tensors)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent/'data')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    decision_reference(args.output)
    router_reference(args.model, args.output)
    mtp_reference(args.model, args.output)


if __name__ == '__main__':
    main()
