#!/home/dry/.venvs/tokenophobia-vllm/bin/python
"""Independent streamed PyTorch W4A16 reference for the complete 32-layer trunk.

Run with: flock /tmp/tokenophobia-gpu.lock /home/dry/.venvs/tokenophobia-vllm/bin/python
  tests/prepare_m2_trunk.py --output /tmp/m2_trunk_golden.tpfixture
Only this offline helper imports torch. One decoder layer at a time is resident;
NVFP4 is decoded exactly to FP32 for W4A16 products (no activation quantization).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from oracle.fixture.io import Tensor, write_fixture
from oracle.fixture.schema import DType

DEFAULT_MODEL = '/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4'
BF = torch.bfloat16


class Reference:
    def __init__(self, model):
        self.model = model
        self.index = json.loads((model / 'model.safetensors.index.json').read_text())['weight_map']
        self.states, self.tails, self.kv = {}, {}, {}
        self.prefix = 'model.language_model.'
        self.pos = 0

    def tensor(self, name):
        with safe_open(self.model / self.index[name], framework='pt', device='cpu') as f:
            return f.get_tensor(name).cuda()

    def rows(self, name, start, end):
        with safe_open(self.model / self.index[name], framework='pt', device='cpu') as f:
            return f.get_slice(name)[start:end].cuda()

    @staticmethod
    def norm(x, weight):
        x = x.float()
        return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * (1 + weight.float())).to(BF)

    @staticmethod
    def linear(x, weights, name):
        if name + '.weight_scale' not in weights:
            return F.linear(x, weights[name + '.weight'])
        packed = weights[name + '.weight']
        codes = torch.stack((packed & 15, packed >> 4), -1).flatten(-2).long()
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], device='cuda')
        scales = weights[name + '.weight_scale'].float() * weights[name + '.weight_scale_2'].float()
        dense = lut[codes] * scales.repeat_interleave(16, -1)
        # Exact FP32 decoded weights; only the activation and result are BF16.
        return F.linear(x.float(), dense).to(BF)

    def rope(self, x, positions):
        freq = 10000000. ** (-torch.arange(32, device='cuda', dtype=torch.float32) / 32)
        phase = positions[:, None] * freq[None, :]
        c, s = phase.cos()[:, None], phase.sin()[:, None]
        y = x.float().clone()
        a, b = x[..., :32].float(), x[..., 32:64].float()
        y[..., :32] = a * c - b * s
        y[..., 32:64] = b * c + a * s
        return y.to(BF)

    def gdn(self, x, w, layer):
        proj = self.linear(x, w, 'linear_attn.in_proj_qkv')
        z = self.linear(x, w, 'linear_attn.in_proj_z').reshape(-1, 32, 128)
        a = self.linear(x, w, 'linear_attn.in_proj_a').float()
        b = self.linear(x, w, 'linear_attn.in_proj_b').float()
        tail = self.tails.get(layer, torch.zeros(3, 8192, device='cuda', dtype=BF))
        history = torch.cat((tail, proj), 0)
        self.tails[layer] = history[-3:].clone()
        conv_w = w['linear_attn.conv1d.weight'].reshape(8192, 4).float()
        convolved = sum(history[j:j+len(x)].float() * conv_w[:, j] for j in range(4))
        convolved = F.silu(convolved).to(BF).float()
        q, k, v = convolved.split([2048, 2048, 4096], -1)
        q, k = q.reshape(-1, 16, 128), k.reshape(-1, 16, 128)
        q = (q / (q.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 1) / 128**.5
        k = (k / (k.square().sum(-1, keepdim=True) + 1e-6).sqrt()).repeat_interleave(2, 1)
        v = v.reshape(-1, 32, 128)
        decay = (-w['linear_attn.A_log'].float().exp() * F.softplus(a + w['linear_attn.dt_bias'].float())).exp()
        beta = b.sigmoid()
        state = self.states.get(layer, torch.zeros(32, 128, 128, device='cuda'))
        result = []
        for t in range(len(x)):
            state = state * decay[t, :, None, None]
            delta = (v[t] - (state * k[t, :, :, None]).sum(-2)) * beta[t, :, None]
            state = state + k[t, :, :, None] * delta[:, None, :]
            result.append((state * q[t, :, :, None]).sum(-2))
        self.states[layer] = state
        core = torch.stack(result)
        # GDN state/normalization follows the repository's FP32 math contract.
        core = core * torch.rsqrt(core.square().mean(-1, keepdim=True) + 1e-6)
        gated = (core * w['linear_attn.norm.weight'].float() * F.silu(z.float())).to(BF)
        return self.linear(gated.reshape(-1, 4096), w, 'linear_attn.out_proj')

    def attention(self, x, w, layer, positions):
        qg = self.linear(x, w, 'self_attn.q_proj').reshape(-1, 16, 512)
        q, gate = qg.chunk(2, -1)
        k = self.linear(x, w, 'self_attn.k_proj').reshape(-1, 4, 256)
        v = self.linear(x, w, 'self_attn.v_proj').reshape(-1, 4, 256)
        q = self.rope(self.norm(q, w['self_attn.q_norm.weight']), positions)
        k = self.rope(self.norm(k, w['self_attn.k_norm.weight']), positions)
        if layer in self.kv:
            oldk, oldv = self.kv[layer]
            k, v = torch.cat((oldk, k)), torch.cat((oldv, v))
        self.kv[layer] = (k, v)
        scores = torch.einsum('thd,shd->hts', q.float(), k.repeat_interleave(4, 1).float()) / 16
        mask = torch.arange(len(k), device='cuda')[None, :] > (self.pos + torch.arange(len(x), device='cuda')[:, None])
        probs = scores.masked_fill(mask[None], -float('inf')).softmax(-1)
        ctx = torch.einsum('hts,shd->thd', probs, v.repeat_interleave(4, 1).float()).to(BF)
        gated = (ctx.float() * gate.float().sigmoid()).to(BF).reshape(-1, 4096)
        return self.linear(gated, w, 'self_attn.o_proj')

    def forward(self, ids):
        x = torch.cat([self.rows(self.prefix + 'embed_tokens.weight', int(i), int(i)+1) for i in ids])
        positions = torch.arange(self.pos, self.pos + len(ids), device='cuda', dtype=torch.float32)
        for layer in range(32):
            prefix = self.prefix + f'layers.{layer}.'
            weights = {n[len(prefix):]: self.tensor(n) for n in self.index if n.startswith(prefix)}
            normalized = self.norm(x, weights['input_layernorm.weight'])
            branch = self.attention(normalized, weights, layer, positions) if layer % 4 == 3 else self.gdn(normalized, weights, layer)
            x = (x.float() + branch.float()).to(BF)
            normalized = self.norm(x, weights['post_attention_layernorm.weight'])
            gate = self.linear(normalized, weights, 'mlp.gate_proj')
            up = self.linear(normalized, weights, 'mlp.up_proj')
            activated = (F.silu(gate.float()) * up.float()).to(BF)
            branch = self.linear(activated, weights, 'mlp.down_proj')
            x = (x.float() + branch.float()).to(BF)
            del weights
        self.pos += len(ids)
        return self.norm(x, self.tensor(self.prefix + 'norm.weight'))

    def top1(self, hidden):
        best, token = -float('inf'), -1
        for start in range(0, 248320, 4096):
            w = self.rows('lm_head.weight', start, min(start+4096, 248320))
            logits = F.linear(hidden[-1:].float(), w.float())[0]
            value, local = logits.max(0)
            if float(value) > best:
                best, token = float(value), start + int(local)
        return token


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prompt', default='The quick brown fox jumps over the lazy dog.')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    ids = AutoTokenizer.from_pretrained(args.model, local_files_only=True).encode(args.prompt, add_special_tokens=False)
    if not 8 <= len(ids) <= 16:
        raise ValueError(f'prompt must tokenize to 8–16 tokens; got {len(ids)}')
    ref = Reference(args.model)
    tensors = {'input_ids': np.asarray(ids, dtype=np.uint32)}
    for axis in ('t', 'h', 'w'):
        tensors['positions_' + axis] = np.arange(len(ids)+4, dtype=np.int32)
    hidden = ref.forward(ids)
    tensors['prefill_hidden'] = Tensor(DType.BF16, tuple(hidden.shape), hidden.cpu().view(torch.uint16).numpy().tobytes())
    greedy = []
    for step in range(4):
        token = ref.top1(hidden)
        greedy.append(token)
        hidden = ref.forward([token])
        tensors[f'decode_hidden_{step}'] = Tensor(DType.BF16, tuple(hidden.shape), hidden.cpu().view(torch.uint16).numpy().tobytes())
        print(f'decode {step}: token={token}', flush=True)
    tensors['decode_ids'] = np.asarray(greedy, dtype=np.uint32)
    fingerprint = hashlib.blake2b((args.model/'model.safetensors.index.json').read_bytes(), digest_size=16).digest()
    write_fixture(args.output, tensors, {'milestone': 'M2-C', 'model': str(args.model), 'prompt': args.prompt,
        'reference': 'independent streamed PyTorch exact FP32 NVFP4 dequant; BF16 activations; FP32 GDN',
        'layers': 32, 'decode_steps': 4, 'prefill_tokens': len(ids)}, model_fingerprint=fingerprint)
    print(f'Wrote {args.output}; prompt IDs={ids}; greedy IDs={greedy}; peak CUDA allocated={torch.cuda.max_memory_allocated()/2**20:.3f} MiB')


if __name__ == '__main__':
    main()
