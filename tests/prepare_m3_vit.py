#!/usr/bin/env python3
"""Offline M3-A reference. Run with flock /tmp/tokenophobia-gpu.lock.

Requires the installed Transformers 5.x Qwen3.5 implementation and CUDA PyTorch.
Only the unquantized vision tower is constructed; no language weights are loaded.
Precision contract: actual BF16 checkpoint values promoted to FP32, TF32 disabled,
FP32 math SDPA, and BF16 patch-input / encoder-output / merged-output boundaries.
This independently checks the encoder's FP32-state policy rather than an all-BF16
residual-rounding policy. The public BF16 encoder boundary is applied before the
actual Transformers merger is evaluated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageDraw
import torch
from safetensors import safe_open
from transformers import Qwen2VLImageProcessor
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel, Qwen3_5Model
from oracle.fixture.io import Tensor, write_fixture
from oracle.fixture.schema import DType

DEFAULT_MODEL = '/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4'
CASES = ('red', 'green', 'blue', 'horizontal_gradient', 'vertical_gradient', 'numbered_checkerboard')


def images():
    for color in ((255, 0, 0), (0, 255, 0), (0, 0, 255)):
        yield Image.new('RGB', (1280, 720), color)
    for axis in (1, 0):
        ramp = np.linspace(0, 255, (720, 1280)[axis], dtype=np.uint8)
        gray = np.broadcast_to(ramp[None, :] if axis == 1 else ramp[:, None], (720, 1280))
        yield Image.fromarray(np.repeat(gray[:, :, None], 3, axis=2))
    image = Image.new('RGB', (1280, 720))
    draw = ImageDraw.Draw(image)
    for row in range(23):
        for col in range(40):
            n = row * 40 + col
            color = ((n * 37) % 256, (n * 73) % 256, (n * 109) % 256)
            draw.rectangle((col*32, row*32, col*32+31, row*32+31), fill=color)
            draw.text((col*32+2, row*32+10), str(n), fill='white' if (row+col) % 2 else 'black')
    yield image


def bf16(t):
    t = t.detach().cpu().contiguous()
    t = t.to(torch.bfloat16)
    return Tensor(DType.BF16, tuple(t.shape), t.view(torch.uint16).numpy().tobytes())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', '--model-dir', type=Path, default=Path(DEFAULT_MODEL))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--intermediates', action='store_true', help='export red-image block checkpoints for numerical diagnosis')
    parser.add_argument('--desktop', type=Path, help='include a 1280x720 BGRX capture for M6')
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    config = json.loads((args.model/'config.json').read_text())
    vc = Qwen3_5VisionConfig(**config['vision_config'])
    vc._attn_implementation = 'sdpa'
    with torch.device('meta'):
        model = Qwen3_5VisionModel(vc)
    index = json.loads((args.model/'model.safetensors.index.json').read_text())['weight_map']
    weights = {}
    for shard in sorted({v for k, v in index.items() if k.startswith('model.visual.')}):
        with safe_open(args.model/shard, framework='pt', device='cpu') as f:
            for name in f.keys():
                if name.startswith('model.visual.'):
                    weights[name.removeprefix('model.visual.')] = f.get_tensor(name)
    assert len(weights) == 333
    model.load_state_dict(weights, strict=True, assign=True)
    # Reconstruct the independent Transformers rotary module on CPU: both
    # inv_freq and original_inv_freq are nonpersistent and absent from the checkpoint.
    model.rotary_pos_emb = type(model.rotary_pos_emb)(vc)
    model = model.eval().float().cuda()
    del weights
    processor = Qwen2VLImageProcessor.from_pretrained(args.model, local_files_only=True)
    tensors = {}
    cases = dict(zip(CASES, images(), strict=True))
    if args.desktop:
        raw = np.fromfile(args.desktop, dtype=np.uint8).reshape(720, 1280, 4)
        tensors['desktop.bgrx'] = raw
        cases['desktop'] = Image.fromarray(raw[:, :, [2, 1, 0]])
    for name, image in cases.items():
        processed = processor(images=image, return_tensors='pt')
        grid = processed['image_grid_thw']
        assert grid.tolist() == [[1, 44, 80]], grid
        patches = processed['pixel_values'].to(device='cuda', dtype=torch.bfloat16)
        assert patches.shape == (3520, 1536)
        hooks = []
        if args.intermediates and name == 'red':
            def save(label):
                def hook(module, inputs, output):
                    tensors['debug.'+label] = bf16(output)
                return hook
            hooks.append(model.patch_embed.register_forward_hook(save('patch')))
            block = model.blocks[0]
            for label, module in [('norm1', block.norm1), ('qkv', block.attn.qkv),
                                  ('attention', block.attn), ('norm2', block.norm2),
                                  ('activation', block.mlp.act_fn), ('mlp', block.mlp)]:
                hooks.append(module.register_forward_hook(save(label)))
            def context_hook(module, inputs):
                tensors['debug.context'] = bf16(inputs[0])
            hooks.append(block.attn.proj.register_forward_pre_hook(context_hook))
            for i, block in enumerate(model.blocks):
                hooks.append(block.register_forward_hook(save(f'block{i}')))
            from transformers.vision_utils import get_vision_interpolation_indices_and_weights
            indices, coefficients = get_vision_interpolation_indices_and_weights(
                grid.cuda(), num_grid_per_side=model.num_grid_per_side,
                mode=model.interpolation_mode, align_corners=model.interpolation_align_corners,
                spatial_merge_size=model.spatial_merge_size)
            tensors['debug.position'] = bf16((model.pos_embed(indices) * coefficients[:, :, None]).sum(1))
        # Fix the independent oracle to FP32 math SDPA and the public BF16 I/O.
        # All modules and operations below are the installed Transformers tower.
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            result = model(patches.float(), grid_thw=grid.cuda())
            # Match the public encoder -> merger BF16 boundary explicitly.
            merged = model.merger(result.last_hidden_state.to(torch.bfloat16).float())
        for hook in hooks:
            hook.remove()
        assert merged.shape == (880, 4096)
        # Actual Transformers positional helper, no model/text allocation.
        positions = Qwen3_5Model.get_vision_position_ids(None, 0, grid[0], spatial_merge_size=2)
        # Preserve both the exact processor output and the actual BF16 circuit input.
        tensors[name+'.patches_fp32'] = processed['pixel_values'].float().cpu().numpy()
        tensors[name+'.patches'] = bf16(patches)
        tensors[name+'.grid_thw'] = grid.numpy().astype(np.int32)
        tensors[name+'.embeddings'] = bf16(merged)
        for axis, pos in zip('thw', positions):
            tensors[name+'.positions_'+axis] = pos.numpy().astype(np.int32)
        print(f'{name}: grid={grid.tolist()} embeddings={tuple(merged.shape)}', flush=True)
    fingerprint = hashlib.blake2b((args.model/'config.json').read_bytes() +
                                 (args.model/'model.safetensors.index.json').read_bytes(), digest_size=16).digest()
    write_fixture(args.output, tensors, {'milestone': 'M3-A', 'cases': tuple(cases),
                  'model': str(args.model), 'reference': 'Transformers Qwen3_5VisionModel FP32 tower and math SDPA; BF16 input and encoder boundary',
                  'preprocessor': processor.to_dict(), 'position_origin': 0}, model_fingerprint=fingerprint)
    print(f'Wrote {args.output}', flush=True)


if __name__ == '__main__':
    main()
