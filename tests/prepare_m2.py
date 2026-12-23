"""CTest-only setup: real lexicon, tokenizer prompt, independent O4 golden."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from transformers import AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument('--model', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, '-m', 'forge', 'pack-lexicon', '--model', str(a.model),
                '--output', str(a.output / 'motor.tplexicon')], cwd=root, check=True,
               env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
prompt = tokenizer.apply_chat_template([
    {'role': 'system', 'content': 'You control a computer using mouse and keyboard actions.'},
    {'role': 'user', 'content': 'Move the mouse 10 pixels to the right without clicking. Output an action.'},
], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tokenizer.encode(prompt, add_special_tokens=False)
np.asarray(ids, dtype='<u4').tofile(a.output / 'action_prompt.u32')
(a.output / 'action_prompt.txt').write_text(prompt)
print(f'Action prompt: {prompt!r}; IDs={ids}', flush=True)
# Tokenizer-only multimodal prompt; the runtime replaces exactly 880 image rows.
mm_prompt = tokenizer.apply_chat_template([
    {'role': 'system', 'content': 'You control a computer using mouse and keyboard actions.'},
    {'role': 'user', 'content': '<|vision_start|>' + '<|image_pad|>' * 880 + '<|vision_end|>\nMove the mouse 10 pixels to the right without clicking. Output an action.'},
], tokenize=False, add_generation_prompt=True, enable_thinking=False)
np.asarray(tokenizer.encode(mm_prompt, add_special_tokens=False), dtype='<u4').tofile(a.output / 'multimodal_prompt.u32')
(a.output / 'multimodal_prompt.txt').write_text(mm_prompt)
# Independent full-prompt M-RoPE oracle, without constructing model weights.
import torch
from types import SimpleNamespace, MethodType
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model
helper = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
helper.get_vision_position_ids = MethodType(Qwen3_5Model.get_vision_position_ids, helper)
mm_ids = torch.tensor([tokenizer.encode(mm_prompt, add_special_tokens=False)])
positions, delta = Qwen3_5Model.get_rope_index(helper, mm_ids,
    (mm_ids == tokenizer.convert_tokens_to_ids('<|image_pad|>')).int(),
    image_grid_thw=torch.tensor([[1, 44, 80]]))
assert delta.item() == -840
positions.to(torch.int32).numpy().tofile(a.output / 'multimodal_positions.i32')

subprocess.run([sys.executable, str(root / 'tests/prepare_m2_trunk.py'),
                '--model', str(a.model), '--output', str(a.output / 'm2_trunk_golden.tpfixture')], check=True)
