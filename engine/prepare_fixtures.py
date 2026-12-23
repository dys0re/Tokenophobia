"""Offline M4 fixtures; never imported or launched by the runtime."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

p = argparse.ArgumentParser()
p.add_argument('--model', type=Path, required=True)
p.add_argument('--output', type=Path, default=Path('engine/fixtures'))
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parents[1]
subprocess.run([sys.executable, '-m', 'forge', 'pack-lexicon', '--model', str(a.model),
                '--output', str(a.output / 'motor.tplexicon')], cwd=root, check=True,
               env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'})
from transformers import AutoTokenizer
import array

tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
prompt = tokenizer.apply_chat_template([
    {'role': 'system', 'content': 'You control a computer using mouse and keyboard actions.'},
    {'role': 'user', 'content': '<|vision_start|>' + '<|image_pad|>' * 880 + '<|vision_end|>\nMove the mouse 10 pixels to the right without clicking. Output an action.'},
], tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = array.array('I', tokenizer.encode(prompt, add_special_tokens=False))
assert ids.itemsize == 4
if sys.byteorder != 'little':
    ids.byteswap()
with (a.output / 'multimodal_prompt.u32').open('wb') as f:
    ids.tofile(f)
print(f'Prepared {len(ids)} prompt tokens and real compact lexicon in {a.output}')
