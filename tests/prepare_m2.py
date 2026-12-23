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
subprocess.run([sys.executable, str(root / 'tests/prepare_m2_trunk.py'),
                '--model', str(a.model), '--output', str(a.output / 'm2_trunk_golden.tpfixture')], check=True)
