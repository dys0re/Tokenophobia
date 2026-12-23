#!/usr/bin/env python3
"""Export M1-A real checkpoint artifacts; no CUDA or model construction.

Generates the lexicon, validates byte-identical compact rows and streams the
full head. CTest supplies the already generated Oracle fixture directory.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import shutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forge import DEFAULT_MODEL
from forge.inspect.model_catalog import ModelCatalog
from forge.pack.lexicon import build_lexicon, write_lexicon, read_lexicon
from forge.pack.nvfp4 import read_nvfp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=DEFAULT_MODEL)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument("--oracle", type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    catalog = ModelCatalog(args.model)
    write_lexicon(out / 'compact.tplexicon', build_lexicon(catalog))
    lexicon = read_lexicon(out / 'compact.tplexicon')
    if args.oracle:
        shutil.copyfile(args.oracle / 'trap_nvfp4.tpfixture', out / 'trap_nvfp4.tpfixture')
    lexicon.weights.tofile(out / 'compact.bf16')
    lexicon.local_to_global.tofile(out / 'token_ids.u32')
    record = catalog.tensors['lm_head.weight']
    with (catalog.model_dir / record.shard).open('rb') as src:
        for i, token in enumerate(lexicon.local_to_global):
            src.seek(record.offset + int(token) * 8192)
            if src.read(8192) != lexicon.weights[i].tobytes():
                raise ValueError('compact row does not match checkpoint')
        src.seek(record.offset)
        with (out / 'lm_head.bf16').open('wb') as dst:
            remaining = record.nbytes
            while remaining:
                data = src.read(min(remaining, 8 << 20))
                if not data:
                    raise ValueError('truncated checkpoint')
                dst.write(data)
                remaining -= len(data)
    names = ['mlp.gate_proj', 'mlp.down_proj',
             'linear_attn.in_proj_qkv', 'linear_attn.in_proj_z']
    sources = {}
    for name in names:
        projection = 'model.language_model.layers.0.' + name
        matrix = read_nvfp4(catalog, projection)
        n, k = matrix.shape
        filename = f'real_{k}_{n}.nvfp4'
        (out / filename).write_bytes(matrix.pack())
        sources[filename] = projection
    manifest = {'model': str(catalog.model_dir), 'projection_sources': sources,
                'compact_rows_bit_exact': True, 'files': {}}
    for name in ['lm_head.bf16', 'compact.bf16', 'token_ids.u32', *sources]:
        path = out / name
        with path.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        manifest['files'][name] = {'bytes': path.stat().st_size, 'sha256': digest}
    (out / 'm1a_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
