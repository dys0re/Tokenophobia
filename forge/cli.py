"""Offline compiler CLI: python -m forge --help."""
import argparse
import json
from pathlib import Path
import re

from forge import DEFAULT_MODEL
from forge.inspect.model_catalog import ModelCatalog


def parse_bytes(value):
    match = re.fullmatch(r'([0-9]+)(B|KiB|MiB|GiB|KB|MB|GB)?', value, re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError('use integer bytes or an integer with KiB/MiB/GiB/KB/MB/GB')
    units = {'b': 1, 'kib': 1 << 10, 'mib': 1 << 20, 'gib': 1 << 30,
             'kb': 1000, 'mb': 1000000, 'gb': 1000000000}
    result = int(match[1]) * units[(match[2] or 'B').lower()]
    if not result:
        raise argparse.ArgumentTypeError('budget must be positive')
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=DEFAULT_MODEL, help='checkpoint directory')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('inspect', 'pack-lexicon', 'plan-memory', 'emit'):
        sub = commands.add_parser(name)
        sub.add_argument('--model', default=argparse.SUPPRESS, help='checkpoint directory')
        if name == 'inspect':
            sub.add_argument('--output', type=Path, help='JSON catalog (otherwise stdout)')
        elif name == 'pack-lexicon':
            sub.add_argument('--output', type=Path, required=True, help='.tplexicon path')
        else:
            sub.add_argument('--vram-budget', type=parse_bytes, required=True)
            if name == 'plan-memory':
                sub.add_argument('--output', type=Path, required=True, help='.tpmemory path')
                sub.add_argument('--max-tape-len', type=int, default=262144)
                sub.add_argument('--workspace', type=parse_bytes)
            else:
                sub.add_argument('--output-dir', type=Path, required=True)
                sub.add_argument('--weights', choices=('none', 'slice', 'all'), default='none')
                sub.add_argument('--weight-tensor', action='append', help='tensor name for --weights slice')
    args = parser.parse_args(argv)
    try:
        catalog = ModelCatalog(args.model)
        if args.command == 'inspect':
            result = catalog.summary()
            if args.output:
                args.output.write_text(json.dumps(result, indent=2) + '\n')
        elif args.command == 'pack-lexicon':
            from forge.pack.lexicon import build_lexicon, write_lexicon
            lexicon = build_lexicon(catalog)
            write_lexicon(args.output, lexicon)
            result = {'path': str(args.output), 'rows': 512, 'weight_bytes': lexicon.weight_bytes}
        elif args.command == 'plan-memory':
            from forge.plan.memory_colorer import solve_memory, write_memory
            plan = solve_memory(catalog, vram_budget=args.vram_budget, max_tape_len=args.max_tape_len,
                                workspace_bytes=args.workspace)
            write_memory(args.output, plan, args.output.with_suffix('.tpmemory.json'))
            result = plan.summary()
        else:
            from forge.emit.bundle import emit_bundle
            if args.weight_tensor and args.weights != 'slice':
                parser.error('--weight-tensor requires --weights slice')
            weights = None
            if args.weights == 'all':
                weights = 'all'
            elif args.weights == 'slice':
                base = 'model.language_model.layers.0.linear_attn.in_proj_z'
                weights = args.weight_tensor or [base + suffix for suffix in ('.weight', '.weight_scale', '.weight_scale_2')]
            result = emit_bundle(args.model, args.output_dir, vram_budget=args.vram_budget,
                                 weights=weights, catalog=catalog)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'forge: {exc}\n')
    return 0
