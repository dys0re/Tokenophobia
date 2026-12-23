"""Generate real-checkpoint CTest inputs; no committed binary fixtures or GPU use."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=['forge', 'oracle'])
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(2)
    if args.kind == 'oracle':
        from oracle.export_goldens import export
        export(args.model, args.output)
    else:
        from forge.emit.bundle import emit_bundle, validate_bundle
        from forge.inspect.model_catalog import ModelCatalog, MIB, PREFIX
        from forge.plan.memory_colorer import solve_memory, write_memory
        catalog = ModelCatalog(args.model)
        prefix = PREFIX + 'layers.0.linear_attn.in_proj_z'
        result = emit_bundle(args.model, args.output, vram_budget=15923 * MIB,
                             weights=[prefix + s for s in ('.weight', '.weight_scale', '.weight_scale_2')],
                             catalog=catalog)
        validate_bundle(result['manifest'])
        write_memory(Path(args.output) / 'other.tpmemory', solve_memory(catalog, vram_budget=24000 * MIB))
        print('Generated and verified real-checkpoint Forge bundle:', result['manifest'])


if __name__ == '__main__':
    main()
