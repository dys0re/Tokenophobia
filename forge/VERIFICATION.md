# Forge M0 verification

The integrated Gate 0 acceptance record is [../M0_VERIFICATION.md](../M0_VERIFICATION.md).
Run the full offline suite with:

```sh
/home/dry/.venvs/tokenophobia-vllm/bin/python -m unittest -v tests/test_forge_e2e.py
```

Eight tests cover the real 1,096-tensor checkpoint, six NVFP4 projection cases,
exhaustive codebooks, compact BF16 lexicon equality, three full-tape capacity
profiles and a constrained tape, all CLI commands, deterministic bundle output,
checksums/corruption, and compilation of the actual shared C++ ABI declarations.

CTest additionally generates a fresh Forge bundle from the real checkpoint and
loads its memory plan and complete source manifest directly through `tp_arena`.
It checks all 11 guarded allocations against the C++ builder and rejects
corruption, semantic overflow, invalid shapes, and mismatched companion images.
This is foundation/format validation, not full-model GPU inference.
