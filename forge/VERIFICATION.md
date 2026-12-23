# M0 real-checkpoint acceptance record

Worktree: `/home/dry/.codex-mcp/worktrees/tokenophobia-20261223193942-tnw1`
Branch: `codex/20261223193942-tnw1`
Checkpoint: `/home/dry/data/models/OpenSkydive-9B-Single256K-NVFP4`
Interpreter: `/home/dry/.venvs/tokenophobia-vllm/bin/python` (3.11.15)

No virtualenv was changed. The original pytest command could not start because
that interpreter has no pytest installation. The requested standard-library
replacement was executed instead; `unittest.TestCase` is also pytest-native.
Six NVFP4 projection cases and three capacity profiles use `subTest` inside the
eight top-level test methods. This is offline CPU validation, not GPU inference
or a latency benchmark. The independent C++20 gate checks POD sizes/offsets;
actual runtime integration awaits the parallel `core/abi` implementation.

Command (exit status **0**):

```sh
/home/dry/.venvs/tokenophobia-vllm/bin/python -m unittest -v tests/test_forge_e2e.py
```

Exact combined test output:

```text
test_compact_lexicon_o0 (tests.test_forge_e2e.ForgeE2ETest.test_compact_lexicon_o0) ... ok
test_emit_cli_and_bundle_roundtrip (tests.test_forge_e2e.ForgeE2ETest.test_emit_cli_and_bundle_roundtrip) ... ok
test_full_model_catalog (tests.test_forge_e2e.ForgeE2ETest.test_full_model_catalog) ... ok
test_memory_profiles (tests.test_forge_e2e.ForgeE2ETest.test_memory_profiles) ... ok
test_nvfp4_exhaustive_codebooks (tests.test_forge_e2e.ForgeE2ETest.test_nvfp4_exhaustive_codebooks) ... ok
test_nvfp4_real_o0_and_reference_decode (tests.test_forge_e2e.ForgeE2ETest.test_nvfp4_real_o0_and_reference_decode) ... ok
test_pod_cpp20_layout (tests.test_forge_e2e.ForgeE2ETest.test_pod_cpp20_layout) ... ok
test_tight_budget_and_memory_rejection (tests.test_forge_e2e.ForgeE2ETest.test_tight_budget_and_memory_rejection) ... ok

----------------------------------------------------------------------
Ran 8 tests in 175.317s

OK

CompactLexiconHead: 1940.0 MiB -> 4.0 MiB, exactly 485x, BF16 O0 bit-exact

Bundle fingerprint: e96d235caa5829d652314010e4e66ea4a6ac056ac367498c6c321e83f77c0789; all four CLI commands and corruption gates passed

WEIGHT MAP (exact checkpoint payload)
  conv1d                          1572864 B      1.500000000 MiB tensors= 24 NVFP4=  0
  embed_tokens                 2034237440 B   1940.000000000 MiB tensors=  1 NVFP4=  0
  linear_attn.ab                 12582912 B     12.000000000 MiB tensors= 48 NVFP4=  0
  linear_attn.in_proj_qkv       452984928 B    432.000091553 MiB tensors= 72 NVFP4= 24
  linear_attn.in_proj_z         226492512 B    216.000091553 MiB tensors= 72 NVFP4= 24
  linear_attn.out_proj          226492512 B    216.000091553 MiB tensors= 72 NVFP4= 24
  lm_head                      2034237440 B   1940.000000000 MiB tensors=  1 NVFP4=  0
  mlp                          2717909376 B   2592.000366211 MiB tensors=288 NVFP4= 96
  norm                             541696 B      0.516601562 MiB tensors=137 NVFP4=  0
  self_attn                     939532288 B    896.007812500 MiB tensors= 48 NVFP4=  0
  visual                        912020960 B    869.770965576 MiB tensors=333 NVFP4=  0
  TOTAL 9558604928 B = 9115.796020507812 MiB

PROFILE 15923 MiB: CompactOnly; tape=262144; workspace=2048 MiB; delta_nodes=64; arena=13923.796142578125 MiB; external=512 MiB; total=14435.796142578125 MiB; free=1487.203857421875 MiB
  W_BASE=7175.796142578, W_LEXICON=4.000000000, KV_DATA=4096.000000000, KV_SCALE=32.000000000, FRONTIER_BANKS=104.000000000, DELTA_PRIMARY=64.000000000, DELTA_AUX=16.000000000, FRAME_RING=128.000000000, WORKSPACE_COLORED=2048.000000000, WEIGHT_LAYOUT_META=256.000000000, GRAPH_RUNTIME=512.000000000

PROFILE 24000 MiB: FullLmHeadResident; tape=262144; workspace=3072 MiB; delta_nodes=128; arena=16951.796142578125 MiB; external=512 MiB; total=17463.796142578125 MiB; free=6536.203857421875 MiB
  W_BASE=9115.796142578, W_LEXICON=4.000000000, KV_DATA=4096.000000000, KV_SCALE=32.000000000, FRONTIER_BANKS=104.000000000, DELTA_PRIMARY=112.000000000, DELTA_AUX=32.000000000, FRAME_RING=128.000000000, WORKSPACE_COLORED=3072.000000000, WEIGHT_LAYOUT_META=256.000000000, GRAPH_RUNTIME=512.000000000

PROFILE 80000 MiB: FullLmHeadResident; tape=262144; workspace=4096 MiB; delta_nodes=128; arena=17975.796142578125 MiB; external=512 MiB; total=18487.796142578125 MiB; free=61512.203857421875 MiB
  W_BASE=9115.796142578, W_LEXICON=4.000000000, KV_DATA=4096.000000000, KV_SCALE=32.000000000, FRONTIER_BANKS=104.000000000, DELTA_PRIMARY=112.000000000, DELTA_AUX=32.000000000, FRAME_RING=128.000000000, WORKSPACE_COLORED=4096.000000000, WEIGHT_LAYOUT_META=256.000000000, GRAPH_RUNTIME=512.000000000
```

The full checkpoint contains 1,096 recognized tensors, zero unrecognized
tensors, 32 decoder layers (24 GDN / 8 FullAttn), 27 ViT blocks and 168 NVFP4
matrices. Tiny fractional MiB differences from rounded architecture tables
include the exact FP32 scalar bytes. `W_BASE` in plans includes the final
256-byte allocation rounding. All profiles reserve 512 MiB outside the arena
for graph/driver runtime, fit 262,144 tape tokens, and have legal 256-byte
aligned, non-overlapping arena regions with lifetime-checked workspace aliases.
