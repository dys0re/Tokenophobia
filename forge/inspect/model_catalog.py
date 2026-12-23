"""Strict OpenSkydive circuit catalog; tensor metadata is read without loading weights."""
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import struct

from forge import DEFAULT_MODEL

MIB = 1 << 20
PREFIX = "model.language_model."
DTYPE_BYTES = {"BF16": 2, "F32": 4, "U8": 1, "F8_E4M3": 1}


def require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class TensorRecord:
    name: str
    shard: str
    dtype: str
    shape: tuple
    offset: int  # absolute byte offset in the original shard
    nbytes: int
    subsystem: str


def expected_tensors():
    """The entire fixed model circuit, not a permissive prefix classifier."""
    result = {}

    def add(name, shape, subsystem, dtype="BF16"):
        result[name] = (tuple(shape), dtype, subsystem)

    def quant(name, rows, cols, subsystem):
        add(name + ".weight", (rows, cols // 2), subsystem, "U8")
        add(name + ".weight_scale", (rows, cols // 16), subsystem, "F8_E4M3")
        add(name + ".weight_scale_2", (1,), subsystem, "F32")

    add("lm_head.weight", (248320, 4096), "lm_head")
    add(PREFIX + "embed_tokens.weight", (248320, 4096), "embed_tokens")
    add(PREFIX + "norm.weight", (4096,), "norm")
    for i in range(32):
        p = PREFIX + f"layers.{i}."
        for name in ("input_layernorm", "post_attention_layernorm"):
            add(p + name + ".weight", (4096,), "norm")
        for name, rows, cols in (("gate_proj", 12288, 4096),
                                 ("up_proj", 12288, 4096),
                                 ("down_proj", 4096, 12288)):
            quant(p + "mlp." + name, rows, cols, "mlp")
        if i % 4 == 3:
            for name, shape in (("q_proj", (8192, 4096)), ("k_proj", (1024, 4096)),
                                ("v_proj", (1024, 4096)), ("o_proj", (4096, 4096)),
                                ("q_norm", (256,)), ("k_norm", (256,))):
                add(p + "self_attn." + name + ".weight", shape, "self_attn")
        else:
            p += "linear_attn."
            for name, rows in (("in_proj_qkv", 8192), ("in_proj_z", 4096), ("out_proj", 4096)):
                quant(p + name, rows, 4096, "linear_attn." + name)
            for name in ("in_proj_a", "in_proj_b"):
                add(p + name + ".weight", (32, 4096), "linear_attn.ab")
            for name in ("A_log", "dt_bias"):
                add(p + name, (32,), "norm")
            add(p + "norm.weight", (128,), "norm")
            add(p + "conv1d.weight", (8192, 1, 4), "conv1d")
    for i in range(27):
        p = f"model.visual.blocks.{i}."
        for name, shape in (("attn.proj", (1152, 1152)), ("attn.qkv", (3456, 1152)),
                            ("mlp.linear_fc1", (4304, 1152)), ("mlp.linear_fc2", (1152, 4304)),
                            ("norm1", (1152,)), ("norm2", (1152,))):
            add(p + name + ".weight", shape, "visual")
            add(p + name + ".bias", (shape[0],), "visual")
    for name, shape in (("merger.linear_fc1", (4608, 4608)),
                        ("merger.linear_fc2", (4096, 4608)), ("merger.norm", (1152,)),
                        ("patch_embed.proj", (1152, 3, 2, 16, 16))):
        add("model.visual." + name + ".weight", shape, "visual")
        add("model.visual." + name + ".bias", (shape[0],), "visual")
    add("model.visual.pos_embed.weight", (2304, 1152), "visual")
    return result


class ModelCatalog:
    def __init__(self, model_dir=DEFAULT_MODEL):
        self.model_dir = Path(model_dir)
        self.config = json.loads((self.model_dir / "config.json").read_text())
        self.index = json.loads((self.model_dir / "model.safetensors.index.json").read_text())
        expected = expected_tensors()
        self.tensors = {}
        self.unrecognized = []
        for shard in sorted(self.model_dir.glob("model-*.safetensors")):
            with shard.open("rb") as f:
                length = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(length))
            intervals = []
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                require(name not in self.tensors, f"duplicate tensor {name}")
                require(self.index["weight_map"].get(name) == shard.name, f"index mismatch {name}")
                start, end = info["data_offsets"]
                shape, dtype = tuple(info["shape"]), info["dtype"]
                require(dtype in DTYPE_BYTES, f"unsupported dtype {dtype}")
                require(0 <= start <= end <= shard.stat().st_size - length - 8,
                        f"invalid offsets {name}")
                require(end - start == math.prod(shape) * DTYPE_BYTES[dtype], f"byte size {name}")
                subsystem = "unrecognized"
                if name not in expected:
                    self.unrecognized.append(name)
                else:
                    eshape, edtype, subsystem = expected[name]
                    require((shape, dtype) == (eshape, edtype), f"shape/dtype contract {name}")
                self.tensors[name] = TensorRecord(name, shard.name, dtype, shape,
                                                  8 + length + start, end - start, subsystem)
                intervals.append((start, end))
            intervals.sort()
            require(intervals and intervals[0][0] == 0
                    and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
                    and intervals[-1][1] == shard.stat().st_size - length - 8,
                    f"non-contiguous or overlapping shard {shard.name}")
        require(not self.unrecognized, f"unrecognized tensors: {self.unrecognized}")
        require(set(self.tensors) == set(expected), f"missing tensors: {set(expected) - set(self.tensors)}")
        require(set(self.tensors) == set(self.index["weight_map"]), "shard index coverage")
        require(sum(t.nbytes for t in self.tensors.values()) == self.index["metadata"]["total_size"],
                "index total_size mismatch")
        self.nvfp4_matrices = sorted(n[:-len(".weight_scale_2")] for n in self.tensors
                                     if n.endswith(".weight_scale_2"))
        require(len(self.nvfp4_matrices) == 168, "NVFP4 matrix count")
        self.contracts = self._contracts()

    def tensor(self, name):
        from safetensors import safe_open
        record = self.tensors[name]
        with safe_open(self.model_dir / record.shard, framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def tensor_bytes(self, name):
        record = self.tensors[name]
        with (self.model_dir / record.shard).open("rb") as f:
            f.seek(record.offset)
            data = f.read(record.nbytes)
        require(len(data) == record.nbytes, "truncated tensor")
        return data

    def _contracts(self):
        t, v = self.config["text_config"], self.config["vision_config"]
        for key, value in {"hidden_size": 4096, "num_hidden_layers": 32, "vocab_size": 248320,
                           "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 256,
                           "attn_output_gate": True, "linear_num_key_heads": 16,
                           "linear_num_value_heads": 32, "linear_key_head_dim": 128,
                           "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
                           "max_position_embeddings": 262144, "intermediate_size": 12288}.items():
            require(t[key] == value, f"text config {key}")
        require(t["layer_types"] == ["full_attention" if i % 4 == 3 else "linear_attention"
                                     for i in range(32)], "decoder order")
        for key, value in {"depth": 27, "hidden_size": 1152, "out_hidden_size": 4096,
                           "patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2}.items():
            require(v[key] == value, f"vision config {key}")
        quant = self.config["quantization_config"]
        require(quant["quant_algo"] == "W4A16_NVFP4" and quant["group_size"] == 16, "NVFP4 config")
        rope = t["rope_parameters"]
        require(rope["mrope_section"] == [11, 11, 10] and rope["partial_rotary_factor"] == .25
                and t["partial_rotary_factor"] == .25 and rope["mrope_interleaved"], "M-RoPE config")
        q, k, val = 16 * 128, 16 * 128, 32 * 128
        require(q + k + val == 8192 and 32 % 16 == 0, "GDN channel contract")
        shared = []
        for i in range(32):
            p = PREFIX + f"layers.{i}."
            pairs = [(p + "mlp.gate_proj", p + "mlp.up_proj")]
            if i % 4 != 3:
                pairs.append((p + "linear_attn.in_proj_qkv", p + "linear_attn.in_proj_z"))
                # The negative log-decay formula is metadata, not an inference oracle.
                import torch
                a, dt = self.tensor(p + "linear_attn.A_log").float(), self.tensor(p + "linear_attn.dt_bias").float()
                require(torch.isfinite(a).all().item() and torch.isfinite(dt).all().item(), "GDN finite parameters")
                log_decay = -a.exp() * torch.nn.functional.softplus(dt)
                require((log_decay <= 0).all().item(), "GDN log_decay sign")
            for left, right in pairs:
                require(self.tensor_bytes(left + ".weight_scale_2") ==
                        self.tensor_bytes(right + ".weight_scale_2"), f"shared scale_2 {left}")
                shared.append([left, right])
        norms = {}
        for name in self.tensors:
            if not name.endswith(".weight") or "norm" not in name:
                continue
            visual, gated = name.startswith("model.visual."), ".linear_attn.norm." in name
            norms[name] = {"norm_kind": "LayerNorm" if visual else "GatedRMSNorm" if gated else "RMSNorm",
                           "weight_offset": 0 if visual or gated else 1, "accum_dtype": "FP32"}
        axis_map = [0] * 32
        for axis in (1, 2):
            for j in range(axis, rope["mrope_section"][axis] * 3, 3):
                axis_map[j] = axis
        return {"decoder_layers": 32, "gdn_layers": 24, "full_attention_layers": 8, "vit_blocks": 27,
                "qkv_rows": q + k + val, "conv_channels": 8192, "q_rows": 8192,
                "gate_layout": "PER_HEAD_Q256_GATE256", "gate_operation": "Wo(o * sigmoid(g))",
                "mrope_section": [11, 11, 10], "partial_rotary_factor": .25,
                "rope_axis_map": axis_map, "inv_freq": [rope["rope_theta"] ** (-2 * j / 64) for j in range(32)],
                "norms": norms, "shared_scale_2": shared,
                "nvfp4": {"group_size": 16, "nibble_order": "low_then_high",
                          "scale_2_convention": "Multiply", "logical_layout": "ROW_MAJOR"}}

    def summary(self):
        groups = defaultdict(lambda: {"bytes": 0, "tensor_count": 0, "nvfp4_matrices": 0})
        for tensor in self.tensors.values():
            group = groups[tensor.subsystem]
            group["bytes"] += tensor.nbytes
            group["tensor_count"] += 1
            group["nvfp4_matrices"] += tensor.name.endswith(".weight_scale_2")
        for group in groups.values():
            group["MiB"] = group["bytes"] / MIB
        total = sum(t.nbytes for t in self.tensors.values())
        return {"tensor_count": len(self.tensors), "unrecognized_count": len(self.unrecognized),
                "nvfp4_matrix_count": len(self.nvfp4_matrices), "total_bytes": total,
                "total_MiB": total / MIB, "subsystems": dict(sorted(groups.items())),
                "contracts": self.contracts}

    def fingerprint(self):
        """Content fingerprint, not a hash of filenames/stat information alone."""
        digest = hashlib.sha256()
        names = ["config.json", "model.safetensors.index.json", "tokenizer.json"]
        names += sorted({r.shard for r in self.tensors.values()})
        for name in names:
            path = self.model_dir / name
            label = name.encode()
            digest.update(struct.pack("<I", len(label)) + label + struct.pack("<Q", path.stat().st_size))
            with path.open("rb") as f:
                for chunk in iter(lambda: f.read(8 * MIB), b""):
                    digest.update(chunk)
        return digest.hexdigest()

    def records(self):
        return [asdict(self.tensors[n]) for n in sorted(self.tensors)]
