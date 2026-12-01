"""Config of the Bonsai pack: config.json read with json and checked against the reference (I2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

BONSAI_MODEL_TYPE = "prism_hadamard_qwen35"
_QUANTIZATION = {"bits": 2, "group_size": 128, "mode": "affine"}
_BLOCKS = (0, 512, 1024, 2048, 4096)


def read_raw_config(pack_dir) -> dict:
    with open(Path(pack_dir) / "config.json", encoding="utf-8") as f:
        return json.load(f)


def is_bonsai_config(raw) -> bool:
    return isinstance(raw, dict) and raw.get("model_type") == BONSAI_MODEL_TYPE


def load_bonsai_config(pack_dir) -> "BonsaiConfig":
    return BonsaiConfig.from_raw(read_raw_config(pack_dir))


def _linear(i: int, interval: int) -> bool:
    return (i + 1) % interval != 0


def _require(obj, key, path):
    if key not in obj:
        raise ValueError(f"{path}: field is missing")
    return obj[key]


def _number(kind, value, path):
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ValueError(f"{path}: not a number, found {value!r}") from None


@dataclass(frozen=True)
class BonsaiConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    vocab_size: int
    rms_norm_eps: float
    full_attention_interval: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    max_position_embeddings: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    quant_bits: int
    quant_group_size: int
    eos_token_id: Optional[int]
    packed_blocks: Mapping[str, int]
    embedding_paths: frozenset

    @classmethod
    def from_raw(cls, raw: dict) -> "BonsaiConfig":
        if not isinstance(raw, dict):
            raise ValueError("config.json: the top level must be a JSON object")
        for key, expected in (("model_type", BONSAI_MODEL_TYPE), ("schema_version", 2),
                              ("base_model_type", "qwen3_5"), ("tensor_namespace", "mlx-vlm-qwen3_5"),
                              ("gdn_activation_layout", "grouped"), ("quantization", _QUANTIZATION)):
            if raw.get(key) != expected:
                raise ValueError(f"{key}: expected {expected!r}, found {raw.get(key)!r}")
        modules = raw.get("modules")
        if not isinstance(modules, list) or not modules:
            raise ValueError("modules: must be a non-empty list")
        if raw.get("tie_word_embeddings", False) is not False:
            raise ValueError("tie_word_embeddings: must be false")
        text = _require(raw, "text_config", "text_config")
        if not isinstance(text, dict):
            raise ValueError("text_config: must be an object")
        if _require(text, "attention_bias", "text_config.attention_bias") is not False:
            raise ValueError("text_config.attention_bias: must be false")
        if text.get("tie_word_embeddings", False) is not False:
            raise ValueError("text_config.tie_word_embeddings: must be false")
        rope = _require(text, "rope_parameters", "text_config.rope_parameters")
        if not isinstance(rope, dict):
            raise ValueError("text_config.rope_parameters: must be an object")

        def get(kind, name, source=text, where="text_config"):
            return _number(kind, _require(source, name, f"{where}.{name}"), f"{where}.{name}")

        hk = get(int, "linear_num_key_heads")
        hv = get(int, "linear_num_value_heads")
        if hk <= 0 or hv % hk:
            raise ValueError("text_config.linear_num_value_heads: must be a multiple of linear_num_key_heads")
        interval = get(int, "full_attention_interval")
        if interval <= 0:
            raise ValueError("text_config.full_attention_interval: must be a positive integer")
        n = get(int, "num_hidden_layers")
        types = text.get("layer_types")
        if types is not None:
            if not isinstance(types, list) or len(types) != n:
                raise ValueError("text_config.layer_types: must be a list with one entry per layer")
            for i, kind in enumerate(types):
                if (kind == "linear_attention") != _linear(i, interval):
                    raise ValueError(f"text_config.layer_types[{i}]: {kind!r} does not match full_attention_interval")
        packed, embedding = {}, set()
        for k, rec in enumerate(modules):
            where = f"modules[{k}]"
            if not isinstance(rec, dict):
                raise ValueError(f"{where}: must be an object")
            for key in ("path", "block", "embedding", "dtype"):
                _require(rec, key, f"{where}.{key}")
            if rec["dtype"] != "float16":
                raise ValueError(f"{where}.dtype: must be 'float16', found {rec['dtype']!r}")
            if rec["block"] not in _BLOCKS:
                raise ValueError(f"{where}.block: must be one of {_BLOCKS}, found {rec['block']!r}")
            path = rec["path"]
            if path in packed:
                raise ValueError(f"modules: duplicate path {path!r}")
            packed[path] = rec["block"]
            if rec["embedding"] is True:
                embedding.add(path)
        return cls(
            hidden_size=get(int, "hidden_size"),
            intermediate_size=get(int, "intermediate_size"),
            num_hidden_layers=n,
            vocab_size=get(int, "vocab_size"),
            rms_norm_eps=get(float, "rms_norm_eps"),
            full_attention_interval=interval,
            num_attention_heads=get(int, "num_attention_heads"),
            num_key_value_heads=get(int, "num_key_value_heads"),
            head_dim=get(int, "head_dim"),
            rope_theta=get(float, "rope_theta", rope, "text_config.rope_parameters"),
            partial_rotary_factor=get(float, "partial_rotary_factor", rope, "text_config.rope_parameters"),
            max_position_embeddings=get(int, "max_position_embeddings"),
            linear_num_key_heads=hk,
            linear_num_value_heads=hv,
            linear_key_head_dim=get(int, "linear_key_head_dim"),
            linear_value_head_dim=get(int, "linear_value_head_dim"),
            linear_conv_kernel_dim=get(int, "linear_conv_kernel_dim"),
            quant_bits=_QUANTIZATION["bits"],
            quant_group_size=_QUANTIZATION["group_size"],
            eos_token_id=_require(text, "eos_token_id", "text_config.eos_token_id"),
            packed_blocks=packed,
            embedding_paths=frozenset(embedding),
        )

    def is_linear_layer(self, i: int) -> bool:
        return _linear(i, self.full_attention_interval)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim
