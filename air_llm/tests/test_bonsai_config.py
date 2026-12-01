import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from airllm.bonsai_mlx.config import (
    BONSAI_MODEL_TYPE,
    BonsaiConfig,
    is_bonsai_config,
    load_bonsai_config,
)

# text_config values of the tiny pack (I3 in modules/bonsai-mlx.md), with layer_types added.
TINY_TEXT = {
    "model_type": "qwen3_5_text", "hidden_size": 512, "intermediate_size": 1024,
    "num_hidden_layers": 8, "full_attention_interval": 4,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
    "linear_num_key_heads": 2, "linear_num_value_heads": 6,
    "linear_key_head_dim": 64, "linear_value_head_dim": 256, "linear_conv_kernel_dim": 4,
    "vocab_size": 248320, "rms_norm_eps": 1e-06, "max_position_embeddings": 4096,
    "attention_bias": False, "tie_word_embeddings": False, "eos_token_id": 248044,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [6, 5, 5],
                        "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default"},
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
}

TINY_RAW = {
    "model_type": BONSAI_MODEL_TYPE,
    "schema_version": 2,
    "base_model_type": "qwen3_5",
    "tensor_namespace": "mlx-vlm-qwen3_5",
    "gdn_activation_layout": "grouped",
    "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
    "tie_word_embeddings": False,
    "text_config": TINY_TEXT,
    "modules": [
        {"path": "model.embed_tokens", "block": 512, "embedding": True, "dtype": "float16"},
        {"path": "model.layers.3.self_attn.q_proj", "block": 512, "embedding": False, "dtype": "float16"},
    ],
}

CONFIG_PATH = Path(__file__).resolve().parents[1] / "airllm" / "bonsai_mlx" / "config.py"


def _raw():
    return copy.deepcopy(TINY_RAW)


def test_from_raw_minimal():
    cfg = BonsaiConfig.from_raw(_raw())
    assert cfg.hidden_size == 512
    assert cfg.intermediate_size == 1024
    assert cfg.num_hidden_layers == 8
    assert cfg.vocab_size == 248320
    assert cfg.rms_norm_eps == 1e-06
    assert cfg.full_attention_interval == 4
    assert cfg.num_attention_heads == 4
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.rope_theta == 1e7
    assert cfg.partial_rotary_factor == 0.25
    assert cfg.max_position_embeddings == 4096
    assert cfg.linear_num_key_heads == 2
    assert cfg.linear_num_value_heads == 6
    assert cfg.linear_key_head_dim == 64
    assert cfg.linear_value_head_dim == 256
    assert cfg.linear_conv_kernel_dim == 4
    assert cfg.quant_bits == 2
    assert cfg.quant_group_size == 128
    assert cfg.eos_token_id == 248044
    assert cfg.packed_blocks == {"model.embed_tokens": 512, "model.layers.3.self_attn.q_proj": 512}
    assert cfg.embedding_paths == frozenset({"model.embed_tokens"})
    assert cfg.rotary_dim == 32
    assert cfg.key_dim == 128
    assert cfg.value_dim == 1536
    assert cfg.conv_dim == 1792


def test_layer_dispatch():
    cfg = BonsaiConfig.from_raw(_raw())
    for i in range(8):
        assert cfg.is_linear_layer(i) is (i not in (3, 7))


@pytest.mark.parametrize(
    "field, change",
    [
        ("model_type", lambda r: r.update(model_type="llama")),
        ("schema_version", lambda r: r.update(schema_version=1)),
        ("head_dim", lambda r: r["text_config"].pop("head_dim")),
        ("rope_theta", lambda r: r["text_config"]["rope_parameters"].pop("rope_theta")),
        ("quantization", lambda r: r["quantization"].update(bits=4)),
        ("modules", lambda r: r.update(modules=[])),
        ("modules", lambda r: r["modules"].append(copy.deepcopy(r["modules"][0]))),
        ("dtype", lambda r: r["modules"][0].update(dtype="float32")),
        ("attention_bias", lambda r: r["text_config"].update(attention_bias=True)),
        ("tie_word_embeddings", lambda r: r["text_config"].update(tie_word_embeddings=True)),
        ("layer_types", lambda r: r["text_config"]["layer_types"].__setitem__(3, "linear_attention")),
        ("gdn_activation_layout", lambda r: r.update(gdn_activation_layout="ungrouped")),
    ],
)
def test_validation_errors(field, change):
    raw = _raw()
    change(raw)
    with pytest.raises(ValueError) as exc:
        BonsaiConfig.from_raw(raw)
    assert field in str(exc.value)


def test_is_bonsai_config():
    assert is_bonsai_config({"model_type": "prism_hadamard_qwen35"}) is True
    assert is_bonsai_config({"model_type": "llama"}) is False
    assert is_bonsai_config({}) is False


def test_config_module_does_not_import_mlx():
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('_bonsai_config_under_test', sys.argv[1])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module  # needed by @dataclass under `from __future__ import annotations`\n"
        "spec.loader.exec_module(module)\n"
        "print(sorted(k for k in sys.modules if k.split('.')[0] in ('mlx', 'airllm')))\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code, str(CONFIG_PATH)],
        check=True, capture_output=True, text=True,
    )
    assert result.stdout.strip() == "[]"


def test_real_pack_config():
    pack = Path(os.environ.get("BONSAI_PACK_DIR") or
                Path(__file__).resolve().parents[2] / ".models" / "Ternary-Bonsai-2.5-27B-mlx-2bit")
    if not pack.is_dir():
        pytest.skip("real Bonsai pack not present (set BONSAI_PACK_DIR)")
    cfg = load_bonsai_config(pack)
    assert cfg.hidden_size == 5120
    assert cfg.intermediate_size == 17408
    assert cfg.num_hidden_layers == 64
    assert cfg.vocab_size == 248320
    assert cfg.num_attention_heads == 24
    assert cfg.num_key_value_heads == 4
    assert cfg.head_dim == 256
    assert cfg.rope_theta == 1e7
    assert cfg.rotary_dim == 64
    assert cfg.key_dim == 2048
    assert cfg.value_dim == 6144
    assert cfg.conv_dim == 10240
    assert cfg.linear_conv_kernel_dim == 4
    assert [i for i in range(64) if not cfg.is_linear_layer(i)] == list(range(3, 64, 4))
    assert len(cfg.packed_blocks) == 402
    assert set(cfg.packed_blocks.values()) == {1024}
    assert cfg.embedding_paths == {"model.embed_tokens"}
    assert cfg.eos_token_id == 248044
