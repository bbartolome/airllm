"""Tests of the key map and key index of the Bonsai pack (BMX-03)."""

import re

import pytest
from safetensors import safe_open

from airllm.bonsai_mlx.keymap import BonsaiKeyIndex, component_names, component_prefix

from .bonsai_fixtures import real_pack_dir

LAYER = "language_model.model.layers."
EMBED = "language_model.model.embed_tokens.weight"
NORM = "language_model.model.norm.weight"
LM_HEAD = "language_model.lm_head.weight"


def _base(num_layers):
    keys = [EMBED, NORM, LM_HEAD]
    keys += [f"{LAYER}{i}.input_layernorm.weight" for i in range(num_layers)]
    return keys


def test_component_names_and_prefixes():
    assert component_names(2) == ["embed", "layers.0", "layers.1", "norm", "lm_head"]
    assert component_prefix("embed") == "language_model.model.embed_tokens."
    assert component_prefix("layers.0") == "language_model.model.layers.0."
    assert component_prefix("norm") == "language_model.model.norm."
    assert component_prefix("lm_head") == "language_model.lm_head."


def test_names_are_kept():
    keys = [
        EMBED,
        f"{LAYER}0.input_layernorm.weight",
        f"{LAYER}0.linear_attn.in_proj_qkv.weight",
        f"{LAYER}0.mlp.up_proj.weight",
        f"{LAYER}1.input_layernorm.weight",
        f"{LAYER}2.input_layernorm.weight",
        f"{LAYER}3.input_layernorm.weight",
        f"{LAYER}3.self_attn.q_proj.weight",
        NORM,
        LM_HEAD,
    ]
    index = BonsaiKeyIndex.from_keys(keys, 4)
    layer0 = index.keys_for("layers.0")
    assert layer0["linear_attn.in_proj_qkv.weight"] == f"{LAYER}0.linear_attn.in_proj_qkv.weight"
    assert layer0["mlp.up_proj.weight"] == f"{LAYER}0.mlp.up_proj.weight"
    assert layer0["input_layernorm.weight"] == f"{LAYER}0.input_layernorm.weight"
    assert index.keys_for("layers.3")["self_attn.q_proj.weight"] == f"{LAYER}3.self_attn.q_proj.weight"


def test_layer_1_does_not_take_layer_10():
    keys = _base(11)
    keys += [f"{LAYER}1.mlp.up_proj.weight", f"{LAYER}10.mlp.up_proj.weight"]
    index = BonsaiKeyIndex.from_keys(keys, 11)
    assert index.keys_for("layers.1") == {
        "input_layernorm.weight": f"{LAYER}1.input_layernorm.weight",
        "mlp.up_proj.weight": f"{LAYER}1.mlp.up_proj.weight",
    }


def test_vision_keys_are_ignored():
    vision = "vision_tower.pos_embed.weight"
    index = BonsaiKeyIndex.from_keys(_base(2) + [vision], 2)
    assert vision in index.ignored
    assert all(vision not in index.keys_for(c).values() for c in index.components)


def test_errors():
    with pytest.raises(ValueError, match=re.escape("language_model.mtp.x.weight")):
        BonsaiKeyIndex.from_keys(_base(2) + ["language_model.mtp.x.weight"], 2)

    extra_layer = f"{LAYER}2.input_layernorm.weight"
    with pytest.raises(ValueError, match=re.escape(extra_layer)):
        BonsaiKeyIndex.from_keys(_base(2) + [extra_layer], 2)

    without_lm_head = [k for k in _base(2) if "lm_head" not in k]
    with pytest.raises(ValueError, match="lm_head"):
        BonsaiKeyIndex.from_keys(without_lm_head, 2)


def test_real_pack_header():
    pack = real_pack_dir()
    if pack is None:
        pytest.skip("real Bonsai pack not present (set BONSAI_PACK_DIR)")
    with safe_open(str(pack / "model.safetensors"), framework="numpy") as handle:
        keys = list(handle.keys())
    assert len(keys) == 2390
    index = BonsaiKeyIndex.from_keys(keys, 64)
    assert len(index.components) == 67
    for i in range(64):
        assert len(index.keys_for(f"layers.{i}")) == 32
    assert len(index.keys_for("embed")) == 4
    assert len(index.keys_for("lm_head")) == 4
    assert len(index.keys_for("norm")) == 1
    assert len(index.ignored) == 333
    assert sum(len(index.keys_for(c)) for c in index.components) + len(index.ignored) == 2390
