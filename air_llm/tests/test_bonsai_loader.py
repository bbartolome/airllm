import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import mlx.core as mx
from safetensors import safe_open
from safetensors.numpy import load_file, save_file

from airllm.bonsai_mlx.loader import BonsaiWeights

from .bonsai_fixtures import real_pack_dir


def _cfg(n):
    return SimpleNamespace(num_hidden_layers=n)


def _recorder(monkeypatch):
    reads = []
    original = BonsaiWeights._read_tensor

    def counting(self, handle, full_key):
        reads.append(full_key)
        return original(self, handle, full_key)

    monkeypatch.setattr(BonsaiWeights, "_read_tensor", counting)
    return reads


def test_every_tensor_is_bitwise_equal(tiny_pack_dir):
    w = BonsaiWeights.open(tiny_pack_dir, _cfg(8))
    assert len(w.index.components) == 11
    with safe_open(str(w.path), framework="numpy") as ref:
        for c in w.index.components:
            got = w.load(c)
            keys = w.index.keys_for(c)
            assert set(got) == set(keys)
            for local, full in keys.items():
                want = ref.get_tensor(full)
                a = np.array(got[local])
                assert a.dtype == want.dtype, full
                assert a.shape == want.shape, full
                assert a.tobytes() == want.tobytes(), full


def test_stored_dtypes(tiny_pack_dir):
    arr = BonsaiWeights.open(tiny_pack_dir, _cfg(8)).load("layers.0")
    assert arr["linear_attn.in_proj_qkv.weight"].dtype == mx.uint32
    assert arr["linear_attn.in_proj_qkv.scales"].dtype == mx.float16
    assert arr["linear_attn.in_proj_qkv.biases"].dtype == mx.float16
    assert arr["linear_attn.in_proj_qkv.signs"].dtype == mx.float32
    assert arr["linear_attn.A_log"].dtype == mx.float32
    assert arr["linear_attn.conv1d.weight"].dtype == mx.float32
    assert arr["input_layernorm.weight"].dtype == mx.float32


def test_reads_only_the_component(tiny_pack_dir, monkeypatch):
    reads = _recorder(monkeypatch)
    w = BonsaiWeights.open(tiny_pack_dir, _cfg(8))
    assert reads == []
    w.load("layers.3")
    assert len(reads) == 32
    assert sorted(reads) == sorted(w.index.keys_for("layers.3").values())


def test_vision_decoys_are_never_loaded(tiny_pack_dir, monkeypatch):
    reads = _recorder(monkeypatch)
    w = BonsaiWeights.open(tiny_pack_dir, _cfg(8))
    assert sum("vision_tower" in k for k in w.index.ignored) == 2
    for c in w.index.components:
        arr = w.load(c)
        assert not any("vision_tower" in local for local in arr)
    assert not any("vision_tower" in k for k in reads)


def test_bad_signs_raise(tiny_pack_dir, tmp_path):
    key = "language_model.model.layers.0.mlp.down_proj.signs"
    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as ref:
        meta = ref.metadata()
    arrays = load_file(str(tiny_pack_dir / "model.safetensors"))
    bad = arrays[key].copy()
    bad[0] = 0.5
    arrays[key] = bad
    out = tmp_path / "bad_signs"
    out.mkdir()
    save_file(arrays, str(out / "model.safetensors"), metadata=meta)
    w = BonsaiWeights.open(out, _cfg(8))
    with pytest.raises(ValueError, match=re.escape(key)):
        w.load("layers.0")


def test_bad_dtype_raises(tiny_pack_dir, tmp_path):
    key = "language_model.model.layers.0.mlp.gate_proj.weight"
    with safe_open(str(tiny_pack_dir / "model.safetensors"), framework="numpy") as ref:
        meta = ref.metadata()
    arrays = load_file(str(tiny_pack_dir / "model.safetensors"))
    arrays[key] = np.zeros(arrays[key].shape, dtype=np.float16)
    out = tmp_path / "bad_dtype"
    out.mkdir()
    save_file(arrays, str(out / "model.safetensors"), metadata=meta)
    w = BonsaiWeights.open(out, _cfg(8))
    with pytest.raises(ValueError, match=re.escape(key)):
        w.load("layers.0")


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        BonsaiWeights.open(tmp_path, _cfg(8))


def test_real_pack_layer0():
    pack = real_pack_dir()
    if pack is None:
        pytest.skip("real pack absent")
    layers = json.loads((pack / "config.json").read_text())["text_config"]["num_hidden_layers"]
    assert layers == 64
    w = BonsaiWeights.open(pack, _cfg(layers))
    arr = w.load("layers.0")
    assert len(arr) == 32
    assert sum(a.nbytes for a in arr.values()) == 109_990_784
    assert arr["linear_attn.in_proj_qkv.weight"].dtype == mx.uint32
    assert arr["linear_attn.in_proj_qkv.weight"].shape == (10240, 320)
    assert arr["linear_attn.conv1d.weight"].dtype == mx.float32
    assert arr["linear_attn.conv1d.weight"].shape == (10240, 4, 1)
    assert arr["linear_attn.A_log"].dtype == mx.float32
    assert arr["linear_attn.A_log"].shape == (48,)
    assert arr["mlp.down_proj.signs"].dtype == mx.float32
    assert arr["mlp.down_proj.signs"].shape == (17408,)
