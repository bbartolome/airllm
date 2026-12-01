"""The split reads the safetensors index before the .bin index, and the first download skips weight files.

Covers L6 (index order) and L7 (ignore list) of docs/apple-silicon-limitations.md. No network: the
Hub download is stubbed, and every test writes only under pytest's tmp_path.
"""

import json

import huggingface_hub
import pytest
import torch
from safetensors.torch import load_file, save_file

from airllm.persist import model_persister as _persister_mod
from airllm.persist.safetensor_model_persister import SafetensorModelPersister
from airllm.utils import find_or_create_local_splitted_path, split_and_save_layers

PREFIXES = [
    "model.embed_tokens.",
    "model.layers.0.",
    "model.layers.1.",
    "model.layers.2.",
    "model.norm.",
    "lm_head.",
]

SHARD = "model-00001-of-00001.safetensors"
BIN_SHARD = "pytorch_model-00001-of-00001.bin"


@pytest.fixture(autouse=True)
def _safetensors_persister(monkeypatch):
    # Pin the safetensors persister whatever platform or earlier test runs (as LMX-07 D11).
    monkeypatch.setattr(_persister_mod, "model_persister", SafetensorModelPersister())


def _tensors():
    g = torch.Generator().manual_seed(0)

    def t(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float32)

    out = {
        "model.embed_tokens.weight": t(16, 8),
        "model.norm.weight": t(8),
        "lm_head.weight": t(16, 8),
    }
    for i in range(3):
        out[f"model.layers.{i}.self_attn.q_proj.weight"] = t(8, 8)
        out[f"model.layers.{i}.input_layernorm.weight"] = t(8)
    return out


def _write_index(path, name, source, shard):
    weight_map = {k: shard for k in source}
    (path / name).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))


def _saved(root):
    return root / "splitted_model"


def test_safetensors_index_wins(tmp_path, monkeypatch):
    source = _tensors()
    save_file(source, str(tmp_path / SHARD))
    _write_index(tmp_path, "model.safetensors.index.json", source, SHARD)
    # The .bin index names a shard that is not written. It must never be read.
    _write_index(tmp_path, "pytorch_model.bin.index.json", source, BIN_SHARD)

    loads = []

    def boom(*a, **k):
        loads.append(a)
        raise AssertionError("torch.load called")

    monkeypatch.setattr(torch, "load", boom)
    split_and_save_layers(str(tmp_path))

    assert loads == []
    for p in PREFIXES:
        assert (_saved(tmp_path) / f"{p}safetensors").exists(), p


def test_bin_index_still_works_alone(tmp_path):
    source = _tensors()
    torch.save(source, str(tmp_path / BIN_SHARD))
    _write_index(tmp_path, "pytorch_model.bin.index.json", source, BIN_SHARD)

    split_and_save_layers(str(tmp_path))

    for p in PREFIXES:
        shard = _saved(tmp_path) / f"{p}safetensors"
        assert shard.exists(), p
        got = load_file(str(shard))
        for k, v in got.items():
            assert torch.equal(v, source[k]), k


def test_ignore_patterns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    source = _tensors()
    cache = tmp_path / "cache"
    cache.mkdir()
    save_file(source, str(cache / SHARD))
    _write_index(cache, "model.safetensors.index.json", source, SHARD)

    calls = []

    def fake(*args, **kwargs):
        calls.append((args, kwargs))
        return str(cache)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    find_or_create_local_splitted_path("org/name")

    assert calls[0][0][0] == "org/name"
    assert set(['*.safetensors', '*.bin', '*.pth', 'original/*']) <= set(calls[0][1]["ignore_patterns"])
    assert len(calls) == 1
    assert (cache / "splitted_model" / "model.embed_tokens.safetensors").exists()
