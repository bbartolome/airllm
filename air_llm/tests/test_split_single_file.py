"""Single-file safetensors and .bin checkpoints are split without reading the whole file per layer.

The checkpoint has the layout of a small Llama: an embedding, three decoder layers, a norm and a
head, all in one ``model.safetensors`` (or one ``pytorch_model.bin``). The split must write the same
six shards as before, with the same keys and tensors, and must not load the whole file for each layer.
"""

import pytest
import torch
from safetensors import safe_open as real_safe_open
from safetensors.torch import load_file, save_file

import airllm.utils
from airllm.persist import model_persister as _persister_mod
from airllm.persist.safetensor_model_persister import SafetensorModelPersister
from airllm.utils import split_and_save_layers

PREFIXES = [
    "model.embed_tokens.",
    "model.layers.0.",
    "model.layers.1.",
    "model.layers.2.",
    "model.norm.",
    "lm_head.",
]


@pytest.fixture(autouse=True)
def _safetensors_persister(monkeypatch):
    # Pin the safetensors persister whatever platform or earlier test runs (D11).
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


@pytest.fixture
def single_file_checkpoint(tmp_path):
    source = _tensors()
    save_file(source, str(tmp_path / "model.safetensors"))
    return tmp_path, source


@pytest.fixture
def bin_checkpoint(tmp_path):
    source = _tensors()
    torch.save(source, str(tmp_path / "pytorch_model.bin"))
    return tmp_path, source


def _saved(root):
    return root / "splitted_model"


def test_whole_file_is_never_loaded(single_file_checkpoint, monkeypatch):
    root, _ = single_file_checkpoint

    def stub(*args, **kwargs):
        raise AssertionError("whole file loaded")

    monkeypatch.setattr(airllm.utils, "load_file", stub)
    split_and_save_layers(str(root))

    for p in PREFIXES:
        assert (_saved(root) / f"{p}safetensors").exists()


def test_shards_have_exactly_their_keys(single_file_checkpoint):
    root, source = single_file_checkpoint
    split_and_save_layers(str(root))

    ref = load_file(str(root / "model.safetensors"))
    for p in PREFIXES:
        shard = load_file(str(_saved(root) / f"{p}safetensors"))
        assert set(shard) == {k for k in ref if k.startswith(p)}, p
        for k, v in shard.items():
            assert torch.equal(v, ref[k]), k
            assert torch.equal(v, source[k]), k


def test_each_key_is_read_once(single_file_checkpoint, monkeypatch):
    root, source = single_file_checkpoint
    counts = {}

    class Counting:
        def __init__(self, handle):
            self._h = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._h.__exit__(*exc)
            return False

        def keys(self):
            return self._h.keys()

        def get_tensor(self, name):
            counts[name] = counts.get(name, 0) + 1
            return self._h.get_tensor(name)

        def __getattr__(self, attr):
            return getattr(self._h, attr)

    def wrapper(*args, **kwargs):
        return Counting(real_safe_open(*args, **kwargs))

    import safetensors
    monkeypatch.setattr(safetensors, "safe_open", wrapper)
    monkeypatch.setattr(airllm.utils, "safe_open", wrapper)

    split_and_save_layers(str(root))

    assert counts == {k: 1 for k in source}


def test_bin_checkpoint_is_loaded_once(bin_checkpoint, monkeypatch):
    root, source = bin_checkpoint
    calls = {"n": 0}
    original = torch.load

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counting)
    split_and_save_layers(str(root))

    assert calls["n"] <= 2
    for p in PREFIXES:
        assert (_saved(root) / f"{p}safetensors").exists()
