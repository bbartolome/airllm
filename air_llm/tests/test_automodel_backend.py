import sys
import types

import huggingface_hub
import pytest

import airllm.auto_model as auto_model
from airllm.auto_model import AutoModel

MOD = "mtc05_stub_module"
LLAMA = "LlamaForCausalLM"
QWEN35 = "Qwen3_5ForConditionalGeneration"


def _make_stub(built):
    class Stub:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

    return Stub


def _fail(*args, **kwargs):
    raise AssertionError("must not be called")


def _no_download(monkeypatch):
    # Every test is offline. _is_bonsai_repo swallows errors, so a download shows up as a failed
    # assertion or as the wrong error type, never as a network call.
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fail)


def _use_stub_module(monkeypatch, cls):
    mod = types.ModuleType(MOD)
    mod.Stub = cls
    monkeypatch.setitem(sys.modules, MOD, mod)
    monkeypatch.setattr(AutoModel, "get_module_class", lambda *a, **k: (MOD, "Stub"))


def _fixed_arch(monkeypatch, value):
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(lambda cls, *a, **k: value))


def _macos(monkeypatch, mlx_built):
    monkeypatch.setattr(auto_model, "is_on_mac_os", True)
    monkeypatch.setattr(auto_model, "AirLLMLlamaMlx", _make_stub(mlx_built), raising=False)


def test_macos_torch_backend_skips_gate(monkeypatch):
    mlx_built, built = [], []
    _macos(monkeypatch, mlx_built)
    _no_download(monkeypatch)
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(_fail))
    _use_stub_module(monkeypatch, _make_stub(built))

    AutoModel.from_pretrained("org/name", backend="torch")

    assert built == [(("org/name",), {})]
    assert mlx_built == []


def test_macos_default_is_unchanged(monkeypatch):
    mlx_built, built = [], []
    _macos(monkeypatch, mlx_built)
    _no_download(monkeypatch)
    _use_stub_module(monkeypatch, _make_stub(built))  # the same patches as the first test

    _fixed_arch(monkeypatch, LLAMA)
    AutoModel.from_pretrained("org/name")
    AutoModel.from_pretrained("org/name", backend=None)
    AutoModel.from_pretrained("org/name", backend="mlx")
    assert mlx_built == [(("org/name",), {})] * 3

    _fixed_arch(monkeypatch, QWEN35)
    with pytest.raises(ValueError) as info:
        AutoModel.from_pretrained("org/name", backend=None)
    assert 'backend="torch"' in str(info.value)
    assert "not supported on macOS" in str(info.value)  # the gate's text is kept
    assert len(mlx_built) == 3
    assert built == []  # the torch stub is never reached without backend="torch"


def test_invalid_value_before_any_lookup(monkeypatch, tiny_pack_dir):
    _no_download(monkeypatch)
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(_fail))
    monkeypatch.setattr(AutoModel, "get_module_class", _fail)
    monkeypatch.setattr(auto_model, "_is_local_bonsai_pack", _fail)
    for mac in (False, True):
        monkeypatch.setattr(auto_model, "is_on_mac_os", mac)
        for path in ("org/name", str(tiny_pack_dir)):
            with pytest.raises(ValueError):
                AutoModel.from_pretrained(path, backend="x")


def test_linux_backends(monkeypatch):
    assert auto_model.is_on_mac_os is False  # the unpatched Linux host
    _no_download(monkeypatch)
    built = []
    _use_stub_module(monkeypatch, _make_stub(built))

    AutoModel.from_pretrained("org/name", backend="torch")
    AutoModel.from_pretrained("org/name")
    assert built == [(("org/name",), {})] * 2

    with pytest.raises(ValueError):
        AutoModel.from_pretrained("org/name", backend="mlx")
    assert len(built) == 2


def test_bonsai_pack_path_and_backend(monkeypatch, tiny_pack_dir):
    import airllm.bonsai_mlx.model as bonsai_model

    built = []
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", _make_stub(built))
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(_fail))
    _no_download(monkeypatch)
    path = str(tiny_pack_dir)
    for mac in (False, True):
        monkeypatch.setattr(auto_model, "is_on_mac_os", mac)
        with pytest.raises(ValueError, match="MLX"):
            AutoModel.from_pretrained(path, backend="torch")
        AutoModel.from_pretrained(path, backend="mlx")
        AutoModel.from_pretrained(path)
    assert built == [((path,), {})] * 4


def test_bonsai_repo_id_and_backend(monkeypatch, tiny_pack_dir):
    import airllm.bonsai_mlx.model as bonsai_model

    lookups, downloads, built = [], [], []

    def unrecognized(*args, **kwargs):
        lookups.append(args)
        raise ValueError("unrecognized")

    def config_download(repo_id, filename, token=None, **kwargs):
        downloads.append((repo_id, filename))
        return str(tiny_pack_dir / "config.json")

    monkeypatch.setattr(AutoModel, "get_module_class", unrecognized)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", config_download)
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", _make_stub(built))

    AutoModel.from_pretrained("org/name", backend="mlx")
    AutoModel.from_pretrained("org/name")
    assert built == [(("org/name",), {})] * 2
    assert len(lookups) == 2

    with pytest.raises(ValueError, match="MLX"):
        AutoModel.from_pretrained("org/name", backend="torch")
    assert len(lookups) == 3  # the lookup ran before the check
    assert len(built) == 2

    monkeypatch.setattr(auto_model, "is_on_mac_os", True)
    with pytest.raises(ValueError, match="MLX"):
        AutoModel.from_pretrained("org/name", backend="torch")
    assert len(lookups) == 4
    assert len(downloads) == len(lookups)  # the config.json fallback runs only after a failed lookup
    assert len(built) == 2
