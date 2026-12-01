import json
import os
import subprocess
import sys
import types
from pathlib import Path

import huggingface_hub
import pytest

import airllm.auto_model as auto_model
from airllm.auto_model import AutoModel

MOD = "bmx16_stub_module"
LLAMA_CONFIG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}
AIR_LLM_DIR = Path(__file__).resolve().parents[1]


def _make_stub(built):
    class Stub:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

    return Stub


def _register_stub_module(monkeypatch, cls):
    mod = types.ModuleType(MOD)
    mod.Stub = cls
    monkeypatch.setitem(sys.modules, MOD, mod)


def _use_stub_module(monkeypatch, cls):
    _register_stub_module(monkeypatch, cls)
    monkeypatch.setattr(AutoModel, "get_module_class", lambda *a, **k: (MOD, "Stub"))


def _record_download(monkeypatch, *, result=None, exc=None):
    calls = []

    def fake(repo_id, filename, token=None, **kwargs):
        calls.append((repo_id, filename, token))
        if exc is not None:
            raise exc
        return result

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)
    return calls


def _raising_autoconfig(monkeypatch):
    calls = []

    class RaisingAutoConfig:
        @staticmethod
        def from_pretrained(*args, **kwargs):
            calls.append(args)
            raise OSError("AutoConfig must not be called here")

    monkeypatch.setattr(auto_model, "AutoConfig", RaisingAutoConfig)
    return calls


def _write_config(directory, raw):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw), encoding="utf-8")
    return directory


def _run_child(code):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run(
        [sys.executable, "-c", code], cwd=AIR_LLM_DIR, env=env,
        capture_output=True, text=True, timeout=600,
    )


def test_routes_tiny_pack(monkeypatch, tiny_pack_dir):
    autoconfig_calls = _raising_autoconfig(monkeypatch)
    download_calls = _record_download(monkeypatch, exc=OSError("no network"))

    model = AutoModel.from_pretrained(str(tiny_pack_dir))

    assert type(model).__name__ == "AirLLMBonsaiMlx"
    assert autoconfig_calls == []
    assert download_calls == []


def test_kwargs_are_passed(tiny_pack_dir):
    with pytest.raises(ValueError, match="compression"):
        AutoModel.from_pretrained(str(tiny_pack_dir), compression="4bit")


def test_other_local_models_keep_the_old_path(monkeypatch, tmp_path):
    model_dir = _write_config(tmp_path / "llama", LLAMA_CONFIG)
    built = []
    _use_stub_module(monkeypatch, _make_stub(built))
    download_calls = _record_download(monkeypatch, exc=OSError("must not download"))

    AutoModel.from_pretrained(str(model_dir))

    assert built == [((str(model_dir),), {})]
    assert download_calls == []


def test_repo_id_that_resolves_makes_no_extra_call(monkeypatch):
    built = []
    _use_stub_module(monkeypatch, _make_stub(built))
    download_calls = _record_download(monkeypatch, exc=AssertionError("must not download"))

    AutoModel.from_pretrained("org/name")

    assert built == [(("org/name",), {})]
    assert download_calls == []


def test_repo_id_fallback_routes_bonsai(monkeypatch, tiny_pack_dir):
    import airllm.bonsai_mlx.model as bonsai_model

    def unrecognized(*a, **k):
        raise ValueError("unrecognized")

    monkeypatch.setattr(AutoModel, "get_module_class", unrecognized)
    download_calls = _record_download(monkeypatch, result=str(tiny_pack_dir / "config.json"))
    built = []
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", _make_stub(built))

    AutoModel.from_pretrained("org/name")

    assert built == [(("org/name",), {})]
    assert download_calls == [("org/name", "config.json", None)]


def test_repo_id_fallback_reraises_original(monkeypatch, tmp_path):
    original = ValueError("unrecognized")

    def raise_original(*a, **k):
        raise original

    monkeypatch.setattr(AutoModel, "get_module_class", raise_original)
    built = []
    _register_stub_module(monkeypatch, _make_stub(built))

    # (a) the download fails
    _record_download(monkeypatch, exc=OSError("offline"))
    with pytest.raises(ValueError) as info:
        AutoModel.from_pretrained("org/name")
    assert info.value is original

    # (b) the download returns a llama config
    _write_config(tmp_path, LLAMA_CONFIG)
    _record_download(monkeypatch, result=str(tmp_path / "config.json"))
    with pytest.raises(ValueError) as info:
        AutoModel.from_pretrained("org/name")
    assert info.value is original

    assert built == []


def test_constructor_errors_are_not_caught(monkeypatch):
    class Broken:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("constructor failed")

    _use_stub_module(monkeypatch, Broken)
    download_calls = _record_download(monkeypatch, exc=AssertionError("must not download"))

    with pytest.raises(RuntimeError, match="constructor failed"):
        AutoModel.from_pretrained("org/name")

    assert download_calls == []


def test_macos_branch(monkeypatch, tiny_pack_dir):
    import airllm.bonsai_mlx.model as bonsai_model

    real_bonsai_class = bonsai_model.AirLLMBonsaiMlx
    monkeypatch.setattr(auto_model, "is_on_mac_os", True)
    mlx_built = []
    monkeypatch.setattr(auto_model, "AirLLMLlamaMlx", _make_stub(mlx_built), raising=False)
    arch_calls = []
    arch = {"value": ""}

    def get_architecture(cls, *a, **k):
        arch_calls.append(a)
        if isinstance(arch["value"], Exception):
            raise arch["value"]
        return arch["value"]

    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(get_architecture))

    # (i) an unsupported architecture
    download_calls = _record_download(monkeypatch, exc=OSError("must not download"))
    arch["value"] = "Qwen3_5ForConditionalGeneration"
    with pytest.raises(ValueError, match="not supported on macOS"):
        AutoModel.from_pretrained("org/name")
    assert mlx_built == []

    # (ii) a Llama architecture
    arch["value"] = "LlamaForCausalLM"
    AutoModel.from_pretrained("org/name")
    assert mlx_built == [(("org/name",), {})]

    # (iii) the lookup fails and the download returns the tiny config
    bonsai_built = []
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", _make_stub(bonsai_built))
    arch["value"] = ValueError("unrecognized")
    download_calls.clear()
    _record_download(monkeypatch, result=str(tiny_pack_dir / "config.json"))
    AutoModel.from_pretrained("org/name")
    assert bonsai_built == [(("org/name",), {})]

    # (iv) a local pack: the real class, and no architecture lookup
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", real_bonsai_class)
    arch_calls.clear()
    model = AutoModel.from_pretrained(str(tiny_pack_dir))
    assert type(model).__name__ == "AirLLMBonsaiMlx"
    assert arch_calls == []


def test_missing_mlx_message(monkeypatch, tiny_pack_dir):
    monkeypatch.setitem(sys.modules, "airllm.bonsai_mlx.model", None)

    with pytest.raises(ImportError, match=r"mlx\[cpu\]") as info:
        AutoModel.from_pretrained(str(tiny_pack_dir))

    assert isinstance(info.value.__cause__, ImportError)


def test_auto_model_imports_without_mlx():
    code = r'''
import sys, importlib.util
from pathlib import Path

class _BlockMlx:
    def find_spec(self, name, path=None, target=None):
        if name == "mlx" or name.startswith("mlx."):
            raise ImportError("mlx is blocked")
        return None

sys.meta_path.insert(0, _BlockMlx())
try:
    import mlx.core
except ImportError:
    pass
else:
    raise SystemExit("mlx was not blocked")

src = Path("airllm/auto_model.py").read_text(encoding="utf-8")
for line in src.splitlines():
    if line.startswith(("from .bonsai_mlx.model", "from airllm.bonsai_mlx.model",
                        "import airllm.bonsai_mlx.model")):
        raise SystemExit("top-level import of bonsai_mlx.model: " + line)

spec = importlib.util.spec_from_file_location(
    "bmx16_config", Path("airllm/bonsai_mlx/config.py"))
mod = importlib.util.module_from_spec(spec)
sys.modules["bmx16_config"] = mod
spec.loader.exec_module(mod)
assert mod.BONSAI_MODEL_TYPE == "prism_hadamard_qwen35"
print("ok")
'''
    result = _run_child(code)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_darwin_branch_exports_class():
    lines = Path(auto_model.__file__).with_name("__init__.py").read_text(encoding="utf-8").splitlines()
    line = "    from .bonsai_mlx.model import AirLLMBonsaiMlx"
    assert lines.count(line) == 1
    index = lines.index(line)
    assert lines.index("if is_on_mac_os:") < index < lines.index("else:")


def test_unreadable_local_config_is_not_a_bonsai_pack(monkeypatch, tmp_path):
    model_dir = tmp_path / "broken"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{not json", encoding="utf-8")
    built = []
    _use_stub_module(monkeypatch, _make_stub(built))
    download_calls = _record_download(monkeypatch, exc=AssertionError("must not download"))

    AutoModel.from_pretrained(str(model_dir))

    assert built == [((str(model_dir),), {})]
    assert download_calls == []


def test_local_lookup_failure_never_downloads(monkeypatch, tmp_path):
    model_dir = _write_config(tmp_path / "llama", LLAMA_CONFIG)
    original = ValueError("unrecognized")

    def raise_original(*a, **k):
        raise original

    monkeypatch.setattr(AutoModel, "get_module_class", raise_original)
    download_calls = _record_download(monkeypatch, exc=AssertionError("must not download"))

    with pytest.raises(ValueError) as info:
        AutoModel.from_pretrained(str(model_dir))

    assert info.value is original
    assert download_calls == []


def test_auto_model_module_imports_without_mlx():
    code = r'''
import sys
for name in ("mlx", "mlx.core", "mlx.nn"):
    sys.modules[name] = None
import airllm.auto_model
print("ok")
'''
    result = _run_child(code)
    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout
