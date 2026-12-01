import builtins
import pathlib
import subprocess
import sys
import warnings

import pytest

import airllm
import airllm._exports as exports

AIR_LLM = pathlib.Path(__file__).resolve().parents[1]
CORE = ("AirLLMBaseModel", "AutoModel", "split_and_save_layers", "NotEnoughSpaceException")
OPTIONAL = ("AirLLMLlama2", "AirLLMChatGLM", "AirLLMQWen", "AirLLMQWen2", "AirLLMBaichuan",
            "AirLLMInternLM", "AirLLMMistral", "AirLLMMixtral", "AirLLMKimiK3", "AirLLMQwen3_5",
            "AirLLMQwen4Exp", "AirLLMLoRA", "AirLLMLoRAQwen4Exp")
CHILD = """
import platform
import sys

sys.platform = "darwin"
platform.machine = lambda: "arm64"

import importlib.machinery
import types


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    module.__file__ = "/nonexistent/" + name + ".py"
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    sys.modules[name] = module
    return module


stub("_scproxy", _get_proxy_settings=lambda: {}, _get_proxies=lambda: {})
stub("ctypes.macholib")
stub("ctypes.macholib.dyld", dyld_find=lambda name: name)
stub("psutil").__getattr__ = lambda name: (lambda *args, **kwargs: 0)
import airllm
assert airllm.persist.model_persister.model_persister is None
assert airllm.auto_model.is_on_mac_os is True
print(airllm.AirLLMBaseModel.__name__, airllm.AirLLMLlama2.__name__, airllm.AirLLMLoRA.__name__,
      airllm.AirLLMLlamaMlx.__name__, airllm.AutoModel.__name__)
"""


def test_darwin_branch_imports_torch_classes():
    pytest.importorskip("mlx.core")
    proc = subprocess.run([sys.executable, "-c", CHILD], cwd=AIR_LLM, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    names = proc.stdout.split()
    assert names == ["AirLLMBaseModel", "AirLLMLlama2", "AirLLMLoRA", "AirLLMLlamaMlx", "AutoModel"]


def test_linux_exports_unchanged():
    code = "import airllm\nfor n in %r:\n    assert hasattr(airllm, n), n\n" % (CORE + OPTIONAL,)
    proc = subprocess.run([sys.executable, "-c", code], cwd=AIR_LLM, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-1500:]


def test_both_branches_call_the_export():
    lines = (AIR_LLM / "airllm" / "__init__.py").read_text(encoding="utf-8").splitlines()
    call = "export_torch_classes(globals(), __name__)"
    i_if, i_else = lines.index("if is_on_mac_os:"), lines.index("else:")
    inside = [i for i, l in enumerate(lines) if call in l and i_if < i < i_else]
    after = [i for i, l in enumerate(lines) if call in l and i > i_else]
    assert len(inside) == 1 and len(after) == 1
    assert sum(call in l for l in lines) == 2
    llama = [i for i, l in enumerate(lines) if l == "    from .airllm_llama_mlx import AirLLMLlamaMlx"]
    assert len(llama) == 1 and i_if < llama[0] < i_else


def test_from_import_works():
    proc = subprocess.run([sys.executable, "-c",
                           "from airllm import AutoModel, AirLLMBaseModel, split_and_save_layers, NotEnoughSpaceException"],
                          cwd=AIR_LLM, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_export_function_fills_a_namespace():
    ns = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exports.export_torch_classes(ns, "airllm")
    for name in CORE + OPTIONAL:
        assert name in ns, name
    for name in OPTIONAL:
        assert not hasattr(exports, name), name


def test_failing_optional_class_warns():
    real = builtins.__import__

    def fake(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "airllm.airllm_chatglm":
            raise ImportError("blocked for the test")
        return real(name, globals, locals, fromlist, level)

    ns = {}
    builtins.__import__ = fake
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exports.export_torch_classes(ns, "airllm")
    finally:
        builtins.__import__ = real
    msgs = [str(w.message) for w in caught]
    assert len(msgs) == 1 and "AirLLMChatGLM" in msgs[0]
    assert "AirLLMBaseModel" in ns
