"""Tests of the lazy exports of airllm.bonsai_mlx (BMX-23)."""

import importlib
import pathlib
import subprocess
import sys
import types

import pytest

import airllm.bonsai_mlx as bonsai_mlx

PACKAGE_DIR = pathlib.Path(bonsai_mlx.__file__).parent

# The table "Package layout" of modules/bonsai-mlx.md, written out again. The tests do not read _EXPORTS for it.
EXPECTED = {
    "config": ["BONSAI_MODEL_TYPE", "BonsaiConfig", "read_raw_config", "is_bonsai_config", "load_bonsai_config"],
    "keymap": ["component_names", "component_prefix", "BonsaiKeyIndex"],
    "loader": ["BonsaiWeights"],
    "hadamard": ["hadamard_transform", "HadamardQuantizedLinear", "make_linear", "HadamardQuantizedEmbedding"],
    "rope": ["rope_inv_freq", "apply_partial_rope"],
    "attention": ["BonsaiAttention"],
    "gated_delta": ["compute_g_beta", "gated_delta_step", "gated_delta_sequential",
                    "gated_delta_chunked", "gated_delta_update"],
    "gdn": ["BonsaiGatedRMSNorm", "BonsaiGatedDeltaNet"],
    "block": ["BonsaiMLP", "BonsaiDecoderLayer"],
    "cache": ["BonsaiCache", "make_cache"],
    "sampling": ["GenerationDefaults", "load_generation_defaults", "sample_next"],
    "source": ["resolve_pack_dir"],
    "model": ["AirLLMBonsaiMlx"],
}


def test_import_is_lazy():
    # A fresh interpreter loads the file by path: no parent package, no submodule, no mlx.
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('airllm.bonsai_mlx', sys.argv[1],"
        " submodule_search_locations=[sys.argv[2]])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(sorted(k for k in sys.modules if k.startswith('mlx') or k.startswith('airllm.bonsai_mlx.')))\n"
    )
    init = PACKAGE_DIR / "__init__.py"
    out = subprocess.run([sys.executable, "-c", code, str(init), str(PACKAGE_DIR)],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_export_table():
    names = sorted(name for group in EXPECTED.values() for name in group)
    assert len(names) == 32
    assert bonsai_mlx.__all__ == names
    assert bonsai_mlx._EXPORTS == {name: mod for mod, group in EXPECTED.items() for name in group}


def test_name_resolves_to_its_module(monkeypatch):
    config = types.ModuleType("airllm.bonsai_mlx.config")
    config.BonsaiConfig = object()
    sampling = types.ModuleType("airllm.bonsai_mlx.sampling")
    sampling.sample_next = object()
    monkeypatch.setitem(sys.modules, "airllm.bonsai_mlx.config", config)
    monkeypatch.setitem(sys.modules, "airllm.bonsai_mlx.sampling", sampling)
    assert bonsai_mlx.BonsaiConfig is config.BonsaiConfig
    assert bonsai_mlx.sample_next is sampling.sample_next
    assert "BonsaiConfig" not in vars(bonsai_mlx)  # not stored: D6


def test_unknown_name():
    with pytest.raises(AttributeError):
        bonsai_mlx.nope


def test_every_export_resolves_when_its_module_exists():
    for name, module in bonsai_mlx._EXPORTS.items():
        if not (PACKAGE_DIR / f"{module}.py").exists():
            continue  # the owning unit is not merged yet: skipped by missing file
        submodule = importlib.import_module(f"airllm.bonsai_mlx.{module}")
        assert getattr(bonsai_mlx, name) is getattr(submodule, name), name
