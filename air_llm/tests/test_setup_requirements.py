import ast
import pathlib

from packaging.requirements import Requirement

SETUP_PY = pathlib.Path(__file__).resolve().parents[1] / "setup.py"

EXISTING = [
    "tqdm",
    "torch>=2.4",
    "transformers>=4.49,<6",
    "accelerate>=1.0",
    "safetensors",
    "huggingface-hub",
    "scipy",
    "sentencepiece",
]


def _install_requires():
    tree = ast.parse(SETUP_PY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "setup":
            for kw in node.keywords:
                if kw.arg == "install_requires":
                    return ast.literal_eval(kw.value)
    raise AssertionError("no install_requires in setup.py")


def test_mlx_marker():
    reqs = [r for r in _install_requires() if r.startswith("mlx")]
    assert len(reqs) == 1
    marker = Requirement(reqs[0]).marker
    assert marker is not None
    assert marker.evaluate({"sys_platform": "darwin", "platform_machine": "arm64"}) is True
    assert marker.evaluate({"sys_platform": "darwin", "platform_machine": "x86_64"}) is False
    assert marker.evaluate({"sys_platform": "linux", "platform_machine": "aarch64"}) is False


def test_psutil_and_numpy_declared():
    names = {Requirement(r).name for r in _install_requires()}
    assert "psutil" in names and "numpy" in names


def test_existing_requirements_kept():
    reqs = _install_requires()
    for entry in EXISTING:
        assert entry in reqs
