"""Tiny random Llama checkpoint through the MLX class on Linux (LMX-01).

These tests pin today's behaviour. They assert types, shapes, ranges and equal
token ids, never numeric token values or generated strings: the six-word
vocabulary decodes almost every id to "".
"""

import itertools

import numpy as np
import pytest

pytest.importorskip("mlx.core")

import mlx.core as mx  # noqa: E402

from ..airllm.airllm_llama_mlx import AirLLMLlamaMlx  # noqa: E402
from ..airllm.persist import model_persister as persist_module  # noqa: E402
from ..airllm.persist.mlx_model_persister import MlxModelPersister  # noqa: E402
from .mlx_llama_fixtures import build_tiny_llama, use_mlx_persister  # noqa: E402

PROMPT = np.array([[1, 3, 4]])
SPLIT_FILES = ["model.embed_tokens", "model.layers.0", "model.layers.1", "model.norm", "lm_head"]


@pytest.fixture
def tiny_dir(tmp_path, monkeypatch):
    use_mlx_persister(monkeypatch)
    return build_tiny_llama(tmp_path / "tiny")


def _ids(model, n=3):
    """The first n greedy token ids of model_generate, as Python ints."""
    items = itertools.islice(model.model_generate(mx.array([[1, 3, 4]])), n)
    return [int(item.item()) for item in items]


def test_generate_returns_text(tiny_dir):
    text = AirLLMLlamaMlx(str(tiny_dir)).generate(PROMPT, max_new_tokens=3)
    assert isinstance(text, str)


def test_model_generate_yields_tokens(tiny_dir):
    model = AirLLMLlamaMlx(str(tiny_dir))
    items = list(itertools.islice(model.model_generate(mx.array([[1, 3, 4]])), 3))
    assert len(items) == 3
    for item in items:
        assert isinstance(item, mx.array)
        assert item.shape == (1,)
        assert 0 <= int(item.item()) < 128


def test_generation_is_deterministic(tiny_dir):
    first = _ids(AirLLMLlamaMlx(str(tiny_dir)))
    second = _ids(AirLLMLlamaMlx(str(tiny_dir)))
    assert len(first) == 3
    assert first == second


def test_split_files_exist(tiny_dir):
    AirLLMLlamaMlx(str(tiny_dir))
    split = tiny_dir / "splitted_model"
    for name in SPLIT_FILES:
        assert (split / f"{name}.mlx.npz").exists(), name
        assert (split / f"{name}.mlx.done").exists(), name


def test_missing_max_new_tokens_raises_today(tiny_dir):
    # Pins fault L11 of docs/apple-silicon-limitations.md. LMX-05 replaces this test by name.
    model = AirLLMLlamaMlx(str(tiny_dir))
    with pytest.raises(TypeError):
        model.generate(PROMPT)


def test_persister_patch_is_undone():
    before = persist_module.model_persister
    with pytest.MonkeyPatch.context() as mp:
        use_mlx_persister(mp)
        assert isinstance(persist_module.model_persister, MlxModelPersister)
    assert persist_module.model_persister is before
