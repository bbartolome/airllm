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
LLAMA3_SCALING = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}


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


def _llama3_args(rope_scaling, rope_theta=500000.0):
    from ..airllm.airllm_llama_mlx import ModelArgs
    return ModelArgs(dim=64, n_layers=1, head_dim=16, hidden_dim=128, n_heads=4,
                     n_kv_heads=2, norm_eps=1e-5, vocab_size=128, rope_theta=rope_theta,
                     rope_traditional=False, rope_scaling=rope_scaling)


def _numpy_rope(x, offset, inv):
    """Half-split rotation (dim i pairs with i + d/2) by pos * inv_freq, pos = offset + l."""
    half = x.shape[-1] // 2
    pos = offset + np.arange(x.shape[-2])
    ang = pos[:, None] * np.asarray(inv, dtype=np.float64)[None, :]
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)


def test_llama3_rope_rotation_matches_numpy():
    from ..airllm.airllm_llama_mlx import Attention, llama3_rope_inv_freqs
    inv = llama3_rope_inv_freqs(16, 500000.0, LLAMA3_SCALING)
    x = np.random.default_rng(0).standard_normal((1, 4, 6, 16)).astype(np.float32)
    y = np.array(Attention(_llama3_args(LLAMA3_SCALING)).rope(mx.array(x), offset=5))
    err = np.abs(y - _numpy_rope(x, 5, inv))
    assert err.max() <= 1e-4
    dims = [i for i in range(8) if i >= 1] + [i + 8 for i in range(8) if i >= 1]
    assert err[..., dims].max() <= 1e-4


def test_wrong_inversion_is_detected():
    import mlx.nn as nn
    from ..airllm.airllm_llama_mlx import llama3_rope_inv_freqs
    inv = llama3_rope_inv_freqs(16, 500000.0, LLAMA3_SCALING)
    x = np.random.default_rng(0).standard_normal((1, 4, 6, 16)).astype(np.float32)
    wrong = nn.RoPE(16, traditional=False, freqs=mx.array(inv))
    got = np.array(wrong(mx.array(x), offset=5))
    assert np.abs(got - _numpy_rope(x, 5, inv)).max() > 0.1


def test_llama3_scaling_changes_generation_inputs():
    from ..airllm.airllm_llama_mlx import Attention
    x = mx.array(np.random.default_rng(1).standard_normal((1, 4, 1, 16)).astype(np.float32))
    a = Attention(_llama3_args(LLAMA3_SCALING)).rope(x, offset=200)
    b = Attention(_llama3_args(None)).rope(x, offset=200)
    assert float(mx.max(mx.abs(a - b)).item()) > 1e-3


def test_tiny_model_with_llama3_scaling_generates(tmp_path, monkeypatch):
    use_mlx_persister(monkeypatch)
    path = build_tiny_llama(tmp_path / "tiny", config_overrides={"rope_scaling": {
        "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
        "high_freq_factor": 4.0, "original_max_position_embeddings": 128}})
    model = AirLLMLlamaMlx(str(path))
    assert model.model_args.rope_scaling["rope_type"] == "llama3"
    assert isinstance(model.generate(PROMPT, max_new_tokens=3), str)


def test_unsupported_rope_type_warns():
    import warnings
    from types import SimpleNamespace
    from ..airllm.airllm_llama_mlx import get_model_args_from_config
    cfg = SimpleNamespace(hidden_size=64, intermediate_size=128, num_attention_heads=4,
                          num_key_value_heads=2, num_hidden_layers=2, vocab_size=128,
                          rms_norm_eps=1e-5, rope_theta=10000.0,
                          rope_scaling={"rope_type": "yarn", "factor": 4.0,
                                        "original_max_position_embeddings": 128})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        args = get_model_args_from_config(cfg)
    user = [w for w in caught if issubclass(w.category, UserWarning)]
    assert len(user) == 1
    assert "yarn" in str(user[0].message)
    assert args.rope_scaling is None


def test_llama3_rope_keeps_input_dtype():
    from ..airllm.airllm_llama_mlx import Attention
    y = Attention(_llama3_args(LLAMA3_SCALING)).rope(mx.ones((1, 4, 6, 16)).astype(mx.float16), offset=5)
    assert y.dtype == mx.float16
