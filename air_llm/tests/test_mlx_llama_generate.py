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


def test_default_max_new_tokens(tiny_dir):
    # L11: without max_new_tokens the default is 20, the README quick-start value
    model = AirLLMLlamaMlx(str(tiny_dir))
    calls = _recorded_generate(model)
    assert isinstance(model.generate(PROMPT), str)
    assert len(calls[0][1]) == 20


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


BIAS_FLAGS = {"attention_bias": True, "mlp_bias": True}


def _bias_args(attention_bias=False, mlp_bias=False):
    from ..airllm.airllm_llama_mlx import ModelArgs
    return ModelArgs(dim=64, n_layers=1, head_dim=16, hidden_dim=128, n_heads=4,
                     n_kv_heads=2, norm_eps=1e-5, vocab_size=128, rope_theta=10000.0,
                     rope_traditional=False, rope_scaling=None,
                     attention_bias=attention_bias, mlp_bias=mlp_bias)


def _bias_tensors(value):
    """Bias tensors of the tiny Llama (two layers), all equal to value. Shapes from TINY_LLAMA_CONFIG."""
    import torch
    shapes = {"self_attn.q_proj": 64, "self_attn.k_proj": 32, "self_attn.v_proj": 32,
              "self_attn.o_proj": 64, "mlp.gate_proj": 128, "mlp.up_proj": 128, "mlp.down_proj": 64}
    return {f"model.layers.{i}.{name}.bias": torch.full((n,), value)
            for i in range(2) for name, n in shapes.items()}


def _block0_output(path, x):
    from ..airllm.airllm_llama_mlx import TransformerBlock
    from ..airllm.persist import ModelPersister
    model = AirLLMLlamaMlx(str(path))
    block = TransformerBlock(args=model.model_args)
    # ["layers"][0] is read directly here, not through _layer_weights
    block.update(ModelPersister.get_model_persister().load_model("model.layers.0", model.checkpoint_path)["layers"][0])
    out, _ = block(x)
    return np.array(out.astype(mx.float32))


def test_modules_have_bias_when_flag_set():
    from ..airllm.airllm_llama_mlx import Attention, FeedForward
    attn, ff = Attention(_bias_args(True, True)), FeedForward(_bias_args(True, True))
    for name in ["wq", "wk", "wv", "wo"]:
        assert "bias" in getattr(attn, name), name
    for name in ["w1", "w2", "w3"]:
        assert "bias" in getattr(ff, name), name
    attn, ff = Attention(_bias_args()), FeedForward(_bias_args())
    for name in ["wq", "wk", "wv", "wo"]:
        assert "bias" not in getattr(attn, name), name
    for name in ["w1", "w2", "w3"]:
        assert "bias" not in getattr(ff, name), name


def test_attention_bias_matches_numpy():
    from ..airllm.airllm_llama_mlx import Attention, FeedForward
    rng = np.random.default_rng(2)
    attn = Attention(_bias_args(attention_bias=True))
    W = rng.standard_normal((64, 64)).astype(np.float32)
    b = rng.standard_normal((64,)).astype(np.float32)
    attn.wq.update({"weight": mx.array(W), "bias": mx.array(b)})
    x = rng.standard_normal((1, 1, 64)).astype(np.float32)
    got = np.array(attn.wq(mx.array(x)))
    assert np.abs(got - (x @ W.T + b)).max() <= 1e-4

    ff = FeedForward(_bias_args(mlp_bias=True))
    W1 = rng.standard_normal((128, 64)).astype(np.float32)
    b1 = rng.standard_normal((128,)).astype(np.float32)
    ff.w1.update({"weight": mx.array(W1), "bias": mx.array(b1)})
    got1 = np.array(ff.w1(mx.array(x)))
    assert np.abs(got1 - (x @ W1.T + b1)).max() <= 1e-4


def test_bias_changes_output(tmp_path, monkeypatch):
    use_mlx_persister(monkeypatch)
    x = mx.array(np.random.default_rng(3).standard_normal((1, 3, 64)).astype(np.float16))
    zero = build_tiny_llama(tmp_path / "zero", config_overrides=BIAS_FLAGS, extra_tensors=_bias_tensors(0.0))
    half = build_tiny_llama(tmp_path / "half", config_overrides=BIAS_FLAGS, extra_tensors=_bias_tensors(0.5))
    assert np.abs(_block0_output(zero, x) - _block0_output(half, x)).max() > 1e-2


def test_tiny_model_with_bias_generates(tmp_path, monkeypatch):
    use_mlx_persister(monkeypatch)
    path = build_tiny_llama(tmp_path / "tiny", config_overrides=BIAS_FLAGS, extra_tensors=_bias_tensors(0.5))
    assert isinstance(AirLLMLlamaMlx(str(path)).generate(PROMPT, max_new_tokens=3), str)


def _counted_loads(monkeypatch):
    """Count the calls to the persister's load_model from now on (a shard read)."""
    from ..airllm.persist import ModelPersister
    persister = ModelPersister.get_model_persister()
    loads = []
    original = persister.load_model

    def counting(*args, **kwargs):
        loads.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(persister, "load_model", counting)
    return loads


def _recorded_generate(model):
    """Wrap model.model_generate. Each call appends (shape of x, token ids yielded) to the list returned."""
    calls = []
    original = model.model_generate

    def wrapper(x, **kwargs):
        ids = []
        calls.append((tuple(x.shape), ids))
        for tok in original(x, **kwargs):
            ids.append(int(tok.item()))
            yield tok

    model.model_generate = wrapper
    return calls


def _prefill_records(model, monkeypatch):
    """One prefill token. Per layer call: dtype of x, dtype of the mask, dtype of the cache keys, finiteness."""
    from ..airllm.airllm_llama_mlx import TransformerBlock
    records = []
    original = TransformerBlock.__call__

    def wrapper(self, x, mask=None, cache=None):
        out, c = original(self, x, mask=mask, cache=cache)
        records.append({"x": x.dtype, "mask": None if mask is None else mask.dtype,
                        "cache": c[0].dtype, "finite": bool(mx.isfinite(out).all().item())})
        return out, c

    monkeypatch.setattr(TransformerBlock, "__call__", wrapper)
    list(itertools.islice(model.model_generate(mx.array([[1, 3, 4]])), 1))
    return records


def test_mask_has_weight_dtype(tiny_dir, monkeypatch):
    # L3: the prefill mask has the dtype of the loaded embedding (float16), not the default float32
    records = _prefill_records(AirLLMLlamaMlx(str(tiny_dir)), monkeypatch)
    masks = [r["mask"] for r in records if r["mask"] is not None]
    assert len(masks) == 2
    assert all(m == mx.float16 for m in masks)


def test_residual_stream_stays_float16(tiny_dir, monkeypatch):
    # L3: x entering layer 1 is float16; the cache of every layer is float16 (DAM-06 step 1)
    records = _prefill_records(AirLLMLlamaMlx(str(tiny_dir)), monkeypatch)
    assert records[1]["x"] == mx.float16
    assert [r["cache"] for r in records] == [mx.float16, mx.float16]
    assert all(r["finite"] for r in records)


def test_one_dimensional_input(tiny_dir):
    # L4: a 1-D prompt is one row; the text and the ids equal those of the 2-D prompt
    model = AirLLMLlamaMlx(str(tiny_dir))
    calls = _recorded_generate(model)
    text_1d = model.generate(np.array([1, 3, 4]), max_new_tokens=3)
    text_2d = model.generate(np.array([[1, 3, 4]]), max_new_tokens=3)
    assert text_1d == text_2d
    (shape_1d, ids_1d), (shape_2d, ids_2d) = calls
    assert shape_1d == shape_2d == (1, 3)
    assert ids_1d == ids_2d and len(ids_1d) == 3


def test_invalid_max_new_tokens(tiny_dir, monkeypatch):
    # L11: a value that is not an int >= 1 raises ValueError before any shard is read
    model = AirLLMLlamaMlx(str(tiny_dir))
    loads = _counted_loads(monkeypatch)
    for bad in (0, -1, None, True, 2.5, "3"):
        with pytest.raises(ValueError):
            model.generate(PROMPT, max_new_tokens=bad)
    assert loads == []


def test_compression_raises_before_split(tiny_dir):
    # P14: compression needs CUDA; the class refuses it before any split writes a shard
    with pytest.raises(ValueError):
        AirLLMLlamaMlx(str(tiny_dir), compression="4bit")
    assert not (tiny_dir / "splitted_model.4bit").exists()
    assert not (tiny_dir / "splitted_model").exists()


def test_device_and_dtype_warn(tiny_dir):
    # L8: device and dtype have no effect; each given argument gives one UserWarning, the defaults none
    import warnings

    def ignored_warnings(**kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            AirLLMLlamaMlx(str(tiny_dir), **kwargs)
        return [str(w.message) for w in caught
                if issubclass(w.category, UserWarning) and str(w.message).startswith("AirLLMLlamaMlx ignores")]

    device = ignored_warnings(device="cuda:0")
    assert len(device) == 1 and device[0].startswith("AirLLMLlamaMlx ignores device")
    dtype = ignored_warnings(dtype="float16")
    assert len(dtype) == 1 and dtype[0].startswith("AirLLMLlamaMlx ignores dtype")
    assert ignored_warnings() == []


def test_default_device_is_none():
    import inspect
    assert inspect.signature(AirLLMLlamaMlx.__init__).parameters["device"].default is None


def test_layer_weights_helper():
    from ..airllm.airllm_llama_mlx import _layer_weights
    assert _layer_weights({"layers": [{}, {"w": "B"}]}, 1) == {"w": "B"}
    assert _layer_weights({"layers": [{"w": "S"}]}, 5) == {"w": "S"}
    assert _layer_weights({"layers": {"3": {"w": "D"}}}, 3) == {"w": "D"}
    # an empty entry at the index falls back to the only non-empty entry
    assert _layer_weights({"layers": [{"w": "A"}, {}]}, 1) == {"w": "A"}


def test_layer_weights_matches_loaded_shard(tiny_dir):
    # X1 (plan addition): for a shard written by the split, the helper returns the entry that ["layers"][1] gives
    from ..airllm.airllm_llama_mlx import _layer_weights
    from ..airllm.persist import ModelPersister
    model = AirLLMLlamaMlx(str(tiny_dir))
    loaded = ModelPersister.get_model_persister().load_model("model.layers.1", model.checkpoint_path)
    assert _layer_weights(loaded, 1) is loaded["layers"][1]
