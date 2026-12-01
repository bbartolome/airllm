import gc

import mlx.core as mx
import pytest
from mlx import nn

from airllm.bonsai_mlx.block import BonsaiDecoderLayer
from airllm.bonsai_mlx.hadamard import HadamardQuantizedEmbedding, HadamardQuantizedLinear
from airllm.bonsai_mlx.keymap import component_names
from airllm.bonsai_mlx.model import AirLLMBonsaiMlx

from .bonsai_fixtures import EOS_IDS

NUM_LAYERS = 8
COMPONENTS = ["embed"] + [f"layers.{i}" for i in range(NUM_LAYERS)] + ["norm", "lm_head"]


@pytest.fixture(scope="module")
def model(tiny_pack_dir):
    return AirLLMBonsaiMlx(tiny_pack_dir)


def _argmax_token(logits):
    return int(mx.argmax(logits[0]).item())


def _max_abs(a, b):
    return float(mx.max(mx.abs(a - b)).item())


def test_prefill_logits(model):
    cache = model.make_cache()
    logits = model.forward(mx.array([[1, 2, 3, 4, 5]]), cache)
    assert logits.shape == (1, 248320)
    assert logits.dtype == mx.float32
    assert bool(mx.all(mx.isfinite(logits)).item())
    assert cache.offset == 5
    assert cache.layers[0][0].shape == (1, 3, 1792)
    assert cache.layers[0][1].shape == (1, 6, 256, 64)
    assert cache.layers[3][0].shape == (1, 2, 5, 128)
    assert cache.layers[3][1].shape == (1, 2, 5, 128)


def test_decode_step_equals_longer_prefill(model):
    cache = model.make_cache()
    model.forward(mx.array([[1, 2, 3, 4, 5]]), cache)
    step = model.forward(mx.array([[6]]), cache)

    ref_cache = model.make_cache()
    ref = model.forward(mx.array([[1, 2, 3, 4, 5, 6]]), ref_cache)

    assert _argmax_token(step) == _argmax_token(ref)
    assert _max_abs(step, ref) <= 1e-3 * float(mx.max(mx.abs(ref)).item())


def test_three_decode_steps_equal_prefill(model):
    cache = model.make_cache()
    model.forward(mx.array([[1, 2, 3, 4, 5]]), cache)
    for tok in (6, 7, 8):
        last = model.forward(mx.array([[tok]]), cache)

    ref_cache = model.make_cache()
    ref = model.forward(mx.array([[1, 2, 3, 4, 5, 6, 7, 8]]), ref_cache)

    assert _argmax_token(last) == _argmax_token(ref)
    assert _max_abs(last, ref) <= 1e-3 * float(mx.max(mx.abs(ref)).item())


def test_component_load_order(model, monkeypatch):
    original = model.weights.load
    loaded = []

    def recorder(name, *args, **kwargs):
        loaded.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(model.weights, "load", recorder)
    model.forward(mx.array([[1, 2, 3]]), model.make_cache())
    assert loaded == COMPONENTS


def _holds_module(value):
    if isinstance(value, nn.Module):
        return True
    if isinstance(value, (list, tuple)):
        return any(_holds_module(v) for v in value)
    if isinstance(value, dict):
        return any(_holds_module(v) for v in value.values())
    return False


def test_no_module_survives(model):
    model.forward(mx.array([[1, 2, 3]]), model.make_cache())
    for owner in (model, model.weights):
        for name, value in vars(owner).items():
            assert not _holds_module(value), f"{name} holds an nn.Module after forward"
    gc.collect()
    dropped = (BonsaiDecoderLayer, HadamardQuantizedEmbedding, HadamardQuantizedLinear)
    for obj in gc.get_objects():
        assert not issubclass(type(obj), dropped), f"{type(obj).__name__} survives forward"


def test_greedy_tokens_are_distinct(model):
    cache = model.make_cache()
    logits = model.forward(mx.array([[1, 2, 3]]), cache)
    tokens = []
    for _ in range(8):
        assert bool(mx.all(mx.isfinite(logits)).item())
        tok = _argmax_token(logits)
        tokens.append(tok)
        logits = model.forward(mx.array([[tok]]), cache)

    assert len(set(tokens)) == 8
    assert not set(tokens) & set(EOS_IDS)


def test_invalid_inputs(model):
    with pytest.raises(ValueError):
        model.forward(mx.zeros((2, 3), dtype=mx.int32), model.make_cache())
    with pytest.raises(ValueError):
        model.forward(mx.array([1, 2, 3]), model.make_cache())
    with pytest.raises(ValueError):
        model.forward(mx.zeros((1, 0), dtype=mx.int32), model.make_cache())

    filled = model.make_cache()
    model.forward(mx.array([[1, 2]]), filled)
    with pytest.raises(ValueError):
        model.forward(mx.array([[3, 4]]), filled)

    past_limit = model.make_cache()
    past_limit.offset = model.config.max_position_embeddings
    with pytest.raises(ValueError):
        model.forward(mx.array([[1]]), past_limit)


def test_make_cache_is_empty(model):
    cache = model.make_cache()
    assert cache.offset == 0
    assert cache.layers == [None] * NUM_LAYERS


def test_show_memory_util_prints_one_line_per_component(tiny_pack_dir, capsys):
    m = AirLLMBonsaiMlx(tiny_pack_dir, show_memory_util=True)
    capsys.readouterr()
    m.forward(mx.array([[1, 2, 3]]), m.make_cache())
    lines = [line for line in capsys.readouterr().out.splitlines() if " rss " in line]
    assert [line.split(":")[0] for line in lines] == list(component_names(NUM_LAYERS))
    assert all(line.endswith(" MB") for line in lines)
