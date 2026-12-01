"""Decoder layer and cache of the Bonsai pack (BMX-11; B2, N3, I6)."""

import numpy as np
import pytest
import mlx.core as mx

from airllm.bonsai_mlx.block import BonsaiDecoderLayer
from airllm.bonsai_mlx.cache import BonsaiCache, make_cache
from airllm.bonsai_mlx.config import load_bonsai_config
from airllm.bonsai_mlx.loader import BonsaiWeights

from .bonsai_fixtures import real_pack_dir


def _rel(a, ref):
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


@pytest.fixture(scope="module")
def cfg(tiny_pack_dir):
    return load_bonsai_config(tiny_pack_dir)


@pytest.fixture(scope="module")
def weights(tiny_pack_dir, cfg):
    return BonsaiWeights.open(tiny_pack_dir, cfg)


def _layer(cfg, weights, i):
    layer = BonsaiDecoderLayer(cfg, i)
    layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)
    mx.eval(layer.parameters())
    return layer


def test_dispatch(cfg):
    for i in range(8):
        layer = BonsaiDecoderLayer(cfg, i)
        assert layer.is_linear is (i not in (3, 7))
        if i in (3, 7):
            assert hasattr(layer, "self_attn") and not hasattr(layer, "linear_attn")
        else:
            assert hasattr(layer, "linear_attn") and not hasattr(layer, "self_attn")


def test_every_tiny_layer_loads_strict(cfg, weights):
    for i in range(8):
        layer = _layer(cfg, weights, i)
        assert layer.mlp.gate_proj.weight.dtype == mx.uint32
        if layer.is_linear:
            assert layer.linear_attn.A_log.dtype == mx.float32


def test_layer_forward_and_state(cfg, weights):
    mx.random.seed(0)
    x = mx.random.normal((1, 5, 512)).astype(mx.float16)
    for i in (0, 3):
        y, st = _layer(cfg, weights, i)(x, None, 0)
        mx.eval(y, st)
        assert y.shape == (1, 5, 512) and y.dtype == mx.float32
        assert bool(mx.all(mx.isfinite(y)).item())
        if i == 0:
            assert st[0].shape == (1, 3, 1792) and st[1].shape == (1, 6, 256, 64)
        else:
            assert st[0].shape == (1, 2, 5, 128) and st[1].shape == (1, 2, 5, 128)


def test_prefill_equals_prefill_plus_decode(cfg, weights):
    mx.random.seed(1)
    x = mx.random.normal((1, 6, 512)).astype(mx.float16)
    for i in (0, 3):
        layer = _layer(cfg, weights, i)
        y6, s6 = layer(x, None, 0)
        _, s5 = layer(x[:, :5], None, 0)
        y1, s1 = layer(x[:, 5:6], s5, 5)
        mx.eval(y6, y1, s6, s1)
        assert _rel(y1[:, 0], y6[:, 5]) <= 1e-3
        for a, b in zip(s1, s6):
            assert _rel(a, b) <= 1e-3


def test_mlp_matches_numpy(cfg, weights):
    mlp = _layer(cfg, weights, 0).mlp
    mx.random.seed(2)
    x = mx.random.normal((1, 4, 512))
    g = np.array(mlp.gate_proj(x), dtype=np.float64)
    u = np.array(mlp.up_proj(x), dtype=np.float64)
    h = (g / (1.0 + np.exp(-g))) * u
    expected = np.array(mlp.down_proj(mx.array(h.astype(np.float32))), dtype=np.float64)
    got = np.array(mlp(x), dtype=np.float64)
    assert _rel(got, expected) <= 1e-4


def test_make_cache(cfg):
    c = make_cache(cfg)
    assert isinstance(c, BonsaiCache)
    assert c.layers == [None] * 8 and c.offset == 0


@pytest.mark.parametrize("i", [0, 3])
def test_real_pack_layer_loads_strict(i):
    pack = real_pack_dir()
    if pack is None:
        pytest.skip("the real pack is not present")
    cfg = load_bonsai_config(pack)
    weights = BonsaiWeights.open(pack, cfg)  # header only
    layer = BonsaiDecoderLayer(cfg, i)
    layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)
    mx.random.seed(3)
    x = mx.random.normal((1, 2, 5120)).astype(mx.float16)
    y, _ = layer(x, None, 0)
    mx.eval(y)
    assert y.shape == (1, 2, 5120)
    assert bool(mx.all(mx.isfinite(y)).item())
    del layer
