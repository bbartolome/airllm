"""BonsaiAttention: explicit head dim, q/k RMSNorm, partial RoPE, sigmoid output gate, KV state (BMX-08)."""

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from airllm.bonsai_mlx.attention import BonsaiAttention
from airllm.bonsai_mlx.config import BonsaiConfig

TINY = BonsaiConfig(
    hidden_size=512, intermediate_size=1024, num_hidden_layers=8, vocab_size=248320,
    rms_norm_eps=1e-6, full_attention_interval=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=128, rope_theta=1e7, partial_rotary_factor=0.25, max_position_embeddings=4096,
    linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=64,
    linear_value_head_dim=256, linear_conv_kernel_dim=4, quant_bits=2, quant_group_size=128,
    eos_token_id=248044,
    packed_blocks={f"model.layers.3.self_attn.{n}_proj": 512 for n in ("q", "k", "v", "o")},
    embedding_paths=frozenset(),
)
LAYER = 3  # the layer index only sets the names; rotary_dim is 32


class _Layer(nn.Module):  # stands in for the decoder layer (BMX-11)
    def __init__(self, attn):
        super().__init__()
        self.self_attn = attn


def _make(seed):
    rng = np.random.default_rng(seed)
    layer = _Layer(BonsaiAttention(TINY, LAYER))
    pairs = []
    for name, arr in tree_flatten(layer.parameters()):
        shape = arr.shape
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            v = (1 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        elif name.endswith(".weight"):  # packed codes
            v = rng.integers(0, 2**32, size=shape, dtype=np.uint32)
        elif name.endswith((".scales", ".biases")):
            v = (0.02 * rng.standard_normal(shape)).astype(np.float16)
        else:  # .signs
            v = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=shape)
        pairs.append((name, mx.array(v)))
    layer.load_weights(pairs, strict=True)  # names and shapes (V8)
    return layer


def _rms(x, w, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w


def _rope(x, R, theta=1e7):  # x (1, H, L, D) float64; half-split on the first R dims
    half = R // 2
    inv = 1.0 / theta ** (np.arange(0, R, 2, dtype=np.float64) / R)
    freqs = np.arange(x.shape[-2], dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb), np.sin(emb)
    xr, xp = x[..., :R], x[..., R:]
    rh = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rh * sin, xp], axis=-1)


def _reference(layer, x):  # x float32 (1, L, 512), offset 0, no state
    attn = layer.self_attn
    q = np.array(attn.q_proj(mx.array(x)), dtype=np.float64)  # step 1: the module's projections
    k = np.array(attn.k_proj(mx.array(x)), dtype=np.float64)
    v = np.array(attn.v_proj(mx.array(x)), dtype=np.float64)
    H, G, D, R, L = 4, 2, 128, 32, x.shape[1]
    q5 = q.reshape(1, L, H, 2 * D)
    qs, gate = q5[..., :D], q5[..., D:].reshape(1, L, H * D)  # step 2: queries first, gate second
    qs = _rms(qs, np.array(attn.q_norm.weight, dtype=np.float64)).transpose(0, 2, 1, 3)
    ks = _rms(k.reshape(1, L, G, D), np.array(attn.k_norm.weight, dtype=np.float64)).transpose(0, 2, 1, 3)
    vs = v.reshape(1, L, G, D).transpose(0, 2, 1, 3)
    qs, ks = _rope(qs, R), _rope(ks, R)
    ks, vs = np.repeat(ks, H // G, axis=1), np.repeat(vs, H // G, axis=1)  # query head h uses key head h // 2
    s = qs @ ks.transpose(0, 1, 3, 2) * D ** -0.5
    s[..., np.triu(np.ones((L, L), dtype=bool), 1)] = -np.inf
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = (p @ vs).transpose(0, 2, 1, 3).reshape(1, L, H * D)
    y = o * (1 / (1 + np.exp(-gate)))  # step 8: o * sigmoid(gate)
    return np.array(attn.o_proj(mx.array(y.astype(np.float32))))  # the module's own o_proj (OP-1)


def _rel(a, ref):
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


def test_matches_numpy_prefill():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 5, 512)).astype(np.float32)
    layer = _make(0)
    out, _ = layer.self_attn(mx.array(x), None, 0)
    out = np.array(out)
    assert out.shape == (1, 5, 512)
    ref = _reference(layer, x)
    assert _rel(out, ref) <= 1e-3


def test_state_shapes():
    rng = np.random.default_rng(4)
    x = rng.standard_normal((1, 5, 512)).astype(np.float32)
    layer = _make(0)
    _, (keys, values) = layer.self_attn(mx.array(x), None, 0)
    assert keys.shape == (1, 2, 5, 128)
    assert values.shape == (1, 2, 5, 128)
    _, (keys, values) = layer.self_attn(mx.array(x[:, :1]), (keys, values), 5)
    assert keys.shape == (1, 2, 6, 128)
    assert values.shape == (1, 2, 6, 128)


def test_prefill_equals_prefill_plus_decode():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 6, 512)).astype(np.float32)
    attn = _make(0).self_attn
    full, _ = attn(mx.array(x), None, 0)
    _, st = attn(mx.array(x[:, :5]), None, 0)
    dec, _ = attn(mx.array(x[:, 5:6]), st, 5)
    full, dec = np.array(full[:, 5:6]), np.array(dec)
    assert _rel(dec, full) <= 1e-3


def test_causal():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 5, 512)).astype(np.float32)
    x2 = x.copy()
    x2[:, 4] = rng.standard_normal((1, 512)).astype(np.float32)
    attn = _make(0).self_attn
    out, _ = attn(mx.array(x), None, 0)
    out2, _ = attn(mx.array(x2), None, 0)
    diff = np.max(np.abs(np.array(out[:, :4]) - np.array(out2[:, :4])))
    assert diff <= 1e-6


def test_offset_matters():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 5, 512)).astype(np.float32)
    x6 = rng.standard_normal((1, 1, 512)).astype(np.float32)
    attn = _make(0).self_attn
    _, st = attn(mx.array(x), None, 0)
    a, _ = attn(mx.array(x6), st, 5)
    b, _ = attn(mx.array(x6), st, 0)
    a, b = np.array(a), np.array(b)
    assert np.max(np.abs(a - b)) / np.max(np.abs(a)) > 1e-3


def test_parameter_names():
    names = sorted(name for name, _ in tree_flatten(_make(0).parameters()))
    expected = sorted(
        [f"self_attn.{p}_proj.{s}" for p in "qkvo" for s in ("weight", "scales", "biases", "signs")]
        + ["self_attn.q_norm.weight", "self_attn.k_norm.weight"]
    )
    assert names == expected
    assert len(names) == 18
    assert not any("_inv_freq" in n for n in names)


def test_filled_state_with_long_input_raises():
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1, 5, 512)).astype(np.float32)
    x2 = rng.standard_normal((1, 2, 512)).astype(np.float32)
    attn = _make(0).self_attn
    _, st = attn(mx.array(x), None, 0)
    with pytest.raises(ValueError, match="state"):
        attn(mx.array(x2), st, 5)
