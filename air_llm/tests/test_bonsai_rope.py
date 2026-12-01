import mlx.core as mx
import numpy as np
import pytest

from airllm.bonsai_mlx.rope import apply_partial_rope, rope_inv_freq


def _rope_np(x, offset: int, rotary_dim: int, theta: float):
    """The five steps of the unit, in float64 (no mRoPE: the three position rows are equal)."""
    half = rotary_dim // 2
    inv = 1.0 / theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim)
    pos = np.arange(offset, offset + x.shape[-2], dtype=np.float64)
    freqs = pos[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb), np.sin(emb)
    x = np.asarray(x, dtype=np.float64)
    xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
    rh = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rh * sin, xp], axis=-1)


def test_inv_freq():
    inv = rope_inv_freq(64, 1e7)
    assert inv.shape == (32,)
    assert inv.dtype == mx.float32
    v = np.array(inv)
    assert v[0] == 1.0
    expected_last = 1e7 ** (-62 / 64)
    assert abs(v[-1] - expected_last) <= 1e-6 * expected_last


def test_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 4, 6, 128)).astype(np.float32)
    out = np.array(apply_partial_rope(mx.array(x), 3, rope_inv_freq(32, 1e7)))
    assert out.shape == x.shape
    assert np.max(np.abs(out - _rope_np(x, 3, 32, 1e7))) <= 1e-5


def test_pass_through_dims_unchanged():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1, 4, 6, 128)).astype(np.float32)
    out = np.array(apply_partial_rope(mx.array(x), 3, rope_inv_freq(32, 1e7)))
    assert np.array_equal(out[..., 32:], x[..., 32:])


def test_offset_equals_slice():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 2, 6, 128)).astype(np.float32)
    inv = rope_inv_freq(32, 1e7)
    full = np.array(apply_partial_rope(mx.array(x), 0, inv))
    one = np.array(apply_partial_rope(mx.array(x[..., 5:6, :]), 5, inv))
    assert np.max(np.abs(full[..., 5:6, :] - one)) <= 1e-6


def test_relative_property():
    rng = np.random.default_rng(2)
    q = rng.standard_normal((1, 1, 1, 128)).astype(np.float32)
    k = rng.standard_normal((1, 1, 1, 128)).astype(np.float32)
    inv = rope_inv_freq(32, 1e7)

    def dot(m, n):
        rq = np.array(apply_partial_rope(mx.array(q), m, inv))[..., :32]
        rk = np.array(apply_partial_rope(mx.array(k), n, inv))[..., :32]
        return float(np.sum(rq * rk))

    assert abs(dot(2, 5) - dot(10, 13)) <= 1e-4


def test_dtype_kept():
    rng = np.random.default_rng(3)
    inv = rope_inv_freq(32, 1e7)
    x16 = mx.array(rng.standard_normal((1, 2, 3, 128)).astype(np.float16))
    assert apply_partial_rope(x16, 3, inv).dtype == mx.float16
    x32 = mx.array(rng.standard_normal((1, 2, 3, 128)).astype(np.float32))
    assert apply_partial_rope(x32, 3, inv).dtype == mx.float32


def test_invalid_arguments_raise():
    with pytest.raises(ValueError, match="must be even"):
        rope_inv_freq(63, 1e7)
    with pytest.raises(ValueError, match="larger"):
        apply_partial_rope(mx.zeros((1, 1, 1, 16)), 0, rope_inv_freq(64, 1e7))
