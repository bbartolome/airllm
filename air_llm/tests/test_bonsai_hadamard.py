import math

import mlx.core as mx
import numpy as np
import pytest
import scipy.linalg
from mlx import nn
from mlx.utils import tree_flatten

from airllm.bonsai_mlx import hadamard as hd


def _rotate_np(x, block, signs=None, inverse=False):
    """The formula of the unit, in float64: sign, normalized Hadamard, sign again on the inverse."""
    H = scipy.linalg.hadamard(block) / math.sqrt(block)
    x = np.asarray(x, dtype=np.float64)
    if signs is not None and not inverse:
        x = x * signs
    x = (x.reshape(-1, block) @ H.T).reshape(x.shape)
    if inverse:
        x = x * signs
    return x


def _dequant_np(weight, scales, biases, group_size=128, bits=2):
    """Dequantize the V3 layout (16 codes per uint32, low bits first), in float64."""
    w = np.asarray(weight, dtype=np.uint32)
    shifts = np.arange(32 // bits, dtype=np.uint32) * np.uint32(bits)
    codes = ((w[..., None] >> shifts) & np.uint32((1 << bits) - 1)).reshape(w.shape[0], -1)
    s = np.repeat(np.asarray(scales, dtype=np.float64), group_size, axis=1)
    b = np.repeat(np.asarray(biases, dtype=np.float64), group_size, axis=1)
    return codes.astype(np.float64) * s + b


def _random_linear_data(seed):
    rng = np.random.default_rng(seed)
    W = rng.integers(0, 2**32, (96, 64), dtype=np.uint32)
    S = (0.02 * rng.standard_normal((96, 8))).astype(np.float16)
    B = (0.02 * rng.standard_normal((96, 8))).astype(np.float16)
    signs = rng.choice([-1.0, 1.0], 1024).astype(np.float32)
    return W, S, B, signs


def test_transform_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 1536)).astype(np.float32)
    signs = rng.choice([-1.0, 1.0], 1536).astype(np.float32)

    out = hd.hadamard_transform(mx.array(x), 512, mx.array(signs))
    assert out.dtype == mx.float32
    assert out.shape == x.shape
    assert np.max(np.abs(np.array(out) - _rotate_np(x, 512, signs))) <= 1e-4

    x16 = x.astype(np.float16)
    out16 = hd.hadamard_transform(mx.array(x16), 512, mx.array(signs))
    assert out16.dtype == mx.float16
    assert out16.shape == x.shape
    assert np.max(np.abs(np.array(out16, dtype=np.float64) - _rotate_np(x16, 512, signs))) <= 2e-2


def test_inverse_undoes_forward():
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 1536)).astype(np.float32)
    signs = rng.choice([-1.0, 1.0], 1536).astype(np.float32)
    s = mx.array(signs)

    z = hd.hadamard_transform(hd.hadamard_transform(mx.array(x), 512, s), 512, s, inverse=True)
    assert np.max(np.abs(np.array(z) - x)) <= 1e-4


def test_linear_matches_numpy():
    W, S, B, signs = _random_linear_data(1)
    lin = hd.HadamardQuantizedLinear(1024, 96, 512)
    lin.update({"weight": mx.array(W), "scales": mx.array(S), "biases": mx.array(B), "signs": mx.array(signs)})

    rng = np.random.default_rng(2)
    x = rng.standard_normal((1, 5, 1024)).astype(np.float32)
    out = lin(mx.array(x))
    assert out.dtype == mx.float32
    ref = _rotate_np(x, 512, signs) @ _dequant_np(W, S, B).T
    assert np.max(np.abs(np.array(out) - ref)) <= 1e-3

    x16 = x.astype(np.float16)
    out16 = lin(mx.array(x16))
    assert out16.dtype == mx.float16
    ref16 = _rotate_np(x16, 512, signs) @ _dequant_np(W, S, B).T
    assert np.max(np.abs(np.array(out16, dtype=np.float64) - ref16)) <= 2e-2


def test_block_zero_has_no_rotation():
    W, S, B, _ = _random_linear_data(1)
    lin0 = hd.HadamardQuantizedLinear(1024, 96, 0)
    lin0.update({"weight": mx.array(W), "scales": mx.array(S), "biases": mx.array(B)})
    assert "signs" not in lin0.parameters()

    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 5, 1024)).astype(np.float32)
    ref = x.astype(np.float64) @ _dequant_np(W, S, B).T
    assert np.max(np.abs(np.array(lin0(mx.array(x))) - ref)) <= 1e-3


def test_parameter_names_and_dtypes():
    lin = hd.HadamardQuantizedLinear(1024, 96, 512)
    got = {k: (v.dtype, v.shape) for k, v in tree_flatten(lin.parameters())}
    assert got == {
        "weight": (mx.uint32, (96, 64)),
        "scales": (mx.float16, (96, 8)),
        "biases": (mx.float16, (96, 8)),
        "signs": (mx.float32, (1024,)),
    }
    assert tree_flatten(lin.trainable_parameters()) == []


def test_invalid_sizes():
    with pytest.raises(ValueError, match="group_size"):
        hd.HadamardQuantizedLinear(100, 96, 0)
    with pytest.raises(ValueError, match="block"):
        hd.HadamardQuantizedLinear(1024, 96, 256)
    with pytest.raises(ValueError, match="block"):
        hd.HadamardQuantizedLinear(1536, 96, 1024)


def test_make_linear():
    packed = {"model.layers.3.self_attn.q_proj": 512}
    q = hd.make_linear(packed, "model.layers.3.self_attn.q_proj", 1024, 96)
    assert isinstance(q, hd.HadamardQuantizedLinear)
    assert q.block == 512

    dense = hd.make_linear(packed, "model.layers.3.mlp.up_proj", 1024, 96)
    assert isinstance(dense, nn.Linear)
    assert "bias" not in dense.parameters()
