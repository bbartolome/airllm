"""BonsaiGatedDeltaNet: conv window, contiguous split, q/k normalization, gated norm, recurrent state (BMX-10)."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from airllm.bonsai_mlx.config import BonsaiConfig
from airllm.bonsai_mlx.gdn import BonsaiGatedDeltaNet, _normalize_qk

# Packed modules of a GDN layer: name -> (input dims, output dims). I3 sizes.
PACKED = {"in_proj_qkv": (512, 1792), "in_proj_z": (512, 1536), "out_proj": (1536, 512)}
EXPECTED = (
    [f"{m}.{s}" for m in PACKED for s in ("weight", "scales", "biases", "signs")]
    + ["in_proj_a.weight", "in_proj_b.weight", "conv1d.weight", "A_log", "dt_bias", "norm.weight"]
)


def _raw():
    # text_config values of the tiny config (I3 in modules/bonsai-mlx.md); copied, not imported (OP-3).
    return {
        "model_type": "prism_hadamard_qwen35",
        "schema_version": 2,
        "base_model_type": "qwen3_5",
        "tensor_namespace": "mlx-vlm-qwen3_5",
        "gdn_activation_layout": "grouped",
        "quantization": {"bits": 2, "group_size": 128, "mode": "affine"},
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "qwen3_5_text", "hidden_size": 512, "intermediate_size": 1024,
            "num_hidden_layers": 8, "full_attention_interval": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
            "linear_num_key_heads": 2, "linear_num_value_heads": 6,
            "linear_key_head_dim": 64, "linear_value_head_dim": 256, "linear_conv_kernel_dim": 4,
            "vocab_size": 248320, "rms_norm_eps": 1e-06, "max_position_embeddings": 4096,
            "attention_bias": False, "tie_word_embeddings": False, "eos_token_id": 248044,
            "rope_parameters": {"mrope_interleaved": True, "mrope_section": [6, 5, 5],
                                "partial_rotary_factor": 0.25, "rope_theta": 10000000,
                                "rope_type": "default"},
        },
        "modules": [
            {"path": f"model.layers.0.linear_attn.{m}", "block": 512, "embedding": False, "dtype": "float16"}
            for m in PACKED
        ],
    }


def _config():
    return BonsaiConfig.from_raw(_raw())


def _pairs(seed):
    rng = np.random.default_rng(seed)
    pairs = []
    for m, (fin, fout) in PACKED.items():
        pairs.append((f"{m}.weight", mx.array(rng.integers(0, 2**32, size=(fout, fin // 16), dtype=np.uint32))))
        pairs.append((f"{m}.scales", mx.array(rng.uniform(0.01, 0.03, size=(fout, fin // 128)).astype(np.float16))))
        pairs.append((f"{m}.biases", mx.array((0.01 * rng.standard_normal((fout, fin // 128))).astype(np.float16))))
        pairs.append((f"{m}.signs", mx.array(rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(fin,)))))
    pairs.append(("in_proj_a.weight", mx.array((0.05 * rng.standard_normal((6, 512))).astype(np.float32))))
    pairs.append(("in_proj_b.weight", mx.array((0.05 * rng.standard_normal((6, 512))).astype(np.float32))))
    pairs.append(("conv1d.weight", mx.array((0.3 * rng.standard_normal((1792, 4, 1))).astype(np.float32))))
    pairs.append(("A_log", mx.array(rng.uniform(-1, 1, size=(6,)).astype(np.float32))))
    pairs.append(("dt_bias", mx.array(rng.uniform(-1, 1, size=(6,)).astype(np.float32))))
    pairs.append(("norm.weight", mx.array(rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32))))
    return pairs


def _layer(seed):
    layer = BonsaiGatedDeltaNet(_config(), 0)
    layer.load_weights(_pairs(seed), strict=True)  # names and shapes (V8)
    return layer


def _rel(a, ref):
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


def _silu(x):
    return x / (1.0 + np.exp(-x))


def test_normalization_matches_numpy():
    rng = np.random.default_rng(0)
    q = (3 * rng.standard_normal((1, 3, 2, 64))).astype(np.float32)
    k = (3 * rng.standard_normal((1, 3, 2, 64))).astype(np.float32)
    q2, k2 = _normalize_qk(mx.array(q), mx.array(k))
    q2, k2 = np.array(q2, dtype=np.float64), np.array(k2, dtype=np.float64)
    assert np.allclose(np.linalg.norm(k2, axis=-1), 1.0, atol=1e-3)
    assert np.allclose(np.linalg.norm(q2, axis=-1), 1.0 / 8.0, atol=1e-3)
    eps = 1e-6 / 64
    k_np = k / np.sqrt(np.mean(k.astype(np.float64) ** 2, -1, keepdims=True) + eps) / 8
    q_np = q / np.sqrt(np.mean(q.astype(np.float64) ** 2, -1, keepdims=True) + eps) / 64
    assert _rel(k2, k_np) <= 1e-5
    assert _rel(q2, q_np) <= 1e-5


def test_matches_numpy_single_token():
    layer = _layer(1)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((1, 1, 512)).astype(np.float32)
    window = (0.5 * rng.standard_normal((1, 3, 1792))).astype(np.float32)
    S0 = (0.1 * rng.standard_normal((1, 6, 256, 64))).astype(np.float32)
    y, (win1, S1) = layer(mx.array(x), (mx.array(window), mx.array(S0)))
    y, win1, S1 = np.array(y, dtype=np.float64), np.array(win1, dtype=np.float64), np.array(S1, dtype=np.float64)

    xm = mx.array(x)
    mixed = np.array(layer.in_proj_qkv(xm), dtype=np.float64)[0, 0]          # (1792,)
    z = np.array(layer.in_proj_z(xm), dtype=np.float64).reshape(6, 256)
    b = np.array(layer.in_proj_b(xm), dtype=np.float64)[0, 0]                # (6,)
    a = np.array(layer.in_proj_a(xm), dtype=np.float64)[0, 0]                # (6,)
    conv_in = np.vstack([window[0].astype(np.float64), mixed[None]])         # (4, 1792)
    W = np.array(layer.conv1d.weight, dtype=np.float64)[:, :, 0]            # (1792, 4)
    conv = _silu(np.einsum("jc,cj->c", conv_in, W))
    assert _rel(win1[0], conv_in[1:]) <= 1e-3

    q = conv[:128].reshape(2, 64)
    k = conv[128:256].reshape(2, 64)
    v = conv[256:].reshape(6, 256)
    eps = 1e-6 / 64
    q = q / np.sqrt(np.mean(q ** 2, -1, keepdims=True) + eps) / 64
    k = k / np.sqrt(np.mean(k ** 2, -1, keepdims=True) + eps) / 8
    kh = np.arange(6) // 3
    qh, kh_ = q[kh], k[kh]

    A_log = np.array(layer.A_log, dtype=np.float64)
    dt_bias = np.array(layer.dt_bias, dtype=np.float64)
    g = np.exp(-np.exp(A_log) * np.log(1.0 + np.exp(a + dt_bias)))
    beta = 1.0 / (1.0 + np.exp(-b))

    S = S0[0].astype(np.float64) * g[:, None, None]
    kv = np.einsum("hvk,hk->hv", S, kh_)
    delta = (v - kv) * beta[:, None]
    S = S + delta[:, :, None] * kh_[:, None, :]
    yh = np.einsum("hvk,hk->hv", S, qh)
    assert _rel(S1[0], S) <= 1e-3

    n = np.array(layer.norm.weight, dtype=np.float64) * yh / np.sqrt(np.mean(yh ** 2, -1, keepdims=True) + 1e-6)
    o = n * _silu(z)
    y_np = np.array(layer.out_proj(mx.array(o.reshape(1, 1, 1536).astype(np.float32))), dtype=np.float64)
    assert _rel(y, y_np) <= 1e-3


def test_state_shapes_and_dtypes():
    layer = _layer(2)
    x = mx.array(np.random.default_rng(2).standard_normal((1, 5, 512)).astype(np.float32))
    y, (window, rec) = layer(x, None)
    assert y.shape == (1, 5, 512)
    assert window.shape == (1, 3, 1792)
    assert window.dtype == mx.float32
    assert rec.shape == (1, 6, 256, 64)
    assert rec.dtype == mx.float32


def test_prefill_equals_prefill_plus_decode():
    layer = _layer(3)
    x = mx.array(np.random.default_rng(3).standard_normal((1, 6, 512)).astype(np.float32))
    y6, (w6, s6) = layer(x, None)
    _, st5 = layer(x[:, :5], None)
    y1, (w1, s1) = layer(x[:, 5:6], st5)
    assert _rel(np.array(y1[:, 0]), np.array(y6[:, 5])) <= 1e-3
    assert _rel(np.array(s1), np.array(s6)) <= 1e-3
    assert _rel(np.array(w1), np.array(w6)) <= 1e-3


def test_token_by_token_equals_prefill():
    layer = _layer(4)
    x = mx.array(np.random.default_rng(4).standard_normal((1, 70, 512)).astype(np.float32))
    y_all, (w_all, s_all) = layer(x, None)
    state, outs = None, []
    for t in range(70):
        y_t, state = layer(x[:, t:t + 1], state)
        outs.append(y_t)
    y_step = mx.concatenate(outs, axis=1)
    assert _rel(np.array(y_step), np.array(y_all)) <= 1e-3
    assert _rel(np.array(state[1]), np.array(s_all)) <= 1e-3
    assert _rel(np.array(state[0]), np.array(w_all)) <= 1e-3


def test_causal():
    layer = _layer(5)
    rng = np.random.default_rng(5)
    x = rng.standard_normal((1, 5, 512)).astype(np.float32)
    x2 = x.copy()
    x2[:, 4] = rng.standard_normal((512,)).astype(np.float32)
    y, _ = layer(mx.array(x), None)
    y2, _ = layer(mx.array(x2), None)
    y, y2 = np.array(y, dtype=np.float64), np.array(y2, dtype=np.float64)
    assert np.max(np.abs(y[:, :4] - y2[:, :4])) <= 1e-6 * np.max(np.abs(y))
    assert np.max(np.abs(y[:, 4] - y2[:, 4])) > 0


def test_parameter_names():
    layer = BonsaiGatedDeltaNet(_config(), 0)
    names = {f"linear_attn.{n}" for n, _ in tree_flatten(layer.parameters())}
    assert names == {f"linear_attn.{n}" for n in EXPECTED}
    assert len(names) == 18


def test_filled_state_with_long_input_raises():
    layer = _layer(7)
    x5 = mx.array(np.random.default_rng(7).standard_normal((1, 5, 512)).astype(np.float32))
    _, st5 = layer(x5, None)
    with pytest.raises(ValueError):
        layer(x5[:, :2], st5)
