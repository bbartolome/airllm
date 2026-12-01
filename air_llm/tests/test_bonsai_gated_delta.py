from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from airllm.bonsai_mlx import gated_delta as gd


def _step_np(q, k, v, g, beta, S):
    # one batch element: q, k (Hv, Dk); v (Hv, Dv); g, beta (Hv,); S (Hv, Dv, Dk)
    S = S * g[:, None, None]  # step 1
    kv = np.einsum("hvk,hk->hv", S, k)  # step 2
    delta = (v - kv) * beta[:, None]  # step 3
    S = S + np.einsum("hv,hk->hvk", delta, k)  # step 4
    y = np.einsum("hvk,hk->hv", S, q)  # step 5
    return y, S


def _g_beta_np(A_log, a, b, dt_bias):  # float64
    A, x, bb, d = (np.asarray(z, dtype=np.float64) for z in (A_log, a, b, dt_bias))
    return np.exp(-np.exp(A) * np.logaddexp(0.0, x + d)), 1.0 / (1.0 + np.exp(-bb))


def _unit_norm(k):
    return k / np.linalg.norm(k, axis=-1, keepdims=True)


def _f32(x):
    return mx.array(np.asarray(x, dtype=np.float32))


def test_step_matches_numpy():
    rng = np.random.default_rng(0)
    B, Hv, Dk, Dv = 1, 6, 8, 16
    q = rng.standard_normal((B, Hv, Dk))
    k = _unit_norm(rng.standard_normal((B, Hv, Dk)))
    v = rng.standard_normal((B, Hv, Dv))
    g = rng.uniform(0.5, 1.0, (B, Hv))
    beta = rng.uniform(0.0, 1.0, (B, Hv))
    S = rng.standard_normal((B, Hv, Dv, Dk))

    y, S_new = gd.gated_delta_step(_f32(q), _f32(k), _f32(v), _f32(g), _f32(beta), _f32(S))
    y_np, S_np = _step_np(q[0], k[0], v[0], g[0], beta[0], S[0])

    assert y.shape == (1, 6, 16)
    assert S_new.shape == (1, 6, 16, 8)
    assert np.max(np.abs(np.array(y)[0] - y_np)) <= 1e-5
    assert np.max(np.abs(np.array(S_new)[0] - S_np)) <= 1e-5


def test_sequential_matches_numpy_loop():
    rng = np.random.default_rng(1)
    B, T, Hk, Hv, Dk, Dv = 1, 7, 2, 6, 8, 16
    q = rng.standard_normal((B, T, Hk, Dk))
    k = _unit_norm(rng.standard_normal((B, T, Hk, Dk)))
    v = rng.standard_normal((B, T, Hv, Dv))
    g = rng.uniform(0.5, 1.0, (B, T, Hv))
    beta = rng.uniform(0.0, 1.0, (B, T, Hv))

    y, _ = gd.gated_delta_sequential(_f32(q), _f32(k), _f32(v), _f32(g), _f32(beta))

    head = np.arange(Hv) // (Hv // Hk)
    S = np.zeros((Hv, Dv, Dk))
    ys = []
    for t in range(T):
        yt, S = _step_np(q[0, t][head], k[0, t][head], v[0, t], g[0, t], beta[0, t], S)
        ys.append(yt)
    y_np = np.stack(ys)

    assert y.shape == (1, 7, 6, 16)
    assert np.max(np.abs(np.array(y)[0] - y_np)) <= 1e-5


@pytest.mark.parametrize("T", [2, 5, 64, 65, 150])
def test_chunked_equals_sequential(T):
    rng = np.random.default_rng(T)
    B, Hk, Hv, Dk, Dv = 1, 2, 6, 64, 256
    q = rng.standard_normal((B, T, Hk, Dk))
    k = _unit_norm(rng.standard_normal((B, T, Hk, Dk)))
    v = rng.standard_normal((B, T, Hv, Dv))
    g = rng.uniform(0.01, 1.0, (B, T, Hv))
    beta = rng.uniform(0.0, 1.0, (B, T, Hv))
    state = 0.1 * rng.standard_normal((B, Hv, Dv, Dk))
    args = [_f32(x) for x in (q, k, v, g, beta)]

    y_seq, S_seq = gd.gated_delta_sequential(*args, _f32(state))
    y_chk, S_chk = gd.gated_delta_chunked(*args, _f32(state), chunk=64)

    y_seq, y_chk = np.array(y_seq), np.array(y_chk)
    S_seq, S_chk = np.array(S_seq), np.array(S_chk)
    assert y_chk.shape == (B, T, Hv, Dv)
    assert np.max(np.abs(y_chk - y_seq)) <= 1e-4 * np.max(np.abs(y_seq))
    assert np.max(np.abs(S_chk - S_seq)) <= 1e-4 * np.max(np.abs(S_seq))


def test_state_carries_over():
    rng = np.random.default_rng(2)
    B, T, Hk, Hv, Dk, Dv = 1, 120, 2, 6, 64, 256
    q = rng.standard_normal((B, T, Hk, Dk))
    k = _unit_norm(rng.standard_normal((B, T, Hk, Dk)))
    v = rng.standard_normal((B, T, Hv, Dv))
    a = rng.standard_normal((B, T, Hv))
    b = rng.standard_normal((B, T, Hv))
    A_log = rng.uniform(-1.0, 1.0, (Hv,))
    dt_bias = rng.uniform(-1.0, 1.0, (Hv,))
    q, k, v, a, b, A_log, dt_bias = (_f32(x) for x in (q, k, v, a, b, A_log, dt_bias))

    y_all, S_all = gd.gated_delta_update(q, k, v, a, b, A_log, dt_bias)

    sl = slice(0, 100)
    y_head, S = gd.gated_delta_update(
        q[:, sl], k[:, sl], v[:, sl], a[:, sl], b[:, sl], A_log, dt_bias
    )
    tail = []
    for t in range(100, 120):
        sl = slice(t, t + 1)
        yt, S = gd.gated_delta_update(
            q[:, sl], k[:, sl], v[:, sl], a[:, sl], b[:, sl], A_log, dt_bias, state=S
        )
        tail.append(yt)
    y_tail = mx.concatenate(tail, axis=1)

    S_all, S = np.array(S_all), np.array(S)
    y_all, y_tail = np.array(y_all), np.array(y_tail)
    assert np.max(np.abs(S - S_all)) <= 1e-4 * np.max(np.abs(S_all))
    assert np.max(np.abs(y_tail - y_all[:, 100:])) <= 1e-4 * np.max(np.abs(y_all[:, 100:]))


def test_dtypes():
    rng = np.random.default_rng(3)
    B, T, Hk, Hv, Dk, Dv = 1, 5, 2, 6, 8, 16
    h = lambda x: mx.array(np.asarray(x, dtype=np.float16))  # noqa: E731
    q = h(rng.standard_normal((B, T, Hk, Dk)))
    k = h(_unit_norm(rng.standard_normal((B, T, Hk, Dk))))
    v = h(rng.standard_normal((B, T, Hv, Dv)))
    a = h(rng.standard_normal((B, T, Hv)))
    b = h(rng.standard_normal((B, T, Hv)))
    A_log = _f32(rng.standard_normal((Hv,)))
    dt_bias = _f32(rng.standard_normal((Hv,)))
    zero_state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)

    g, beta = gd.compute_g_beta(A_log, a, b, dt_bias)
    assert g.dtype == mx.float32

    y_seq, S_seq = gd.gated_delta_sequential(q, k, v, g, beta, zero_state)
    assert y_seq.dtype == mx.float16  # dtype of q
    assert S_seq.dtype == mx.float32

    y_chk, S_chk = gd.gated_delta_chunked(q, k, v, g, beta, zero_state)
    assert y_chk.dtype == mx.float16  # dtype of v
    assert S_chk.dtype == mx.float32

    y_upd, S_upd = gd.gated_delta_update(q, k, v, a, b, A_log, dt_bias)
    assert y_upd.dtype == mx.float16 and S_upd.dtype == mx.float32

    y1, S1 = gd.gated_delta_update(q[:, :1], k[:, :1], v[:, :1], a[:, :1], b[:, :1], A_log, dt_bias)
    assert y1.dtype == mx.float16 and S1.dtype == mx.float32

    # OP-3: float32 v with float16 q and k tells the two dtype rules apart.
    v32 = _f32(np.array(v))
    y_chk32, _ = gd.gated_delta_chunked(q, k, v32, g, beta, zero_state)
    assert y_chk32.dtype == mx.float32  # dtype of v
    y_seq32, _ = gd.gated_delta_sequential(q, k, v32, g, beta, zero_state)
    assert y_seq32.dtype == mx.float16  # dtype of q


def test_g_beta_formula():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((2, 5, 6))
    b = rng.standard_normal((2, 5, 6))
    A_log = rng.standard_normal((6,))
    dt_bias = rng.standard_normal((6,))

    g, beta = gd.compute_g_beta(_f32(A_log), _f32(a), _f32(b), _f32(dt_bias))
    g_np, beta_np = _g_beta_np(A_log, a, b, dt_bias)

    assert g.dtype == mx.float32
    assert g.shape == (2, 5, 6) and beta.shape == (2, 5, 6)
    assert np.max(np.abs(np.array(g) - g_np)) <= 1e-6
    assert np.max(np.abs(np.array(beta) - beta_np)) <= 1e-6


def test_no_metal_api():
    text = Path(gd.__file__).read_text(encoding="utf-8")
    assert "metal_kernel" not in text
    assert "mx.metal" not in text
