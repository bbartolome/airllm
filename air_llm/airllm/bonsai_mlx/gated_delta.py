"""Gated delta recurrence for the Gated DeltaNet layers (CPU-portable MLX ops).

Ported from mlx-vlm's ``qwen3_5/gated_delta.py`` ops path: the step, the
sequential loop, and the chunked scan, without masks and without the
vectorized gating. Shapes: q, k ``(B, T, Hk, Dk)``; v ``(B, T, Hv, Dv)``;
g, beta ``(B, T, Hv)``; state ``(B, Hv, Dv, Dk)`` in float32.
"""

import mlx.core as mx
from mlx import nn


def compute_g_beta(A_log, a, b, dt_bias):
    g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    return g, mx.sigmoid(b)


def gated_delta_step(q, k, v, g, beta, state):
    # q, k: (B, Hv, Dk); v: (B, Hv, Dv); g, beta: (B, Hv); state: (B, Hv, Dv, Dk)
    state = state * g[..., None, None]
    kv = (state * k[..., None, :]).sum(-1)
    delta = (v - kv) * beta[..., None]
    state = state + k[..., None, :] * delta[..., None]
    y = (state * q[..., None, :]).sum(-1)
    return y.astype(q.dtype), state


def gated_delta_sequential(q, k, v, g, beta, state=None):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    if (rf := Hv // Hk) > 1:
        q = mx.repeat(q, rf, axis=-2)
        k = mx.repeat(k, rf, axis=-2)
    if state is None:
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    ys = []
    for t in range(T):
        y, state = gated_delta_step(q[:, t], k[:, t], v[:, t], g[:, t], beta[:, t], state)
        ys.append(y)
    return mx.stack(ys, axis=1), state


def _invert_unit_lower(Tmat, C):
    """Inverse of a batched unit lower-triangular matrix ``Tmat`` (``[..., C, C]``)
    by forward substitution, batched over all chunks and heads."""
    X = mx.broadcast_to(mx.eye(C, dtype=mx.float32), Tmat.shape) + mx.zeros_like(Tmat)
    rows = [X[..., 0:1, :]]
    for i in range(1, C):
        Tij = Tmat[..., i : i + 1, :i]
        Xj = mx.concatenate(rows, axis=-2)
        rows.append(X[..., i : i + 1, :] - Tij @ Xj)
    return mx.concatenate(rows, axis=-2)


def gated_delta_chunked(q, k, v, g, beta, state, chunk=64):
    B, T, Hk, Dk = q.shape
    Hv, Dv = v.shape[-2:]
    C = chunk
    in_dtype = v.dtype
    if (rf := Hv // Hk) > 1:
        q = mx.repeat(q, rf, -2)
        k = mx.repeat(k, rf, -2)
    pad = (C - T % C) % C
    if pad:
        q = mx.concatenate([q, mx.zeros((B, pad, Hv, Dk), q.dtype)], axis=1)
        k = mx.concatenate([k, mx.zeros((B, pad, Hv, Dk), k.dtype)], axis=1)
        v = mx.concatenate([v, mx.zeros((B, pad, Hv, Dv), v.dtype)], axis=1)
        g = mx.concatenate([g, mx.ones((B, pad, Hv), g.dtype)], axis=1)
        beta = mx.concatenate([beta, mx.zeros((B, pad, Hv), beta.dtype)], axis=1)
    Tp = T + pad
    nC = Tp // C

    def rc(x, D):
        return x.reshape(B, nC, C, Hv, D).transpose(0, 3, 1, 2, 4).astype(mx.float32)

    q, k, v = rc(q, Dk), rc(k, Dk), rc(v, Dv)  # [B,Hv,nC,C,D]
    g = g.reshape(B, nC, C, Hv).transpose(0, 3, 1, 2)  # [B,Hv,nC,C]
    beta = beta.reshape(B, nC, C, Hv).transpose(0, 3, 1, 2)

    # clip g off 0: log(0) = -inf would poison the decay ratios with NaN.
    lcg = mx.cumsum(mx.log(mx.clip(g, 1e-6, 1.0)), axis=-1)
    cumg = mx.exp(lcg)
    lower_incl = mx.tril(mx.ones((C, C), mx.float32), 0)
    strict_lower = mx.tril(mx.ones((C, C), mx.float32), -1)
    # mask the exponent to the lower triangle BEFORE exp (upper would overflow).
    diff = mx.where(lower_incl > 0, lcg[..., :, None] - lcg[..., None, :], -1e30)
    dr = mx.exp(diff)

    KK = k @ mx.swapaxes(k, -1, -2)
    A = beta[..., :, None] * dr * KK * strict_lower
    Tinv = _invert_unit_lower(mx.eye(C, dtype=mx.float32) + A, C)

    kbeta = (beta * cumg)[..., :, None] * k
    U0 = Tinv @ (beta[..., :, None] * v)  # [B,Hv,nC,C,Dv]
    Kt = Tinv @ kbeta  # [B,Hv,nC,C,Dk]
    M = dr * (q @ mx.swapaxes(k, -1, -2)) * lower_incl
    Qeff = cumg[..., :, None] * q - M @ Kt
    MU0 = M @ U0
    cumg_last = cumg[..., -1]
    ratio_last = mx.exp(lcg[..., -1, None] - lcg)  # cumg_last/cumg_i

    S = (
        state.astype(mx.float32)
        if state is not None
        else mx.zeros((B, Hv, Dv, Dk), mx.float32)
    )
    ys = []
    for c in range(nC):
        St = mx.swapaxes(S, -1, -2)  # [B,Hv,Dk,Dv]
        ys.append(MU0[:, :, c] + Qeff[:, :, c] @ St)  # [B,Hv,C,Dv]
        Uc = U0[:, :, c] - Kt[:, :, c] @ St
        Uscaled = ratio_last[:, :, c][..., None] * Uc
        S = (
            cumg_last[:, :, c][..., None, None] * S
            + mx.swapaxes(Uscaled, -1, -2) @ k[:, :, c]
        )
    Y = mx.stack(ys, axis=2).transpose(0, 2, 3, 1, 4).reshape(B, Tp, Hv, Dv)[:, :T]
    Y = Y.astype(in_dtype)
    return Y, S


def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None):
    g, beta = compute_g_beta(A_log, a, b, dt_bias)
    if state is None:
        B, _, _, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if q.shape[1] > 1:
        return gated_delta_chunked(q, k, v, g, beta, state)
    return gated_delta_sequential(q, k, v, g, beta, state)
