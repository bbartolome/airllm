"""Partial rotary position encoding of the first rotary_dim dims of each head (B5)."""

import mlx.core as mx


def rope_inv_freq(rotary_dim: int, theta: float) -> mx.array:
    if rotary_dim % 2:
        raise ValueError(f"rotary_dim={rotary_dim} must be even")
    exponent = mx.arange(0, rotary_dim, 2).astype(mx.float32) / rotary_dim
    return 1.0 / (theta ** exponent)  # float32, shape (rotary_dim // 2,); rope_utils.py line 1044


def _rotate_half(v, half: int):
    return mx.concatenate([-v[..., half:], v[..., :half]], axis=-1)  # rope_utils.py lines 1290 to 1293


def apply_partial_rope(x, offset: int, inv_freq):
    half = inv_freq.shape[0]  # R / 2
    rot = 2 * half            # R: the rotated dims
    if rot > x.shape[-1]:
        raise ValueError(f"rotary dim {rot} is larger than head dim {x.shape[-1]}")
    pos = mx.arange(offset, offset + x.shape[-2]).astype(mx.float32)
    freqs = pos[:, None] * inv_freq[None, :]       # (L, R / 2)
    emb = mx.concatenate([freqs, freqs], axis=-1)  # (L, R)
    cos, sin = mx.cos(emb), mx.sin(emb)
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    out = (x_rot * cos + _rotate_half(x_rot, half) * sin).astype(x.dtype)
    if x_pass.shape[-1] == 0:
        return out
    return mx.concatenate([out, x_pass], axis=-1)
