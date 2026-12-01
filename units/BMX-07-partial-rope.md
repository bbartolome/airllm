---
id: BMX-07
title: Rotary position encoding on the first rotary_dim dims of each head
module: bonsai-mlx
phase: phase:layers
milestone: M3
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-01, BMX-02, BMX-03, BMX-05, BMX-09, BMX-12, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [BMX-08]
---

# BMX-07 — Partial RoPE

## Why
The full-attention layers rotate only the first 64 of the 256 dimensions of each head, with `rope_theta` 1e7 (B5). The MLX Llama class applies `nn.RoPE` to the whole head with a top-level `rope_theta` (`air_llm/airllm/airllm_llama_mlx.py` lines 107 to 109, CHECKED), which is wrong for this pack.

## Scope
- New `air_llm/airllm/bonsai_mlx/rope.py`:
  - `rope_inv_freq(rotary_dim: int, theta: float) -> mx.array`: float32, shape `(rotary_dim // 2,)`, value `1 / theta ** (arange(0, rotary_dim, 2) / rotary_dim)`.
  - `apply_partial_rope(x, offset: int, inv_freq) -> mx.array`: `x` is `(B, H, L, D)`. With `R = 2 * inv_freq.shape[0]`:
    1. `pos = arange(offset, offset + L)` as float32; `freqs = pos[:, None] * inv_freq[None, :]`, shape `(L, R / 2)`.
    2. `emb = concatenate([freqs, freqs], axis=-1)`, shape `(L, R)`; `cos = cos(emb)`, `sin = sin(emb)`.
    3. `x_rot = x[..., :R]`, `x_pass = x[..., R:]`.
    4. `rotate_half(v) = concatenate([-v[..., R/2:], v[..., :R/2]], axis=-1)`.
    5. `out = (x_rot * cos + rotate_half(x_rot) * sin)` cast to `x.dtype`, then `concatenate([out, x_pass], axis=-1)`.
  - Raise `ValueError` when `R > D` or `rotary_dim` is odd.
- New test `air_llm/tests/test_bonsai_rope.py`.

## Out of scope
- mRoPE with different positions per axis (B7, OPTIONAL: text-only input does not need it). YaRN scaling (`language.py` lines 45 to 55): the pack's `rope_type` is `default` (CHECKED in `config.json`).
- Applying the rotation inside attention (BMX-08).

## Decisions
- The formula is the reference's text-only path. Sources, all CHECKED by reading: `rope_utils.py` line 1044 (`compute_inv_freq`), lines 1236 to 1238 (`emb = concatenate([freqs, freqs])`, cos, sin), lines 1290 to 1293 (`rotate_half`), lines 1339 to 1357 (rotate the first `rotary_dim` dims, pass the rest, cast back). The reference builds the rotary embedding with `dim = int(head_dim * partial_rotary_factor)` (`language.py` lines 975 and 976).
- For text, the reference passes three equal rows of positions (`language.py` lines 1064 to 1066). ASSUMED (A7): the mRoPE layout then equals plain RoPE; BMX-19 proves it numerically against mlx-vlm.
- `nn.RoPE` is not used, although mlx 0.32.5 has a `partial_rotary_factor` argument (V16): its pairing was not checked, and the explicit formula does not depend on the mlx version.
- `inv_freq` is passed in, so a layer computes it once.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_rope.py::test_inv_freq` asserts shape `(32,)` for `rotary_dim=64`, first value 1.0, last value `1e7 ** (-62 / 64)` within `1e-6` relative.
- [ ] `linux-local` `T tests/test_bonsai_rope.py::test_matches_numpy` compares with a NumPy version of the five steps for `x` of shape `(1, 4, 6, 128)`, `rotary_dim=32`, `theta=1e7`, `offset=3`; max error `<= 1e-5`.
- [ ] `linux-local` `T tests/test_bonsai_rope.py::test_pass_through_dims_unchanged` asserts `out[..., 32:]` equals `x[..., 32:]` exactly.
- [ ] `linux-local` `T tests/test_bonsai_rope.py::test_offset_equals_slice` asserts that rotating positions `0..5` and taking the last row equals rotating one row with `offset=5`.
- [ ] `linux-local` `T tests/test_bonsai_rope.py::test_relative_property` asserts that the dot product of the rotated parts of `rope(q, m)` and `rope(k, n)` is the same for `(m, n) = (2, 5)` and `(10, 13)` within `1e-4`.
- [ ] `linux-local` `T tests/test_bonsai_rope.py::test_dtype_kept` asserts a float16 input gives a float16 output.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new if missing; fixed content)
- `air_llm/airllm/bonsai_mlx/rope.py` (new)
- `air_llm/tests/test_bonsai_rope.py` (new)
