---
id: BMX-09
title: "Gated delta recurrence: step, sequential and chunked forms on the CPU backend"
module: bonsai-mlx
phase: phase:layers
milestone: M3
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-01, BMX-02, BMX-03, BMX-05, BMX-07, BMX-12, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [BMX-10]
---

# BMX-09 — Gated delta recurrence

## Why
Forty-eight of the 64 layers are Gated DeltaNet layers. Their core is a recurrence over a state `S` of shape `[Dv, Dk]` per value head (doc section 7.3). AirLLM has nothing like it. The recurrence must run token by token for decode and fast for prefill (N4), and the decay must be computed with `A_log` in float32 (N6).

## Scope
- New `air_llm/airllm/bonsai_mlx/gated_delta.py`:
  - `compute_g_beta(A_log, a, b, dt_bias) -> (g, beta)`: `g = exp(-exp(A_log.astype(float32)) * softplus(a + dt_bias))`, `beta = sigmoid(b)`. `a` and `b` are `(B, T, Hv)`.
  - `gated_delta_step(q, k, v, g, beta, state) -> (y, state)`: `q`, `k` are `(B, Hv, Dk)`, `v` is `(B, Hv, Dv)`, `g` and `beta` are `(B, Hv)`, `state` is `(B, Hv, Dv, Dk)`. The five steps:
    1. `state = state * g[..., None, None]`
    2. `kv = (state * k[..., None, :]).sum(-1)`
    3. `delta = (v - kv) * beta[..., None]`
    4. `state = state + k[..., None, :] * delta[..., None]`
    5. `y = (state * q[..., None, :]).sum(-1)`, cast to `q.dtype`
  - `gated_delta_sequential(q, k, v, g, beta, state=None) -> (y, state)`: `q`, `k` are `(B, T, Hk, Dk)`, `v` is `(B, T, Hv, Dv)`. Repeat `q` and `k` over the head axis with `mx.repeat(x, Hv // Hk, axis=-2)`, start from a float32 zero state when `state` is None, loop over `t` with `gated_delta_step`, stack the outputs to `(B, T, Hv, Dv)`.
  - `gated_delta_chunked(q, k, v, g, beta, state, chunk=64) -> (y, state)`: the chunked scan, same inputs and outputs as the sequential form.
  - `gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None) -> (y, state)`: `g, beta = compute_g_beta(...)`; a float32 zero state when `state` is None; `gated_delta_chunked` when `T > 1`, else `gated_delta_sequential`.
- New test `air_llm/tests/test_bonsai_gated_delta.py`.

## Out of scope
- The Metal kernels (`gated_delta.py` lines 17 to 252, 298 to 356, 598 to 696): decision OP3.
- Masks and vectorized gating (`g.ndim == 4`), intermediate states for speculation (`gated_delta.py` lines 698 to 798): batch 1, no padding.
- The convolution, the normalization of `q` and `k`, the output norm (BMX-10).

## Decisions
- `gated_delta_step` is a port of `gated_delta.py` lines 277 to 295 without the mask. `gated_delta_sequential` is a port of lines 382 to 404. `compute_g_beta` is a port of lines 408 to 414. CHECKED by reading; the five steps equal doc section 7.3.
- `gated_delta_chunked` is a port of `gated_delta.py` lines 417 to 431 (`_invert_unit_lower`) and 434 to 513, without the mask branch (lines 451 to 454) and without the `mx.async_eval` block (lines 514 to 524, which exists for CUDA graph capture). Keep the clip of `g` to `[1e-6, 1]` (line 475), the padding to a multiple of the chunk (lines 456 to 464), and the cast of the output to `v.dtype` (line 513). CHECKED (V9): on the Linux CPU backend the reference's chunked form equals its sequential form to 2.3e-7 for T = 150.
- Value head `h` uses key head `h // (Hv // Hk)`. Source: `gated_delta.py` lines 387 to 389 and 447 to 449 (`mx.repeat` on the head axis); B19. CHECKED: `mx.repeat` gives `[0, 0, 0, 1, 1, 1]` for two heads and a factor of 3.
- The state is float32 and has shape `(B, Hv, Dv, Dk)`. Source: `gated_delta.py` lines 384 and 385 and 582 to 585; N3. CHECKED (V10).
- `A_log` is cast to float32 inside `compute_g_beta`. Source: line 409; N6.
- The dispatch of `gated_delta_update` is the reference's non-Metal branch: the chunked form for `T > 1` with scalar gating, the sequential form for `T == 1` (`gated_delta.py` lines 587 to 594). CHECKED by reading.
- The functions are not wrapped in `mx.compile`. The reference compiles `compute_g` (line 407); that is an optimization and is left out to keep the port simple.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_step_matches_numpy` compares `gated_delta_step` with a NumPy version of the five steps for `B=1, Hv=6, Dk=8, Dv=16`: max error `<= 1e-5`. `Dk != Dv`, so a swapped state orientation fails.
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_sequential_matches_numpy_loop` does the same over `T=7` with `Hk=2`, including the head repeat (`k` of key head `h // 3` is used for value head `h`).
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_chunked_equals_sequential` is parametrized over `T` in `(2, 5, 64, 65, 150)` with unit-norm `k`: max error on `y` and on the state `<= 1e-4` relative to the max absolute value.
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_state_carries_over` asserts that 100 tokens through `gated_delta_update` followed by 20 single-token calls give the same final state and the same last outputs as one call with 120 tokens: `<= 1e-4` relative.
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_dtypes` asserts that with float16 `q`, `k`, `v`, `a`, `b` and a float32 `A_log` the state is float32, `g` is float32, and `y` has the dtype of `q` (sequential form) or of `v` (chunked form).
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_g_beta_formula` asserts `g` and `beta` against NumPy for random inputs: `<= 1e-6`.
- [ ] `linux-local` `T tests/test_bonsai_gated_delta.py::test_no_metal_api` reads `gated_delta.py` as text and asserts it contains neither `metal_kernel` nor `mx.metal`.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new if missing; fixed content)
- `air_llm/airllm/bonsai_mlx/gated_delta.py` (new)
- `air_llm/tests/test_bonsai_gated_delta.py` (new)
