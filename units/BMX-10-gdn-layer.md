---
id: BMX-10
title: "Gated DeltaNet layer: conv window, contiguous split, q/k normalization, gated norm, recurrent state"
module: bonsai-mlx
phase: phase:layers
milestone: M3
deferred: false
blocked_by: [BMX-01, BMX-05, BMX-09]
parallel_with: [BMX-04, BMX-06, BMX-08, "Llama MLX llama3 rope_scaling (LMX-03)", "Mac torch compat Compression guard (MTC-04)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: [BMX-11]
---

# BMX-10 — GDN layer

## Why
A Gated DeltaNet layer wraps the recurrence of BMX-09: it projects the input to mixed query, key and value channels, runs a causal depthwise convolution over a 4-token window, splits the channels contiguously (B19), normalizes queries and keys (N7), computes the gates, runs the recurrence, and applies a gated RMS norm and the output projection (doc section 7.3). It also owns its part of the cache: the last 3 rows of the convolution input and the float32 recurrent state (N3).

## Scope
- New `air_llm/airllm/bonsai_mlx/gdn.py`:
  - `BonsaiGatedRMSNorm(dims, eps)`: parameter `weight` (`mx.ones(dims)`). `__call__(x, gate)`: `n = mx.fast.rms_norm(x, weight, eps)`; return `(nn.silu(gate.astype(float32)) * n.astype(float32)).astype(x.dtype)`.
  - `BonsaiGatedDeltaNet` of interface **I6**.
- `__init__(config, layer_idx)`, with `p = f"model.layers.{layer_idx}.linear_attn"` and `Hk, Hv, Dk, Dv, K` from the config:
  - `in_proj_qkv = make_linear(config.packed_blocks, f"{p}.in_proj_qkv", hidden, conv_dim)`; `in_proj_z = make_linear(…, f"{p}.in_proj_z", hidden, value_dim)`; `out_proj = make_linear(…, f"{p}.out_proj", value_dim, hidden)`.
  - `in_proj_b = make_linear(…, f"{p}.in_proj_b", hidden, Hv)`; `in_proj_a = make_linear(…, f"{p}.in_proj_a", hidden, Hv)` (not in the manifest, so they are `nn.Linear` without bias).
  - `conv1d = nn.Conv1d(conv_dim, conv_dim, K, groups=conv_dim, bias=False, padding=0)`; `dt_bias = mx.ones(Hv)`; `A_log = mx.zeros(Hv)`; `norm = BonsaiGatedRMSNorm(Dv, eps=config.rms_norm_eps)`.
- `__call__(x, state)`, `x` of shape `(B, S, hidden)`:
  1. `mixed = in_proj_qkv(x)`; `z = in_proj_z(x).reshape(B, S, Hv, Dv)`; `b = in_proj_b(x)`; `a = in_proj_a(x)`.
  2. `conv_window = state[0]` or, when `state` is None, `mx.zeros((B, K - 1, conv_dim), dtype=mixed.dtype)`.
  3. `conv_in = concatenate([conv_window, mixed], axis=1)`; the new window is `conv_in[:, -(K - 1):]`.
  4. `conv_out = nn.silu(conv1d(conv_in))`, shape `(B, S, conv_dim)`.
  5. Split the last axis at `[key_dim, 2 * key_dim]` into `q`, `k`, `v`; reshape to `(B, S, Hk, Dk)`, `(B, S, Hk, Dk)`, `(B, S, Hv, Dv)`.
  6. Normalize: `eps = 1e-6 / Dk`; `q = (1 / Dk) * mx.fast.rms_norm(q, None, eps)`; `k = Dk ** -0.5 * mx.fast.rms_norm(k, None, eps)`.
  7. `out, rec = gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None if state is None else state[1])`.
  8. `out = norm(out, z)`; return `out_proj(out.reshape(B, S, value_dim))` and the new state `(new_window, rec)`.
- Raise `ValueError` when `state` is not None and `S != 1`.
- New test `air_llm/tests/test_bonsai_gdn.py`.

## Out of scope
- The layer norm before the layer and the residual (BMX-11). Masks, batches, speculation history.
- The float16 decode shortcut of the convolution (`language.py` lines 1152 to 1162 and 1212 to 1217): it runs only when the conv weight is float16 or bfloat16; the pack's is float32 (V15), so the reference itself takes the generic path.

## Decisions
- Port of `language.py` lines 1108 to 1251 for batch 1 without masks. CHECKED by reading: sizes at 1111 to 1126; the depthwise conv at 1127 to 1134; the projections at 1136 to 1141; `dt_bias` and `A_log` as bare parameters at 1143 to 1146; the forward at 1182 to 1251.
- The split is contiguous, in the order query, key, value. Source: `language.py` lines 1221 to 1228; B19. The pack's `gdn_activation_layout` is `grouped`, which BMX-01 requires.
- Normalization. Source: `language.py` lines 1164 to 1171. `rms_norm(k)` has RMS 1, so `Dk ** -0.5 * rms_norm(k)` has L2 norm 1; `q` gets `inv_scale ** 2 = 1 / Dk`, that is unit L2 times `1 / sqrt(Dk)` (N7). `mx.fast.rms_norm` with a weight of `None` is `x / sqrt(mean(x^2) + eps)`. CHECKED (V4).
- The window. Source: `language.py` lines 1189 to 1211 and `cache.py` lines 1105 to 1120: with no per-row lengths, the stored window is `source[:, length : length + width]` with `length = source.shape[1] - width`, that is the last `K - 1` rows. It is zeros at the start, in the dtype of the projection output. CHECKED (V10): the reference's window is `(1, 3, conv_dim)`.
- The depthwise convolution has weight shape `(conv_dim, K, 1)` and no padding; with `K - 1` rows in front, the output has length `S`. CHECKED (V6); the pack's tensor is `[10240, 4, 1]` (V15).
- The gated norm. Source: `language.py` lines 106 to 125 (`Qwen3_5RMSNormGated` and `_precise_swiglu`) and line 1250. The weight has width `Dv` and is used as stored (B8; doc section 7.3 last paragraph).
- `in_proj_a` and `in_proj_b` stay dense. Source: doc section 7.4 last sentence; V15 (`F32 [48, 5120]`).
- The order of `b` and `a`: `b` feeds `beta`, `a` feeds the decay. Source: `language.py` lines 1173 to 1174 and 1232 to 1239; `gated_delta.py` line 581.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_normalization_matches_numpy` checks step 6 through a small exposed helper or by calling the layer with patched projections: `k` has L2 norm 1 and `q` has L2 norm `1 / sqrt(Dk)` per head, within `1e-3`.
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_matches_numpy_single_token` runs one token through a layer built with the I3 sizes and random parameters, and compares with a NumPy re-computation of steps 2 to 8 (taking the four projection outputs and `out_proj` from the module): max error `<= 1e-3` relative.
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_state_shapes_and_dtypes` asserts that after a 5-token prefill the state is `(window, rec)` with `window.shape == (1, 3, 1792)` and `rec.shape == (1, 6, 256, 64)`, `rec.dtype == mx.float32`.
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_prefill_equals_prefill_plus_decode` asserts that the output at position 5 of a 6-token prefill equals a 5-token prefill plus one decode call, and that the two final states are equal: `<= 1e-3` relative.
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_token_by_token_equals_prefill` runs 70 tokens once (chunked path) and one at a time (step path): outputs equal `<= 1e-3` relative.
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_causal` asserts that changing token 4 does not change the outputs at positions 0 to 3.
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_parameter_names` asserts the flattened parameter names equal the local names of I1 for a GDN layer under `linear_attn.` (18 names).
- [ ] `linux-local` `T tests/test_bonsai_gdn.py::test_filled_state_with_long_input_raises` asserts `ValueError`.

## Files
- `air_llm/airllm/bonsai_mlx/gdn.py` (new)
- `air_llm/tests/test_bonsai_gdn.py` (new)
