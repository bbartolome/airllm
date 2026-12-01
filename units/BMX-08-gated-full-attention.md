---
id: BMX-08
title: "Full-attention layer: explicit head dim, q/k norm, partial RoPE, sigmoid output gate, KV state"
module: bonsai-mlx
phase: phase:layers
milestone: M3
deferred: false
blocked_by: [BMX-01, BMX-05, BMX-07]
parallel_with: [BMX-04, BMX-06, BMX-10, "Llama MLX llama3 rope_scaling (LMX-03)", "Mac torch compat Compression guard (MTC-04)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: [BMX-11]
---

# BMX-08 — Gated full attention

## Why
Sixteen of the 64 layers are full-attention layers that differ from the Llama block in four ways: the head dimension is explicit, 256 (B3); queries and keys get an RMSNorm of width 256 per head before RoPE (B4); RoPE covers the first 64 dims only (B5); the query projection is doubled and its second half is a gate, applied as a sigmoid to the attention output before `o_proj` (B6). The layer also needs its part of the cache (N3): keys and values.

## Scope
- New `air_llm/airllm/bonsai_mlx/attention.py` with `BonsaiAttention` of interface **I6**.
- `__init__(config, layer_idx)`, with `p = f"model.layers.{layer_idx}.self_attn"` and `mk = lambda name, i, o: make_linear(config.packed_blocks, f"{p}.{name}", i, o)`:
  - `q_proj = mk("q_proj", hidden, n_heads * head_dim * 2)`; `k_proj = mk("k_proj", hidden, n_kv * head_dim)`; `v_proj = mk("v_proj", hidden, n_kv * head_dim)`; `o_proj = mk("o_proj", n_heads * head_dim, hidden)`.
  - `q_norm = nn.RMSNorm(head_dim, eps=config.rms_norm_eps)`; `k_norm` the same.
  - `scale = head_dim ** -0.5`; `inv_freq = rope_inv_freq(config.rotary_dim, config.rope_theta)` stored as `self._inv_freq`. MLX leaves attributes whose name starts with `_` out of the parameters (the reference does the same with `self._inv_freq`, `rope_utils.py` line 1184).
- `__call__(x, state, offset)`, `x` of shape `(B, L, hidden)`:
  1. `q_out, keys, values = q_proj(x), k_proj(x), v_proj(x)`.
  2. `queries, gate = mx.split(q_out.reshape(B, L, n_heads, 2 * head_dim), 2, axis=-1)`; `gate = gate.reshape(B, L, n_heads * head_dim)`.
  3. `queries = q_norm(queries).transpose(0, 2, 1, 3)`; `keys = k_norm(keys.reshape(B, L, n_kv, head_dim)).transpose(0, 2, 1, 3)`; `values = values.reshape(B, L, n_kv, head_dim).transpose(0, 2, 1, 3)`.
  4. `queries = apply_partial_rope(queries, offset, self._inv_freq)`; the same for `keys`.
  5. When `state` is not None: `keys = concatenate([state[0], keys], axis=2)`; the same for `values` with `state[1]`.
  6. `mask = "causal"` when `state is None and L > 1`, else `None`. `out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask)`.
  7. `out = out.transpose(0, 2, 1, 3).reshape(B, L, n_heads * head_dim)`.
  8. Return `o_proj(out * mx.sigmoid(gate))` and the new state `(keys, values)`.
- Raise `ValueError` when `state` is not None and `L != 1`.
- New test `air_llm/tests/test_bonsai_attention.py`.

## Out of scope
- The layer norm before attention and the residual (BMX-11). Left padding, batches, quantized KV caches, the ragged Metal kernels (`language.py` lines 613 to 940).
- An `attention_bias`: BMX-01 rejects it.

## Decisions
- Port of `language.py` lines 943 to 1024 and 1026 to 1094 for the text-only, batch-1, unpadded case. CHECKED by reading: head dim at line 948; doubled `q_proj` at lines 951 to 955; `q_norm` and `k_norm` at lines 972 and 973 and their use at 1042 and 1043; the gate split at 1037 to 1040; the sigmoid gate before `o_proj` at 1024; SDPA with `scale = head_dim ** -0.5` at 949 and 1019 to 1021.
- The pack's `text_config.output_gate_type` is `"swish"`. No file of `qwen3_5/` or `prism_hadamard_qwen35/` reads that field (CHECKED with `grep`), and this port does not read it either. The reference's attention gate is a sigmoid (`language.py` line 1024). The silu (swish) gate is the one of the GDN output norm (`language.py` lines 122 to 125), which BMX-10 ports.
- The norms are applied to the last axis of `(B, L, heads, head_dim)`, so they are per head, with one learned weight of width `head_dim` shared by the heads (weights `q_norm.weight` and `k_norm.weight` are `[256]`, V15).
- The state stores the keys of the `n_kv` heads only, after norm and RoPE. Source: `language.py` line 1093 (`cache.update_and_fetch(keys, values)` after the rotation). MLX's SDPA accepts fewer key heads than query heads and maps query head `h` to key head `h // (n_heads / n_kv)`. CHECKED (V5). So no repeat is stored (this is also 6 times smaller than the layout doc section 5.1 criticizes).
- The state is a plain tuple that grows by concatenation; no preallocated buffer (`cache.py` lines 508 to 531 use steps of 256; not ported, because the cache is evaluated once per layer per token anyway).
- `mask="causal"` is a string accepted by `mx.fast.scaled_dot_product_attention` on the CPU backend. CHECKED (V5).
- `nn.RMSNorm` with a float32 weight returns float32 for a float16 input. CHECKED (V4). No extra cast is added.
- The test checks the projections through the module's own packed linears (they are proven by BMX-05) and re-computes steps 2 to 8 in NumPy.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_matches_numpy_prefill` builds a `BonsaiAttention` from a config with the I3 sizes, fills all parameters with random values (the test builds its own data and does not import `tests/bonsai_fixtures.py`, because BMX-02 is not a blocker of this unit: packed `weight` as random `uint32`, `scales` and `biases` as `0.02 * randn` in float16, `signs` as random `±1`, norm weights `1 + 0.1 * randn`), runs `x` of shape `(1, 5, 512)` with `state=None, offset=0`, and compares with the NumPy re-computation of steps 2 to 8 (using the module's `q_proj`, `k_proj`, `v_proj`, `o_proj` outputs as inputs to the reference): max error `<= 1e-3` relative to the max absolute output.
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_state_shapes` asserts the returned state is `(keys, values)` with shapes `(1, 2, 5, 128)` each, and after one decode step `(1, 2, 6, 128)`.
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_prefill_equals_prefill_plus_decode` asserts that the output for position 5 of a 6-token prefill equals the output of a 5-token prefill followed by one decode call with `offset=5`: max error `<= 1e-3` relative.
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_causal` asserts that changing token 4 of the input does not change the outputs at positions 0 to 3.
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_offset_matters` asserts that the decode output with `offset=5` differs from the one with `offset=0` (RoPE is applied).
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_parameter_names` asserts the flattened parameter names equal the local names of I1 for an attention layer under `self_attn.` (18 names: 4 packed modules × 4, `q_norm.weight`, `k_norm.weight`).
- [ ] `linux-local` `T tests/test_bonsai_attention.py::test_filled_state_with_long_input_raises` asserts `ValueError`.

## Files
- `air_llm/airllm/bonsai_mlx/attention.py` (new)
- `air_llm/tests/test_bonsai_attention.py` (new)
