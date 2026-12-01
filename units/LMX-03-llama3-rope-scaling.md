---
id: LMX-03
title: Apply llama3 rope_scaling to the RoPE frequencies
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
deferred: false
blocked_by: [LMX-01, LMX-02]
parallel_with: ["Bonsai MLX config reader (BMX-01)", "Bonsai MLX key map and key index (BMX-03)", "Bonsai MLX Hadamard transform and packed linear (BMX-05)", "Bonsai MLX partial RoPE (BMX-07)", "Bonsai MLX gated delta recurrence (BMX-09)", "Bonsai MLX sampler and generation defaults (BMX-12)", "Mac torch compat Compression guard (MTC-04)"]
unblocks: [LMX-04]
---

# LMX-03 — llama3 rope_scaling

## Why
Llama 3.1 and later configs set `rope_scaling` with `rope_type` `llama3` (factor 8.0, low_freq_factor 1.0, high_freq_factor 4.0, original_max_position_embeddings 8192). The MLX class never reads it and uses plain RoPE (`air_llm/airllm/airllm_llama_mlx.py` lines 32 to 33, 53 to 72 and 107 to 109, CHECKED; no match for `rope_scaling` in `air_llm/airllm/`). The output can differ from the reference (L12, NECESSARY for Llama 3.1 and later).

## Scope
- `ModelArgs` gets a field `rope_scaling: Optional[dict] = None`. `get_model_args_from_config` copies `config.rope_scaling` when present, else `config.rope_parameters` when its `rope_type` is `llama3`.
- A function `llama3_rope_inv_freqs(head_dim, base, rope_scaling) -> list[float]` in pure Python (`math` only), returning the `head_dim // 2` **inverse frequencies** (radians per position):
  1. `inv_freq[i] = 1 / base ** (2 * i / head_dim)`.
  2. `low_wavelen = original_max_position_embeddings / low_freq_factor`; `high_wavelen = original_max_position_embeddings / high_freq_factor`.
  3. For each `i`: `wavelen = 2 * pi / inv_freq[i]`. When `wavelen > low_wavelen`: `inv_freq[i] / factor`. When `wavelen < high_wavelen`: unchanged. Otherwise: `smooth = (original_max_position_embeddings / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)` and the value is `(1 - smooth) * inv_freq[i] / factor + smooth * inv_freq[i]`.
- In `Attention.__init__`: when `args.rope_scaling` has `rope_type` `llama3`, build `nn.RoPE(args.head_dim, traditional=args.rope_traditional, base=args.rope_theta, freqs=mx.array([1.0 / f for f in llama3_rope_inv_freqs(...)]))`. The `freqs` argument of `nn.RoPE` is the **wavelength** of each pair, so the inverse frequencies must be inverted before they are passed. When `nn.RoPE` does not accept `freqs`, raise `RuntimeError` naming the needed mlx version.
- Any other `rope_type` that is not `default` or absent: `warnings.warn` that it is not supported and plain RoPE is used.
- Tests in `air_llm/tests/test_mlx_rope_theta.py` (the pure function and the config copy) and `air_llm/tests/test_mlx_llama_generate.py` (the module).

## Out of scope
- YaRN, linear and dynamic scaling. The effect on a real Llama 3.1 checkpoint (DAM-06).

## Decisions
- `nn.RoPE` accepts `freqs` in mlx 0.32.5. CHECKED (V16). The minimum version is not known; the constructor check turns an old mlx into a clear error (L12: "needs a checked mlx version").
- `freqs` is a wavelength, not an inverse frequency. CHECKED (V18): `mlx/nn/layers/positional_encoding.py` line 29 ("The wavelength of each rotated pair") and lines 77 to 78 (unrotated features get an infinite wavelength); a probe with `freqs = 1 / inv_freq` equals a NumPy rotation by `pos * inv_freq` to 2e-7 and equals plain `nn.RoPE(base=...)`; passing `inv_freq` itself gives an error of 7.3.
- The pairing of `nn.RoPE(traditional=False)` is the half split: dim `i` pairs with dim `i + head_dim / 2`, `out1 = x1 cos - x2 sin`, `out2 = x1 sin + x2 cos`. CHECKED (V18).
- The formula of step 3 is the one of `transformers.modeling_rope_utils._compute_llama3_parameters`, which returns inverse frequencies. CHECKED: the function exists in transformers 5.24.1. ASSUMED (A9): it exists under that name in 4.49 to 5.x; the first test skips to a fixed-point test when it does not.
- The NumPy rotation test must fail when the inversion is missing or wrong. It does: the reference rotates by `pos * inv_freq` for all `head_dim / 2` pairs, and only the first pair (`inv_freq = 1`) is unchanged by an inversion. The test therefore asserts the error over the pairs with index `>= 1` separately, and it has a negative case that builds `nn.RoPE` with the inverse frequencies and asserts an error above 0.1.
- `llama3_rope_inv_freqs` uses no `mlx`, so the mocked-`mlx` test path can import and test it (module decision). The `mx.array(...)` call is inside `Attention.__init__`, which the mock path never runs.
- The frequencies are per head dim (`args.head_dim`), as `nn.RoPE(args.head_dim, ...)` at line 107.

## Acceptance criteria
- [x] `linux-local` `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_llama3_inv_freqs_match_transformers` compares `llama3_rope_inv_freqs(128, 500000.0, {"factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192, "rope_type": "llama3"})` with `transformers.modeling_rope_utils._compute_llama3_parameters` on a `LlamaConfig` with the same values: max relative error `<= 1e-6`. The test skips with a clear reason when that function cannot be imported, and then `::test_llama3_freqs_fixed_points` must pass: the first frequency is 1.0 (unchanged), the last equals `inv_freq[-1] / 8.0`.
- [x] `linux-local` `::test_rope_scaling_is_copied` asserts `args.rope_scaling["rope_type"] == "llama3"` for a config that sets `rope_scaling`, and `None` for one that does not. Passes with `--noconftest` too.
- [x] `linux-local` `T tests/test_mlx_llama_generate.py::test_llama3_rope_rotation_matches_numpy` builds `Attention(args)` with the scaling and compares `attention.rope(x, offset=5)` for a random `(1, 4, 6, 16)` input with a NumPy half-split rotation by `pos * inv_freq`, `inv_freq` from `llama3_rope_inv_freqs`: max error `<= 1e-4` over all pairs and over the pairs with index `>= 1`. `::test_wrong_inversion_is_detected` builds `nn.RoPE(16, freqs=mx.array(inv_freqs))` (not inverted) and asserts the same comparison gives an error `> 0.1`.
- [x] `linux-local` `::test_llama3_scaling_changes_generation_inputs` asserts that `Attention.rope` output differs between a config with and without the scaling for position 200 (the low frequencies change).
- [x] `linux-local` `::test_tiny_model_with_llama3_scaling_generates` builds the tiny checkpoint with `config_overrides={"rope_scaling": {...}}` and asserts `generate(ids, max_new_tokens=3)` returns a `str`.
- [x] `linux-local` `::test_unsupported_rope_type_warns` asserts a `UserWarning` for `rope_type` `yarn`.
- [x] `linux-local` `T tests/test_mlx_rope_theta.py --noconftest` passes.

## Files
- `air_llm/airllm/airllm_llama_mlx.py`
- `air_llm/tests/test_mlx_rope_theta.py`
- `air_llm/tests/test_mlx_llama_generate.py`
