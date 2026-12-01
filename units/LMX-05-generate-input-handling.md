---
id: LMX-05
title: Mask in the weight dtype, 1-D input, max_new_tokens default
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
deferred: false
blocked_by: [LMX-04]
parallel_with: ["Bonsai MLX decoder layer and cache (BMX-11)", "Bonsai MLX model class constructor (BMX-13)", "Bonsai MLX package exports resolve check (BMX-24)"]
unblocks: [LMX-06]
---

# LMX-05 — Generate input handling

## Why
Three faults of `generate` in the MLX class (`air_llm/airllm/airllm_llama_mlx.py`, CHECKED by reading):
- L3: the causal mask is cast to the dtype of a freshly made `nn.Embedding`, before the weights load (lines 315 to 317). That dtype is float32 (CHECKED, V1 probe: the default float is float32), while the weights are float16, so the mask promotes the scores and the residual stream (doc section 5.4).
- L4: a one-dimensional token list fails with `IndexError` at `x.shape[1]` (line 309).
- L11: `max_new_tokens` defaults to `None`, and `len(tokens) >= None` raises `TypeError` after the whole prefill (lines 290 and 297).

## Scope
- L3: move the mask cast after `self.tok_embeddings.update(...)` (line 323), so it uses the dtype of the loaded embedding weight.
- L4: in `_coerce_to_mlx_array` (lines 192 to 205): after the conversion, when the array has one dimension, add a leading batch axis. More than two dimensions raises `ValueError`.
- L11: `generate(self, x, temperature=0, max_new_tokens=20, **kwargs)`; a value that is not an int `>= 1` raises `ValueError` before any weight is loaded.
- Tests appended to `air_llm/tests/test_mlx_llama_generate.py`; update `air_llm/tests/test_mlx_input_types.py` for the 1-D case; replace `test_missing_max_new_tokens_raises_today` of LMX-01.

## Out of scope
- Batch size above 1 (doc section 5.3, no change ID): it still fails; this unit adds a clear `ValueError` for it only if that costs one line in `generate`, otherwise nothing.
- EOS stop, `temperature`, warnings for ignored options (module decision).

## Decisions
- L3 is solved by the order of two statements, not by changing how weights are stored (module decision). Source: L3 ("Create the causal mask after the weights load, or cast it to the loaded dtype").
- The default of 20 is the value the README quick start passes (`README.md` line 134, CHECKED). Source: L11 ("Give `max_new_tokens` a default value, or raise a clear error"): both are done.
- The 1-D fix is at the conversion helper, as L4 says ("fix site" lines 192 to 205).
- The cache dtype after the fix (float16 in every layer) is observable on Linux through `model_generate`'s cache only indirectly; the test checks the mask dtype by capturing the `mask` argument of `TransformerBlock.__call__` with a wrapper.

## Acceptance criteria
- [x] `linux-local` `T tests/test_mlx_llama_generate.py::test_mask_has_weight_dtype` wraps `TransformerBlock.__call__` to record `mask.dtype` during the prefill and asserts it is `mx.float16` (the dtype of the loaded embedding).
- [x] `linux-local` `::test_residual_stream_stays_float16` records the dtype of `x` entering layer 1 and asserts `mx.float16`.
- [x] `linux-local` `::test_one_dimensional_input` asserts `generate(np.array([1, 3, 4]), max_new_tokens=3)` equals `generate(np.array([[1, 3, 4]]), max_new_tokens=3)`.
- [x] `linux-local` `T tests/test_mlx_input_types.py` has a new test asserting `_coerce_to_mlx_array([1, 2, 3]).shape == (1, 3)` and `ValueError` for a 3-D input; the three existing tests still pass.
- [x] `linux-local` `::test_default_max_new_tokens` asserts `generate(ids)` returns a `str` and that `model_generate` was advanced 20 times (count with a wrapper).
- [x] `linux-local` `::test_invalid_max_new_tokens` asserts `ValueError` for `0` and for `None`, and that no shard was read before the error (wrap the persister's `load_model` with a counter: 0 calls).
- [x] `linux-local` `T tests/test_mlx_rope_theta.py --noconftest` passes.

## Files
- `air_llm/airllm/airllm_llama_mlx.py`
- `air_llm/tests/test_mlx_llama_generate.py`
- `air_llm/tests/test_mlx_input_types.py`
