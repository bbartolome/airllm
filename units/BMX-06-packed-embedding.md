---
id: BMX-06
title: Port the packed embedding with the inverse rotation
module: bonsai-mlx
phase: phase:packed-modules
milestone: M2
deferred: false
blocked_by: [BMX-05]
parallel_with: [BMX-04, BMX-08, BMX-10, "Llama MLX llama3 rope_scaling (LMX-03)", "Mac torch compat Compression guard (MTC-04)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: [BMX-14]
---

# BMX-06 — Packed embedding

## Why
The token embedding of the pack is also packed. A lookup dequantizes the selected rows and then applies the inverse rotation: the Hadamard transform, then `signs` (N2). The embedding table is `[248320, 5120]`; dequantizing all of it would need 2.5 GB in float16, so only the selected rows may be expanded.

## Scope
- Append `HadamardQuantizedEmbedding(HadamardQuantizedLinear)` to `air_llm/airllm/bonsai_mlx/hadamard.py` (interface **I5**).
- `__call__(indices)`:
  1. `shape = indices.shape`; flatten the indices.
  2. `rows = mx.dequantize(weight[idx], scales[idx], biases[idx], group_size=group_size, bits=bits)`.
  3. Reshape to `(*shape, -1)` and cast to float16.
  4. When `block != 0`: `hadamard_transform(rows, block, signs, inverse=True)`.
- `as_linear(x)`: the parent's `__call__`.
- Append tests to `air_llm/tests/test_bonsai_hadamard.py`.

## Out of scope
- Tied embeddings: the pack's output head is a separate packed linear (`tie_word_embeddings` false; BMX-01 rejects true).

## Decisions
- Exact port of `prism.py` lines 61 to 83. CHECKED by reading.
- The constructor arguments keep the linear meaning: `input_dims` is the hidden width, `output_dims` is the number of rows. Source: `prism.py` lines 117 and 118 (`rows, width = original.weight.shape`; `cls(width, rows, block)`).
- The output is float16. Source: `prism.py` line 76.
- `mx.dequantize` on indexed rows runs on the CPU backend. CHECKED (V3; V14: three real rows in 0.66 s, including the load).
- NumPy reference in the test: `E = dequantize(rows)`; `out = (E.reshape(-1, block) @ (H / sqrt(block))).reshape(E.shape) * signs`.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_embedding_matches_numpy` fills a `HadamardQuantizedEmbedding(1024, 300, 512)` with random packed data and compares the rows for indices `[[7, 0, 299]]` with the NumPy reference: max error `<= 2e-3`, output shape `(1, 3, 1024)`, dtype float16.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_embedding_reads_only_selected_rows` asserts that the lookup of 3 indices on a `(248320, 512)` table finishes with a process RSS growth under 200 MB (measured with `psutil` before and after, the table itself created before the first measurement).
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_embedding_then_forward_rotation` asserts that `hadamard_transform(emb(idx), block, signs)` equals the plain dequantized rows within `2e-3` (the forward rotation undoes the inverse one).
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_as_linear` asserts `as_linear(x)` equals a `HadamardQuantizedLinear` with the same parameters.

## Files
- `air_llm/airllm/bonsai_mlx/hadamard.py`
- `air_llm/tests/test_bonsai_hadamard.py`
