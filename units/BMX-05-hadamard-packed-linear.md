---
id: BMX-05
title: Port the signed block Hadamard transform and the packed 2-bit linear
module: bonsai-mlx
phase: phase:packed-modules
milestone: M2
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-01, BMX-02, BMX-03, BMX-07, BMX-09, BMX-12, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [BMX-06, BMX-08, BMX-10]
---

# BMX-05 — Hadamard transform and packed linear

## Why
Every packed linear of the pack rotates its input at run time: multiply by `signs`, apply the normalized block Hadamard transform, then `quantized_matmul` (B10, N1; doc section 7.4). AirLLM has no such module; its quantization handling is commented out (`air_llm/airllm/airllm_llama_mlx.py` line 73, CHECKED; F4).

## Scope
- New `air_llm/airllm/bonsai_mlx/hadamard.py` with the first three items of interface **I5**: `hadamard_transform`, `HadamardQuantizedLinear`, `make_linear`.
- `hadamard_transform(x, block, signs, *, inverse=False)`:
  1. Remember the shape and dtype of `x`. Cast `x` to float32.
  2. When not `inverse`: `x = x * signs`.
  3. `x = mx.hadamard_transform(x.reshape(-1, block), scale=1 / math.sqrt(block)).reshape(shape)`.
  4. When `inverse`: `x = x * signs`.
  5. Cast back to the remembered dtype.
- `HadamardQuantizedLinear.__init__`: raise `ValueError` when `input_dims % group_size != 0`, when `block not in (0, 512, 1024, 2048, 4096)`, or when `block` is not 0 and `input_dims % block != 0`. Create the placeholder parameters of I5 with `mx.zeros` (`signs` with `mx.ones`), store `block`, `bits`, `group_size`, and call `self.freeze()`.
- `HadamardQuantizedLinear.__call__(x)`: when `block != 0`, `x = hadamard_transform(x, block, signs)`; return `mx.quantized_matmul(x, weight, scales, biases, transpose=True, group_size=group_size, bits=bits)`.
- `make_linear(packed_blocks, path, input_dims, output_dims)` as in I5.
- New test `air_llm/tests/test_bonsai_hadamard.py`.

## Out of scope
- The embedding (BMX-06). Reading `hadamard.json`: not needed (I1).

## Decisions
- Exact port of `prism.py` lines 11 to 23 (transform) and 26 to 58 (linear). CHECKED by reading.
- The rotation is done in float32 and cast back. Source: `prism.py` lines 14 and 15 ("The pack was calibrated with float32 rotations").
- `mx.hadamard_transform` is the Sylvester transform and is on the CPU backend. CHECKED (V2).
- `mx.quantized_matmul` with `bits=2`, `group_size=128` is on the CPU backend, and the packed layout is the one of V3. CHECKED (V3; V14 on the real `gate_proj`).
- The block whitelist is the reference's (`prism.py` line 33), not "any power of two", so that the tiny pack is also valid for the reference.
- The parameter names are `weight`, `scales`, `biases`, `signs`: the local names of I1, so `load_weights` needs no mapping.
- No output bias. Source: `prism.py` lines 108 to 111 reject it; the pack has none (V15).
- The NumPy reference in the test is `y = ((x * signs).reshape(-1, block) @ (scipy.linalg.hadamard(block) / sqrt(block))).reshape(x.shape) @ W.T`, with `W` from a local 10-line dequantizer written in the test with the V3 layout (BMX-02's helper is not used, because BMX-02 is a parallel unit).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_transform_matches_numpy` compares `hadamard_transform` with the NumPy formula for `x` of shape `(2, 3, 1536)`, block 512, random signs; max error `<= 1e-4`. It also asserts the output dtype equals the input dtype for float16 and float32.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_inverse_undoes_forward` asserts `hadamard_transform(hadamard_transform(x, 512, s), 512, s, inverse=True)` equals `x` within `1e-4`.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_linear_matches_numpy` fills a `HadamardQuantizedLinear(1024, 96, 512)` with random packed codes, scales, biases and signs, and compares the output for a float32 `x` of shape `(1, 5, 1024)` with the NumPy reference: max error `<= 1e-3`. The same with a float16 `x`: `<= 2e-2`.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_block_zero_has_no_rotation` asserts a module with `block=0` has no `signs` parameter and equals the plain dequantized matmul.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_parameter_names_and_dtypes` asserts the flattened parameter names are exactly `weight`, `scales`, `biases`, `signs`, with `uint32 (96, 64)`, `float16 (96, 8)`, `float16 (96, 8)`, `float32 (1024,)`, and that `trainable_parameters()` is empty.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_invalid_sizes` asserts `ValueError` for `input_dims=100`, for `block=256`, and for `input_dims=1536, block=1024`.
- [ ] `linux-local` `T tests/test_bonsai_hadamard.py::test_make_linear` asserts a path in `packed_blocks` gives a `HadamardQuantizedLinear` with that block, and another path gives an `nn.Linear` without a bias.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new if missing; fixed content)
- `air_llm/airllm/bonsai_mlx/hadamard.py` (new)
- `air_llm/tests/test_bonsai_hadamard.py` (new)
