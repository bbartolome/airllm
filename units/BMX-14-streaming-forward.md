---
id: BMX-14
title: "Streaming forward pass: one component in memory at a time, prefill and decode step"
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: [BMX-06, BMX-11, BMX-13]
parallel_with: [BMX-16, BMX-17, "Llama MLX constructor checks and cleanup (LMX-06)"]
unblocks: [BMX-15, BMX-19]
---

# BMX-14 — Streaming forward

## Why
AirLLM's method is to hold one layer in memory at a time. For the pack this means: load a component from `model.safetensors`, build its module, run it, keep only its state, and free it (N10 at run time; doc section 5.1). The MLX Llama class does this for one block type and one cache layout (`air_llm/airllm/airllm_llama_mlx.py` lines 304 to 476, CHECKED); the pack needs the two layer types, the packed embedding and head, and the cache of BMX-11.

## Scope
Add to `AirLLMBonsaiMlx` in `air_llm/airllm/bonsai_mlx/model.py`:
- `make_cache(self) -> BonsaiCache`: `make_cache(self.config)`.
- `forward(self, input_ids, cache) -> mx.array`. `input_ids` is an `mx.array` of shape `(1, L)` with an integer dtype. Steps:
  1. `ValueError` when the shape is not `(1, L)` with `L >= 1`; when `cache.offset > 0 and L != 1`; when `cache.offset + L > config.max_position_embeddings`.
  2. Embedding: build `HadamardQuantizedEmbedding(hidden, vocab, block)` with the block of `packed_blocks["model.embed_tokens"]`, `load_weights(list(self.weights.load("embed").items()), strict=True)`, `h = emb(input_ids)`, `mx.eval(h)`, drop the module.
  3. For `i` in `0 .. num_hidden_layers - 1`: build `BonsaiDecoderLayer(config, i)`; `load_weights(..., strict=True)` from `self.weights.load(f"layers.{i}")`; `h, cache.layers[i] = layer(h, cache.layers[i], cache.offset)`; `mx.eval(h, cache.layers[i])`; drop the layer; `mx.clear_cache()`.
  4. Final norm: `nn.RMSNorm(hidden, eps)` loaded from `"norm"`; `h = norm(h[:, -1:, :])`.
  5. Head: `make_linear(config.packed_blocks, "lm_head", hidden, vocab)` loaded from `"lm_head"`; `logits = head(h)[:, -1, :].astype(mx.float32)`; `mx.eval(logits)`; drop the module; `mx.clear_cache()`.
  6. `cache.offset += L`; return `logits`, shape `(1, vocab)`.
- When `self.show_memory_util` is True, print one line per component with the process RSS from `psutil` (import `psutil` inside that branch).
- New test `air_llm/tests/test_bonsai_forward.py`.

## Out of scope
- Sampling and the token loop (BMX-15). Prefetching the next layer from disk. A resident mode (OP4). A second prefill call on a filled cache (OP10).

## Decisions
- One component in memory at a time: every module is a local variable of `forward` and is dropped before the next load. Source: AirLLM's method (doc section 5.1 describes the same loop in the Llama class, lines 343 to 362); N10.
- The final norm is applied to the last position only, and the head too. The Llama class also projects only `x[:, -1]` (line 383). RMSNorm is per position, so this equals norming everything and taking the last row. The reference norms all positions (`language.py` line 1474) and projects what the caller asks for (`base.py` lines 64 to 80).
- `mx.eval` after each layer forces the computation while the weights are alive; `mx.clear_cache()` returns the buffer cache after each layer (doc section 5.1: "No cache is cleared"). CHECKED (V1 probe): `mx.clear_cache` and `mx.get_peak_memory` exist on the CPU backend.
- `strict=True` loading makes a wrong key layout fail at the first layer (V8).
- The embedding returns float16 and the residual stream becomes float32 after the first layer norm (V3, V4). The logits are cast to float32 for the sampler.
- The position limit is `max_position_embeddings` (262144 in the pack). No other context check (OP10).
- ASSUMED (A3): the tiny pack gives finite logits. The first criterion proves it.

## Acceptance criteria
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_prefill_logits` runs `forward` on `[[1, 2, 3, 4, 5]]` with a fresh cache on the tiny pack and asserts: shape `(1, 248320)`, dtype float32, all finite, `cache.offset == 5`, `cache.layers[0]` is a GDN state with shapes `(1, 3, 1792)` and `(1, 6, 256, 64)`, `cache.layers[3]` is a KV state with shapes `(1, 2, 5, 128)`.
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_decode_step_equals_longer_prefill` asserts that prefill of `[1, 2, 3, 4, 5]` followed by `forward([[6]])` gives the same logits as a prefill of `[1, 2, 3, 4, 5, 6]`: same argmax, and max absolute difference `<= 1e-3 *` the max absolute logit.
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_three_decode_steps_equal_prefill` does the same for three single-token steps against a prefill of 8 tokens.
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_component_load_order` wraps `self.weights.load` and asserts one call per component per `forward`, in the order `embed`, `layers.0` … `layers.7`, `norm`, `lm_head`.
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_no_module_survives` asserts that after `forward` no attribute of the model object is an `nn.Module` or holds one, and that `gc.get_objects()` contains no `BonsaiDecoderLayer` after `gc.collect()`.
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_greedy_tokens_are_distinct` starts from the prompt `[[1, 2, 3]]` (the ids of `"a b c"`, the prompt BMX-15, BMX-18 and BMX-20 use), feeds the argmax back for 8 steps and asserts all logits are finite and the 8 tokens are pairwise different and none is 248046 or 248044 (precondition of the EOS tests of BMX-15 and BMX-18; when it fails, change the default `seed` of `tiny_pack_dir` in `conftest.py` in this unit and record the seed here).
- [x] `linux-local` `T tests/test_bonsai_forward.py::test_invalid_inputs` asserts `ValueError` for a `(2, 3)` input, for a 1-D input, and for `L == 2` on a filled cache.
- [x] `linux-local` The whole file runs in under 120 s on the planning host.

## Files
- `air_llm/airllm/bonsai_mlx/model.py`
- `air_llm/tests/test_bonsai_forward.py` (new)
- `air_llm/tests/conftest.py` (only when the seed of `tiny_pack_dir` must change; see the sixth criterion)
