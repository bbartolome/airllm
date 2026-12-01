---
id: BMX-19
title: Parity with the mlx-vlm reference on the tiny pack, on Linux
module: bonsai-mlx
phase: phase:hardening
milestone: M5
deferred: false
blocked_by: [BMX-14]
parallel_with: [BMX-15, "Mac torch compat Torch class exports on macOS (MTC-02)", "Mac torch compat MLX Llama requires the MLX persister (MTC-09)"]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)"]
---

# BMX-19 — Parity with mlx-vlm on the tiny pack

## Why
The real-pack comparison with mlx-vlm needs a Mac (DAM-02). But the mlx-vlm reference itself runs on the Linux CPU backend with a tiny Bonsai-shaped model (CHECKED, V10). Loading the same tiny pack into the reference and into the new class proves the port, including the assumptions on RoPE (A7), the head mapping, the normalization and the cache, long before a Mac is available.

## Scope
- New test `air_llm/tests/test_bonsai_parity_mlx_vlm.py`. It starts with `pytest.importorskip("mlx_vlm")`, so it skips in the first venv and runs in the second (`linux-vlm`).
- Reference construction in the test, from the tiny pack's `config.json`:
  1. `cfg = mlx_vlm.models.qwen3_5.config.TextConfig(**text_config)` with only the fields `TextConfig` declares (drop `layer_types`).
  2. `lm = mlx_vlm.models.qwen3_5.language.LanguageModel(cfg, SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2), image_token_id=248056, video_token_id=248057, image_token_index=248056, video_token_index=248057, vision_start_token_id=248053, vision_end_token_id=248054, text_config=cfg))`.
  3. For each record of `modules`: replace the module at `path` with `HadamardQuantizedEmbedding` or `HadamardQuantizedLinear` of `mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35`, as `prism.py` lines 89 to 119 do (`rows, width = original.weight.shape`; `cls(width, rows, block)`; `lm.update_modules(tree_unflatten(replacements))`).
  4. Load every `language_model.*` tensor of the tiny pack, with the `language_model.` prefix removed, with `lm.load_weights(pairs, strict=True)`.
  5. `cache = lm.make_cache()`; `out = lm(mx.array([[1, 2, 3, 4, 5]]), cache=cache)`; `ref_logits = out.logits[:, -1, :]`; then feed the argmax back for 7 steps.
- Comparison with `AirLLMBonsaiMlx(tiny_pack_dir)`: the same prompt through `forward`, the same 7 greedy steps.

## Out of scope
- The real pack (DAM-02). The vision tower. Any change to product code: a mismatch found here is fixed in the unit that owns the module, and this unit waits.
- Making mlx-vlm a dependency of AirLLM. Only this test imports it.

## Decisions
- The reference is built by hand from `LanguageModel`, not with `mlx_vlm.load`, because `load` needs the processor files and the vision tower. CHECKED (V10): this construction runs; `LanguageModel` needs the namespace object for `get_rope_index` (`language.py` line 1538).
- The tiny pack is valid for the reference because its block is 512 and its quantization is 2 bit, group 128 (BMX-02 decisions).
- The second venv is the one of `units/README.md`. ASSUMED (A6): after `torch` is installed in it, `import airllm` works there, as in the first venv.
- **Bar for the tiny pack on one backend, owned by this unit:** `max|logits - ref| <= 1e-3 * max|ref|` and equal greedy tokens. Reason: both sides run the same MLX ops on the same CPU backend with the same GDN path (the reference also takes its chunked path here, because Metal is absent; V9), so only the order of evaluation and the KV buffer capacity differ. The bar for the real pack on Metal is a different one and is owned by BMX-20.
- The test also compares the caches after prefill, which localizes a failure: GDN `conv` window and state per layer against `cache[i][0]` and `cache[i][1]` of the reference; attention keys and values against `cache[i].state` (V10 shapes).

## Acceptance criteria
- [ ] `linux-vlm` `"$VLM/bin/python" -m pytest -q -p no:cacheprovider tests/test_bonsai_parity_mlx_vlm.py -rs` run from `air_llm/` reports 0 skipped and 0 failed.
- [ ] `linux-vlm` `::test_prefill_logits_match` asserts `max|logits - ref_logits| <= 1e-3 * max|ref_logits|` and equal argmax for the 5-token prompt.
- [ ] `linux-vlm` `::test_eight_greedy_tokens_match` asserts the 8 greedy tokens (1 after prefill and 7 decode steps) are equal on both sides.
- [ ] `linux-vlm` `::test_caches_match_after_prefill` asserts, for every layer, that the GDN window and state, or the keys and values (the first `offset` positions of the reference's buffer), agree to `1e-3` relative.
- [ ] `linux-vlm` `::test_embedding_matches` asserts the embedding output for ids `[1, 2, 248046]` equals `lm.model.embed_tokens(ids)` to `1e-4`.
- [ ] `linux-local` In the first venv, `T tests/test_bonsai_parity_mlx_vlm.py -rs` reports the module as skipped with a reason that names `mlx_vlm`.

## Files
- `air_llm/tests/test_bonsai_parity_mlx_vlm.py` (new)
