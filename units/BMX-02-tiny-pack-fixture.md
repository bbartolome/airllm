---
id: BMX-02
title: Build a tiny synthetic Bonsai-shaped pack for tests, with the real vocabulary size and EOS ids
module: bonsai-mlx
phase: phase:foundations
milestone: M2
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-23, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Llama MLX index order and ignore list (LMX-08)", "Mac torch compat base class requires safetensors (MTC-03)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: [BMX-04]
---

# BMX-02 — Tiny pack fixture

## Why
The real pack is 8.6 GB and needs Metal for a useful run. Every code unit must be testable on Linux, so the tests need a small checkpoint with exactly the pack's key layout, dtypes and config shape. The final demo must stop at the real EOS ids 248046 and 248044, so the tiny pack keeps the real vocabulary size.

## Scope
- New `air_llm/tests/bonsai_fixtures.py` with interface **I3** of `modules/bonsai-mlx.md`. It imports only the standard library, `numpy`, `safetensors.numpy` and `tokenizers`.
- `build_tiny_pack(dst, ...)` writes into `dst`:
  - `config.json`: `schema_version` 2, `model_type` `prism_hadamard_qwen35`, `base_model_type` `qwen3_5`, `tensor_namespace` `mlx-vlm-qwen3_5`, `gdn_activation_layout` `grouped`, `quantization` `{"bits": 2, "group_size": 128, "mode": "affine"}`, `components` `{"text": true, "vision": true, "mtp": false}`, `tie_word_embeddings` false, `text_config` = `TINY_TEXT_CONFIG` (with `num_hidden_layers` from the argument and a matching `layer_types` list), `modules` = one record `{"path", "block": 512, "embedding", "dtype": "float16"}` per packed module of I1.
  - `generation_config.json`: exactly the pack's content: `bos_token_id` 248044, `do_sample` true, `eos_token_id` `[248046, 248044]`, `pad_token_id` 248044, `temperature` 1.0, `top_k` 20, `top_p` 0.95.
  - `model.safetensors` with metadata `{"format": "mlx"}` and every key of I1 for the tiny sizes, in the I1 dtypes and shapes. With `with_vision_decoys=True` it adds `vision_tower.blocks.0.attn.qkv.weight` (F16 `[8, 8]`) and `vision_tower.pos_embed.weight` (F16 `[4, 8]`).
  - With `with_tokenizer=True`: `tokenizer.json` (a `tokenizers` `WordLevel` model with the vocabulary `{"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "<|endoftext|>": 248044, "<|im_end|>": 248046}`, `Whitespace` pre-tokenizer) and `tokenizer_config.json` (`tokenizer_class` `PreTrainedTokenizerFast`, `unk_token` `<unk>`, `eos_token` `<|im_end|>`, `pad_token` `<|endoftext|>`, and `chat_template` `{% for m in messages %}{{ m['content'] }}{% endfor %}`).
- Tensor init, from `np.random.default_rng(seed)`, in the sorted order of the keys:
  - packed `weight`: `rng.integers(0, 2**32, size, dtype=np.uint32)`; `scales` and `biases`: `(rng.standard_normal(size) * 0.02).astype(np.float16)`; `signs`: `rng.choice([-1.0, 1.0], size).astype(np.float32)`.
  - norm weights (`input_layernorm`, `post_attention_layernorm`, `model.norm`, `q_norm`, `k_norm`, `linear_attn.norm`): `(1 + 0.1 * rng.standard_normal(size)).astype(np.float32)`.
  - `conv1d.weight`, `in_proj_a.weight`, `in_proj_b.weight`: `(rng.standard_normal(size) * 0.1).astype(np.float32)`; `A_log`: `rng.uniform(-1, 1, size).astype(np.float32)`; `dt_bias`: `rng.uniform(0, 1, size).astype(np.float32)`.
- `swap_lm_head_rows(src_pack, dst_pack, a, b)` copies every file of `src_pack` to `dst_pack` and swaps rows `a` and `b` of `language_model.lm_head.weight`, `.scales` and `.biases`. `signs` is not changed.
- `dequantize_np` and `real_pack_dir` as in I3.
- Append the session fixture `tiny_pack_dir` to `air_llm/tests/conftest.py`.
- New test `air_llm/tests/test_bonsai_fixtures.py`.

## Out of scope
- Any `mlx` code. Loading the pack (BMX-04). A trained tiny model: the weights are random.

## Decisions
- The tiny sizes are those of I3. CHECKED (V10): the mlx-vlm reference builds and runs a model with these sizes on the Linux CPU backend. The block is 512 because the reference accepts only `(0, 512, 1024, 2048, 4096)` (`prism.py` line 33), which lets BMX-19 load the same pack into the reference.
- `linear_num_value_heads / linear_num_key_heads` is 3, as in the pack (48 / 16), and `Dk != Dv` (64 and 256) so that a swapped state orientation fails a test. The pack has `Dk == Dv == 128`, which would hide that bug.
- The vocabulary size is the real 248320 so that the EOS ids are real. Cost: `embed` and `lm_head` are 248320 × 32 U32 each, about 32 MB each; the whole file is about 80 MB. Packed codes are drawn directly as random `uint32`; no dense weight is ever quantized, so the build needs little memory.
- The init scale 0.02 is the one of the probe V10, which gave finite logits and distinct greedy tokens in the reference. ASSUMED (A3) for the new class; BMX-14 asserts it.
- EOS in a random model: the model cannot be made to emit a chosen id by its weights alone. `swap_lm_head_rows` relabels two output rows instead. If greedy decoding of pack P gives `s[0], s[1], …` and no earlier token equals `s[k]` or 248046, then pack `swap(P, s[k], 248046)` gives the same tokens up to step `k - 1` and 248046 at step `k`, because only the row labels of the output head changed. BMX-15 and BMX-18 use this.
- The tokenizer is a sparse-id `WordLevel` model. CHECKED (V12): it loads with `AutoTokenizer`, `decode` skips unknown ids, and `eos_token_id` is 248046.
- The tiny chat template renders only the message contents, so `apply_chat_template([{"role": "user", "content": "a b c"}], add_generation_prompt=True, return_tensors="np", return_dict=False)` gives `[[1, 2, 3]]`, the same ids as the plain tokenizer call. CHECKED (V19). `return_dict=False` is needed: transformers 5.24.1 defaults `apply_chat_template` to `return_dict=True`.
- `mrope_section` of the tiny config is `[6, 5, 5]`: it must sum to the number of rotary pairs, 16 for a rotary dim of 32 (the pack has `[11, 11, 10]` for 32 pairs). CHECKED (V10: the reference runs with it).
- `real_pack_dir()` resolves the repository root as `Path(__file__).resolve().parents[2]`.

## Acceptance criteria
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_key_set` reads the header of the built file with `safetensors.safe_open(framework="numpy")` and asserts the key set equals the set computed from I1 for 8 layers (6 GDN layers × 32 keys + 2 attention layers × 32 keys + 4 + 4 + 1 = 265 language keys) plus the 2 decoys.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_dtypes_and_shapes` asserts for layer 0, layer 3, `embed`, `norm` and `lm_head` every dtype and shape of I1, for example `layers.0.linear_attn.in_proj_qkv.weight` is `uint32 (1792, 32)`, `…scales` is `float16 (1792, 4)`, `…signs` is `float32 (512,)`, `layers.0.linear_attn.conv1d.weight` is `float32 (1792, 4, 1)`, `layers.3.self_attn.q_proj.weight` is `uint32 (1024, 32)`, `embed weight` is `uint32 (248320, 32)`.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_config_json_shape` asserts the top-level fields listed in **Scope**, 52 module records (6 × 6 + 2 × 7 + 2), exactly one with `embedding: true`, and that `signs` holds only `-1` and `+1`.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_deterministic` builds twice with `seed=0` and asserts equal SHA-256 of `model.safetensors`; `seed=1` differs.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_swap_lm_head_rows` asserts rows `a` and `b` are exchanged in the three tensors, every other tensor is bitwise equal, and the source pack is unchanged.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_dequantize_np` checks `dequantize_np` on a hand-made case: one row, 128 inputs, codes `0, 1, 2, 3` repeating, scale 0.5, bias -1.0 gives `-1.0, -0.5, 0.0, 0.5` repeating.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_tokenizer_loads` loads the tiny pack with `AutoTokenizer.from_pretrained` and asserts `eos_token_id == 248046`, `decode([1, 77777, 2]) == "a b"`, and that the `apply_chat_template` call of **Decisions** returns `[[1, 2, 3]]`.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_size_and_time` asserts the built directory is under 120 MB and the build takes under 30 s.
- [x] `linux-local` `T tests/test_bonsai_fixtures.py::test_fixtures_do_not_import_mlx` (subprocess, as in BMX-01).

## Files
- `air_llm/tests/bonsai_fixtures.py` (new)
- `air_llm/tests/test_bonsai_fixtures.py` (new)
- `air_llm/tests/conftest.py` (append the `tiny_pack_dir` fixture)
