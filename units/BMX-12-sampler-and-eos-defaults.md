---
id: BMX-12
title: Sampler (greedy, temperature, top-k, top-p) and generation defaults with the EOS set
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-01, BMX-02, BMX-03, BMX-05, BMX-07, BMX-09, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [BMX-15]
---

# BMX-12 — Sampler and generation defaults

## Why
The MLX Llama class decodes greedily, ignores `top_k` and `top_p`, and has no end-of-sequence stop (doc section 5.3; `air_llm/airllm/airllm_llama_mlx.py` lines 185 to 189 and 290 to 302, CHECKED). The pack's `generation_config.json` names two EOS ids, 248046 and 248044 (B14), and the sampling defaults `top_k` 20, `top_p` 0.95, `temperature` 1.0 (B15).

## Scope
- New `air_llm/airllm/bonsai_mlx/sampling.py` with interface **I7**.
- `load_generation_defaults(pack_dir, config_eos_token_id=None)`:
  - When `<pack_dir>/generation_config.json` exists: `eos_token_id` may be an int or a list; keep the order of the file. `do_sample` defaults to False, `temperature` to 1.0, `top_k` to 0, `top_p` to 1.0 when a field is missing.
  - When the file is missing or has no `eos_token_id`: start from `config_eos_token_id` (an int, a list or None) and append 248046 when it is not there. When that is still empty, the result is `(248046,)`.
- `sample_next(logits, *, temperature=0.0, top_k=0, top_p=1.0)`, `logits` of shape `(1, V)`, in this order:
  1. `temperature == 0` returns `mx.argmax(logits, axis=-1)`.
  2. `logits = logits.astype(float32) / temperature`.
  3. When `0 < top_k < V`: set every logit below the `top_k`-th largest to `-inf`.
  4. When `top_p < 1`: sort descending, compute the cumulative softmax, and set to `-inf` every token whose cumulative probability **before** it is `>= top_p` (the first token is always kept).
  5. Return `mx.random.categorical(logits)`, shape `(1,)`.
  - `ValueError` for `temperature < 0`, `top_k < 0`, or `top_p` outside `(0, 1]`.
- New test `air_llm/tests/test_bonsai_sampling.py`.

## Out of scope
- The generate loop and the choice between greedy and sampling (BMX-15; decision OP1). Repetition penalty, `min_p`, logits processors.

## Decisions
- The EOS fallback mirrors the reference: `qwen3_5/config.py` line 8 (`QWEN_CHAT_EOS_TOKEN_ID = 248046`) and lines 23 to 43 (`resolve_qwen_eos_token_id` appends it to the text config's id). CHECKED by reading.
- The order temperature, top-k, top-p is the Hugging Face order. The reference delegates sampling to mlx-lm; this plan does not port that code.
- Seeding is the caller's job (`mx.random.seed`); `sample_next` takes no key.
- The file content of the pack is fixed in the test as a literal, so the EOS criterion does not need the pack: `{"bos_token_id": 248044, "do_sample": true, "eos_token_id": [248046, 248044], "pad_token_id": 248044, "temperature": 1.0, "top_k": 20, "top_p": 0.95}` (CHECKED: the pack's `generation_config.json`).
- `sampling.py` imports `mlx` but nothing else of this package.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_pack_generation_config` writes the literal above to a temp directory and asserts `GenerationDefaults(eos_token_ids=(248046, 248044), do_sample=True, temperature=1.0, top_k=20, top_p=0.95)`.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_eos_fallback` asserts: no file and `config_eos_token_id=248044` gives `(248044, 248046)`; no file and `None` gives `(248046,)`; a file with `"eos_token_id": 7` gives `(7,)`.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_greedy` asserts `sample_next` with `temperature=0` equals `argmax`, and that `top_k=1` with `temperature=1` also equals `argmax`.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_top_k_support` draws 300 samples with `mx.random.seed(0)`, `temperature=1`, `top_k=5` from fixed random logits of size 50 and asserts every sample is one of the 5 largest logits and at least 2 different tokens occur.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_top_p_support` uses logits with probabilities `(0.5, 0.3, 0.15, 0.05)` and `top_p=0.85`: over 300 samples only tokens 0, 1 and 2 occur and token 3 never does (the mass before token 3 is 0.95; 0.85 is not a cumulative value, so rounding cannot decide). With `top_p=1e-6` only token 0 occurs.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_seed_is_reproducible` asserts two runs of 20 draws after `mx.random.seed(123)` are equal.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_invalid_arguments` asserts `ValueError` for `temperature=-1`, `top_k=-1`, `top_p=0` and `top_p=1.5`.
- [ ] `linux-local` `T tests/test_bonsai_sampling.py::test_large_vocab` runs `sample_next` with `top_k=20, top_p=0.95, temperature=1.0` on random logits of shape `(1, 248320)` and asserts the result is an int in range, in under 2 s.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new if missing; fixed content)
- `air_llm/airllm/bonsai_mlx/sampling.py` (new)
- `air_llm/tests/test_bonsai_sampling.py` (new)
