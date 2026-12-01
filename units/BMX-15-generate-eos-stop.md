---
id: BMX-15
title: "generate and generate_ids: input handling, EOS stop, greedy and sampled decoding"
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: [BMX-12, BMX-14]
parallel_with: [BMX-19, "Mac torch compat Torch class exports on macOS (MTC-02)", "Mac torch compat MLX Llama requires the MLX persister (MTC-09)"]
unblocks: [BMX-18, BMX-20]
---

# BMX-15 — Generate with EOS stop

## Why
The pack must generate text and stop at an end-of-sequence token, 248046 or 248044 (B14). The MLX Llama class always runs to `max_new_tokens`, fails when it is omitted (line 297), fails on a one-dimensional token list (line 309) and on a batch above 1 (line 301), and ignores `top_k`, `top_p`, `attention_mask` and `streamer` without a warning (doc section 5.3; `air_llm/airllm/airllm_llama_mlx.py` lines 290 to 309, CHECKED). The Bonsai class must not repeat these.

## Scope
Add to `AirLLMBonsaiMlx` in `air_llm/airllm/bonsai_mlx/model.py`:
- In `__init__`: `self.generation_defaults = load_generation_defaults(self.model_local_path, self.config.eos_token_id)`.
- `generate_ids(self, input_ids, max_new_tokens=20, *, do_sample=False, temperature=None, top_k=None, top_p=None, eos_token_id=None, seed=None, **ignored) -> list[int]`:
  1. Convert `input_ids` to an `mx.array`: accept an `mx.array`, a NumPy array, a nested list, or any object with `detach` and `cpu` methods (a torch tensor: `x.detach().cpu().numpy()`), without importing `torch`.
  2. A 1-D input gets a batch axis. A batch above 1, an empty prompt, or more than 2 dims raises `ValueError`.
  3. `max_new_tokens` must be an int `>= 1`, else `ValueError`.
  4. When `ignored` is not empty, `warnings.warn` once with the sorted names (for example `attention_mask`, `streamer`, `use_cache`, `return_dict_in_generate`).
  5. EOS set: `eos_token_id` None means `self.generation_defaults.eos_token_ids`; an int or a list is taken as given; an empty list or tuple disables the stop.
  6. Sampling arguments: when `do_sample` is False, the step uses `temperature=0`. When True, `temperature`, `top_k`, `top_p` default to the values of `self.generation_defaults`. `seed` not None calls `mx.random.seed(seed)` first.
  7. Loop: `cache = self.make_cache()`; `logits = self.forward(prompt, cache)`; then up to `max_new_tokens` times: `tok = int(sample_next(logits, ...).item())`; when `tok` is in the EOS set, stop without appending it; append `tok`; when the limit is not reached, `logits = self.forward(mx.array([[tok]]), cache)`.
  8. Return the list of new token ids (the prompt and the EOS token are not in it).
- `generate(self, input_ids, max_new_tokens=20, **kwargs) -> str`: `self.tokenizer.decode(self.generate_ids(input_ids, max_new_tokens, **kwargs), skip_special_tokens=True)`.
- New test `air_llm/tests/test_bonsai_generate.py`.

## Out of scope
- Streaming output, chat templates (the caller applies `tokenizer.apply_chat_template`), stop strings, batches, returning scores.

## Decisions
- **OP1 (plans/DECISIONS.md):** `do_sample` here is the **caller's argument**, and its default is False. The class never takes `do_sample` from `generation_config.json`: the pack's file says `do_sample: true`, and `generation_defaults.do_sample` holds that value for information only. So a call without `do_sample` is greedy. Sampling needs `do_sample=True` from the caller and then takes the pack's defaults (B15: `temperature` 1.0, `top_k` 20, `top_p` 0.95). Reason: the MLX Llama class is greedy (`temperature=0` at line 290), and greedy output is what DAM-02 compares with mlx-vlm.
- **OP7 (plans/DECISIONS.md):** `generate` returns a `str`, as the MLX Llama class does (line 301 and 302) and as the README states for macOS (line 234, CHECKED). `generate_ids` is the testable core.
- The EOS token ends the loop and is not returned. Source: B14 ("Stop at the end-of-sequence tokens").
- `max_new_tokens` defaults to 20, the value the README quick start passes (line 134, CHECKED) (L11 asks the same for the Llama class).
- A 1-D input gets a batch axis (L4 asks the same for the Llama class).
- No forward pass is run after the last token (the loop checks the limit before the next `forward`), which saves one full pass over the model.
- The EOS tests use `swap_lm_head_rows` (BMX-02): with greedy tokens `s[0..7]` of the tiny pack (pairwise different and not EOS, proven by BMX-14), the pack `swap(tiny, s[3], 248046)` must give exactly `s[0..2]`.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_runs_to_max_new_tokens_without_eos` asserts `generate_ids([[1, 2, 3]], max_new_tokens=6, eos_token_id=[])` returns 6 ints, equal to feeding the argmax of `forward` back 6 times.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_stops_at_eos_248046` builds `swap_lm_head_rows(tiny, dst, s[3], 248046)` (with `s` from the test above) and asserts `generate_ids([[1, 2, 3]], max_new_tokens=8)` on it returns exactly `s[:3]`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_stops_at_eos_248044` does the same with 248044 and `s[2]`, and asserts the result is `s[:2]`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_default_eos_comes_from_generation_config` asserts `model.generation_defaults.eos_token_ids == (248046, 248044)` on the tiny pack.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_custom_eos` asserts `generate_ids(..., eos_token_id=s[1])` on the unswapped pack returns `s[:1]`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_input_forms` asserts equal results for a nested list, a 1-D list, a NumPy `int64` array, an `mx.array`, and a torch tensor (`pytest.importorskip("torch")`).
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_invalid_inputs` asserts `ValueError` for a `(2, 3)` batch, an empty prompt, and `max_new_tokens=0`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_ignored_kwargs_warn` asserts one `UserWarning` whose text contains `attention_mask` and `streamer` when both are passed.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_sampling_is_seeded` asserts two calls with `do_sample=True, seed=7, max_new_tokens=4, eos_token_id=[]` return equal lists, and that `mx.random.categorical` is not called when `do_sample` is False (patch `sample_next` to record its `temperature`: it is 0).
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_pack_do_sample_is_not_a_default` asserts `model.generation_defaults.do_sample is True` on the tiny pack and that a call without `do_sample` still passes `temperature=0` to `sample_next`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_sampling_uses_pack_defaults` patches `sample_next` and asserts it is called with `temperature=1.0, top_k=20, top_p=0.95` when `do_sample=True`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_generate_returns_text` asserts `generate([[1, 2, 3]], max_new_tokens=3)` returns a `str`.
- [ ] `linux-local` `T tests/test_bonsai_generate.py::test_no_extra_forward` counts `forward` calls: 6 for `max_new_tokens=6` without EOS (1 prefill and 5 decode steps).

## Files
- `air_llm/airllm/bonsai_mlx/model.py`
- `air_llm/tests/test_bonsai_generate.py` (new)
