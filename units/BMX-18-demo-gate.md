---
id: BMX-18
title: "Demo gate: AutoModel to generate on the tiny pack, stopping at EOS 248046 and 248044"
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: [BMX-15, BMX-16]
parallel_with: [BMX-20, "Llama MLX index order and ignore list (LMX-08)", "Mac torch compat AutoModel torch backend (MTC-05)"]
unblocks: [BMX-22, "Deferred Apple manual Apple host and test suite (DAM-01)"]
---

# BMX-18 — Demo gate

## Why
This is the gate of `phase:generation` and of milestone M4. It proves the whole chain on Linux through the public entry point: `AutoModel` routes a Bonsai-shaped pack to the new class, the class generates with mlx-cpu, and generation stops at each of the two EOS ids. It adds no product code.

## Scope
- New test `air_llm/tests/test_bonsai_demo.py` with the end-to-end tests below. Every test goes through `airllm.auto_model.AutoModel.from_pretrained`.
- The demo script in the **Demo** section, kept runnable by a test.

## Out of scope
- New behaviour. When a test here fails, the fix belongs to the unit that owns the code, and this unit waits.
- The real pack (BMX-21 on Linux, DAM-02 on a Mac).

## Decisions
- The gate uses only public names: `AutoModel.from_pretrained`, `model.tokenizer`, `model.generate`, `model.generate_ids`. Source: task goal ("`AutoModel` routes the Bonsai pack to the new class … `generate` … stops at EOS").
- EOS is forced with `swap_lm_head_rows` (BMX-02), for both ids. The token ids are the real ones because the tiny pack has the real vocabulary size.
- The prompt goes through the tiny tokenizer, once as plain text and once through `apply_chat_template` with `return_dict=False` (both give `[1, 2, 3]`; V12, V19), so the demo script has the same shape as a real chat call.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_automodel_returns_bonsai_class` asserts the class name `AirLLMBonsaiMlx` and that `mx.default_device()` is the CPU device on the planning host.
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_generate_from_text_prompt` tokenizes `"a b c"` with `model.tokenizer(..., return_tensors="np")`, calls `model.generate(input_ids, max_new_tokens=4, eos_token_id=[])`, and asserts a `str` is returned and `generate_ids` gives 4 ids for the same call.
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_stops_at_im_end_248046` gets `s = generate_ids(ids, max_new_tokens=6, eos_token_id=[])`, builds the pack with rows `s[4]` and 248046 swapped, loads it through `AutoModel`, and asserts `generate_ids(ids, max_new_tokens=6) == s[:4]`.
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_stops_at_endoftext_248044` does the same with 248044 and `s[1]`, and asserts the result is `s[:1]`.
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_generation_is_deterministic` asserts two greedy runs on two model objects give the same ids.
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_chat_prompt_and_decoded_text` builds the ids with `model.tokenizer.apply_chat_template([{"role": "user", "content": "a b c"}], add_generation_prompt=True, return_tensors="np", return_dict=False)`, asserts they equal `[[1, 2, 3]]`, and asserts `model.generate(ids, max_new_tokens=4, eos_token_id=[])` equals `model.tokenizer.decode(model.generate_ids(ids, max_new_tokens=4, eos_token_id=[]), skip_special_tokens=True)`.
- [ ] `linux-local` `T tests/test_bonsai_demo.py::test_demo_script_runs` runs the script of the **Demo** section in a subprocess with the venv's Python, with the pack path as its argument, and asserts exit status 0, that the first line is `AirLLMBonsaiMlx`, that a line starts with `text:`, and that the last output line starts with `stopped at EOS`.
- [ ] `linux-local` The test files of this unit's closure pass together, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`: `T tests/test_conftest_guards.py tests/test_bonsai_config.py tests/test_bonsai_fixtures.py tests/test_bonsai_keymap.py tests/test_bonsai_loader.py tests/test_bonsai_hadamard.py tests/test_bonsai_rope.py tests/test_bonsai_attention.py tests/test_bonsai_gated_delta.py tests/test_bonsai_gdn.py tests/test_bonsai_block.py tests/test_bonsai_sampling.py tests/test_bonsai_model_init.py tests/test_bonsai_forward.py tests/test_bonsai_generate.py tests/test_bonsai_automodel.py tests/test_bonsai_demo.py` gives 0 failed. The list is explicit, so the verdict does not depend on which units outside the closure (MXP-02 … MXP-08, BMX-17, BMX-19 … BMX-22, LMX) are merged. Tests that read the real pack skip when it is absent.
- [ ] `linux-local` `git status --short` after the run shows only this unit's file.

## Demo (M4)
Run from `air_llm/` with the venv's Python. `PACK` is a directory made by `build_tiny_pack` and then `swap_lm_head_rows`, as in `test_stops_at_im_end_248046`; the test `test_demo_script_runs` builds it and passes it in.

```python
import sys
from airllm.auto_model import AutoModel

model = AutoModel.from_pretrained(sys.argv[1])
print(type(model).__name__)                       # AirLLMBonsaiMlx
messages = [{"role": "user", "content": "a b c"}]
ids = model.tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="np", return_dict=False)
out = model.generate_ids(ids, max_new_tokens=6)
print("ids:", out)                                # 4 token ids
print("text:", repr(model.tokenizer.decode(out, skip_special_tokens=True)))
print("stopped at EOS" if len(out) < 6 else "ran to max_new_tokens")
```

Expected on the tiny pack: the class name, 4 ids, a `text:` line, and `stopped at EOS`. The model is random and the tiny tokenizer knows eight words, so the decoded text is usually the empty string; the line proves the decode path, not the content. DAM-02 runs this same script, unchanged, on the real pack with a real question in `messages`; there the `text:` line must be a readable answer. The script is the one demo for both; only the pack and the message differ.

## Files
- `air_llm/tests/test_bonsai_demo.py` (new)
