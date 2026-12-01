---
id: MTC-07
title: Make inference_example.py run through AutoModel on both systems
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", MTC-01, MTC-06, "MLX platform conftest and MLX test guards (MXP-01)", "MLX platform CUDA test skips (MXP-02)", "MLX platform offline AutoModel test (MXP-03)", "MLX platform setup.py dependencies (MXP-04)", "MLX platform arm64 import guard (MXP-05)", "MLX platform README Mac path (MXP-08)"]
unblocks: ["Deferred Apple manual Mac torch exports, LoRA and example (DAM-10)", MTC-08]
---

# MTC-07 — Inference example

## Why
`air_llm/inference_example.py` starts with `from airllm import AirLLMLlama2` (line 1; CHECKED), which fails on macOS (F10). After MTC-02 the import works, but the script would still fail there: it loads a 70B Llama 2 model by class, moves the ids with `.to(model.device)` (line 23) and reads `generation_output.sequences` (line 28), which only the torch classes support.

## Scope
Rewrite `air_llm/inference_example.py`:
- `from airllm import AutoModel`.
- A function `main(platform: str = sys.platform, model_id: str = "garage-bAInd/Platypus2-70B-instruct") -> str` and the guard `if __name__ == "__main__": print(main())`.
- On `"darwin"`: tokenizer call with `return_tensors="np"`; `text = model.generate(input_ids, max_new_tokens=20)`; return `text`.
- Elsewhere: today's torch calls (`return_tensors="pt"`, `.to(model.device)`, `return_dict_in_generate=True`, decode `sequences[0]`), with `max_new_tokens=20`.
- New test `air_llm/tests/test_inference_example.py`.

## Out of scope
- A Bonsai example (README, BMX-22). Running a real model in a test.

## Decisions
- **Chosen option for F10: fix the script.** It is the package's only example file; documenting it as Linux-only would leave it broken on the platform this plan is about.
- `AutoModel` replaces the class import, as the README already advises (lines 449 and 456: "instead of AirLLMLlama2"; CHECKED). So the script does not depend on MTC-02.
- The platform is an argument of `main`, so the darwin branch is testable on Linux without patching `sys.platform`.
- The script chooses its branch by **platform**, not by backend: it calls `AutoModel.from_pretrained(model_id)` without `backend`, so on darwin the model is the MLX class and the darwin branch uses that class's call style. A user who passes `backend="torch"` on a Mac must use the other branch's calls; the script does not cover that case.
- The module must not load a model at import time: the test imports it by path.

## Acceptance criteria
- [x] `linux-local` `T tests/test_inference_example.py::test_import_has_no_side_effect` imports the file by path with `importlib.util`, with `airllm.AutoModel.from_pretrained` patched to fail the test when called.
- [x] `linux-local` `::test_darwin_branch` patches `AutoModel.from_pretrained` to return a fake model. The fake has a `tokenizer` attribute: a callable that records its keyword arguments and returns `{"input_ids": np.array([[1, 2, 3]])}`. Its `generate` records its arguments and returns `"ok"`. The test calls `main("darwin")` and asserts: the result is `"ok"`; the tokenizer was called with `return_tensors="np"`; the first positional argument of `generate` is the array from `input_tokens["input_ids"]`; `max_new_tokens` was passed; `from_pretrained` got no `backend` keyword.
- [x] `linux-local` `::test_torch_branch` uses a fake model with a `device` attribute, a `tokenizer` whose call returns `{"input_ids": <object with a recording .to()>}` and whose `decode` returns `"decoded"`, and a `generate` that returns an object with `sequences = [[7]]`. `main("linux")` returns `"decoded"`, `.to` was called with the fake `device`, and the tokenizer was called with `return_tensors="pt"`.
- [x] `linux-local` `grep -c "AirLLMLlama2" air_llm/inference_example.py` prints `0`.

## Files
- `air_llm/inference_example.py`
- `air_llm/tests/test_inference_example.py` (new)
