---
id: MXP-03
title: Make test_automodel offline and assert the class names the code returns
module: mlx-platform
phase: phase:test-base
milestone: M1
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", "Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", MXP-01, MXP-02, MXP-04, MXP-05, MXP-08]
unblocks: [MXP-06, MXP-07]
---

# MXP-03 — Offline AutoModel test

## Why
`tests/test_automodel.py` calls `AutoModel.get_module_class(<repo id>)` at line 29, which fetches configs from the Hub. It expects `AirLLMLlama2` (line 18), `AirLLMMistral` (line 23) and `AirLLMMixtral` (line 24), but `get_module_class` returns `AirLLMBaseModel` for every architecture that is not in `ARCH_OVERRIDES` (`air_llm/airllm/auto_model.py` lines 17 to 27 and 56 to 60; CHECKED by reading). P8 asks to mock the network call and to update the stale names.

## Scope
- `air_llm/tests/test_automodel.py`: patch `AutoModel.get_architecture` (or `AutoConfig.from_pretrained`) with `unittest.mock`, so that each repo id maps to a fixed architecture string, and assert the class name that the current code returns.
- Mapping to assert: `LlamaForCausalLM` → `AirLLMBaseModel`; `MistralForCausalLM` → `AirLLMBaseModel`; `MixtralForCausalLM` → `AirLLMBaseModel`; `QWenLMHeadModel` → `AirLLMQWen`; `InternLMForCausalLM` → `AirLLMInternLM`; `ChatGLMModel` → `AirLLMChatGLM`; `BaichuanForCausalLM` → `AirLLMBaichuan`; empty architecture list → `AirLLMBaseModel`.

## Out of scope
- Any change to `auto_model.py`. Routing of the Bonsai pack is BMX-16, with its own test file `tests/test_bonsai_automodel.py`.

## Decisions
- The test pins the current behaviour of `get_module_class`; it does not restore the old per-family classes. Source: the comment at `auto_model.py` lines 13 to 16 says every standard architecture uses the generic class.
- The relative import at line 6 (`from ..airllm.auto_model import AutoModel`) stays as it is (module decision on import styles).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_automodel.py` passes with the network disabled: run it with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` set.
- [ ] `linux-local` The test fails if `ARCH_OVERRIDES["QWenLMHeadModel"]` is changed: `T tests/test_automodel.py::TestAutoModel::test_override_table_is_used` patches `ARCH_OVERRIDES` with `mock.patch.dict` to map `QWenLMHeadModel` to `"X"` and asserts that `"X"` is returned.
- [ ] `linux-local` The suite makes no network call: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_compression.py` gives 0 failed. (`test_compression.py` is deselected because MXP-02 is a parallel unit.)

## Files
- `air_llm/tests/test_automodel.py`
