---
id: MTC-06
title: LoRA classes default to the best available device
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", MTC-01, MTC-07, "MLX platform conftest and MLX test guards (MXP-01)", "MLX platform CUDA test skips (MXP-02)", "MLX platform offline AutoModel test (MXP-03)", "MLX platform setup.py dependencies (MXP-04)", "MLX platform arm64 import guard (MXP-05)", "MLX platform README Mac path (MXP-08)"]
unblocks: ["Deferred Apple manual Mac torch exports, LoRA and example (DAM-10)", MTC-08]
---

# MTC-06 — LoRA default device

## Why
The two LoRA classes default to `device="cuda:0"` (`air_llm/airllm/airllm_lora.py` lines 93 and 400; CHECKED) and pass it to the base class (line 112). On a Mac or a CPU host a plain `AirLLMLoRA(repo)` therefore asks for a device that does not exist (F9). The base class already has the right default: `device=None` picks CUDA, then MPS, then CPU (`air_llm/airllm/airllm_base.py` lines 84 and 158).

## Scope
- `AirLLMLoRA.__init__` and `AirLLMLoRAQwen4Exp.__init__`: `device=None` as the default.
- New test `air_llm/tests/test_lora_default_device.py`.

## Out of scope
- The export of the classes on macOS (MTC-02). Whether LoRA training works on MPS (DAM-10). `_vram_gb` (lines 325 to 327): it already returns 0.0 without CUDA (CHECKED).

## Decisions
- **Chosen option for the device part of F9: fix.** One default per class; an explicit `device="cuda:0"` still works.
- Nothing else in the file names CUDA at import or in the constructor signature (CHECKED with `grep`: the only `torch.cuda` uses are lines 325 and 327).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_lora_default_device.py::test_defaults_are_none` asserts `inspect.signature(cls.__init__).parameters["device"].default is None` for both classes.
- [ ] `linux-local` `::test_none_reaches_the_base_class` patches `AirLLMBaseModel.__init__` with a recorder that raises a marker exception, constructs `AirLLMLoRA("x")`, and asserts the recorded `device` is `None`.
- [ ] `linux-local` `T tests/test_streamed_lora.py tests/test_lora_data.py` still pass.

## Files
- `air_llm/airllm/airllm_lora.py`
- `air_llm/tests/test_lora_default_device.py` (new)
