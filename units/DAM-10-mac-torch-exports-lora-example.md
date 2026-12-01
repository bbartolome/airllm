---
id: DAM-10
title: "macOS: torch exports, compression error, example script, LoRA on MPS"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [DAM-01, "Mac torch compat Torch class exports on macOS (MTC-02)", "Mac torch compat Compression guard (MTC-04)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)"]
parallel_with: [DAM-02, DAM-03, DAM-04, DAM-06, DAM-07, DAM-09]
unblocks: []
---

# DAM-10 — Mac torch exports, LoRA and example

## Why
MTC-02, MTC-04, MTC-06 and MTC-07 are proven on Linux through platform arguments and text checks. Their behaviour on a real Mac is not: the darwin branch of `airllm/__init__.py` has never run with the torch exports, the LoRA classes have never been constructed on MPS (F9), and `inference_example.py` has never run there (F10).

## Scope
On the Mac of DAM-01, from `air_llm/`:
1. `python -X importtime -c "import airllm" 2> /tmp/importtime.txt`, then `python -c "import airllm; print(airllm.AirLLMBaseModel, airllm.AirLLMLlama2, airllm.AirLLMLoRA, airllm.AirLLMLoRAQwen4Exp, airllm.AirLLMLlamaMlx)"`. Record any warning of the export loop and the total import time.
2. `AutoModel.from_pretrained(<small repo>, backend="torch", compression="4bit")`: record the error text (F3).
3. `python inference_example.py` with `model_id` changed to a small Llama-style repo through `main(model_id=...)`: record the output (F10).
4. LoRA (F9): construct `AirLLMLoRA` on the smallest checkpoint its base class accepts, without a `device` argument; record `model.device`. Run one training step if the checkpoint fits; otherwise record "not run" with the reason.

## Out of scope
- Fixing what fails. LoRA quality.

## Decisions
- Step 4 may be impossible on a given Mac: `AirLLMLoRA` extends `AirLLMQwen3_5` (`airllm_lora.py` line 79), whose checkpoints are large. Recording "constructed, device is mps, training not run" is an accepted result; it leaves the F9 training point open.
- Steps 1 to 3 need no large download.

## Acceptance criteria
- [ ] `apple-manual` Step 1 prints five classes; the import time and any warnings are recorded.
- [ ] `apple-manual` Step 2 raises the `ValueError` of MTC-04 before any download.
- [ ] `apple-manual` Step 3 prints generated text through the MLX class.
- [ ] `apple-manual` Step 4: the device is recorded, and the training step result or the reason it was not run.

## Files
- `units/DAM-10-mac-torch-exports-lora-example.md` (the `## Result` section only)
