---
id: DAM-10
title: "macOS: torch exports, compression error, example script, LoRA on MPS"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [DAM-01, MTC-02, MTC-04, MTC-06, MTC-07]
parallel_with: [DAM-02, DAM-03, DAM-06, DAM-07, DAM-09]
unblocks: []
---

# DAM-10 — Mac torch exports, LoRA and example

## Why
MTC-02, MTC-04, MTC-06 and MTC-07 are proven on Linux through platform arguments and text checks. Their behaviour on a real Mac is not: the darwin branch of `airllm/__init__.py` has never run with the torch exports, the LoRA classes have never been constructed on MPS (F9), and `inference_example.py` has never run there (F10).

## Scope
On the Mac of DAM-01, from `air_llm/`:
1. `python -X importtime -c "import airllm" 2> /tmp/importtime.txt`, then `python -c "import airllm; print(airllm.AirLLMBaseModel, airllm.AirLLMLlama2, airllm.AirLLMLoRA, airllm.AirLLMLoRAQwen4Exp, airllm.AirLLMLlamaMlx)"`. Record any warning of the export loop and the total import time.
2. `AutoModel.from_pretrained(<small repo>, backend="torch", compression="4bit")`: record the error text (F3).
3. `python -c "import inference_example as e; print(e.main(model_id='<small Llama-style repo>'))"`, for example with `HuggingFaceTB/SmolLM2-135M`: record the output (F10). Do not run `python inference_example.py`: its default `model_id` is a 70B model.
4. LoRA (F9): construct `AirLLMLoRA` on the smallest checkpoint its base class accepts, without a `device` argument; record `model.device`. Run one training step if the checkpoint fits; otherwise record "not run" with the reason.

## Out of scope
- Fixing what fails. LoRA quality.

## Decisions
- Step 4 may be impossible on a given Mac: `AirLLMLoRA` extends `AirLLMQwen3_5` (`airllm_lora.py` line 79), whose checkpoints are large. Recording "constructed, device is mps, training not run" is an accepted result; it leaves the F9 training point open.
- Step 1 downloads nothing. Step 2 fetches at most the `config.json` of the repo and stops before any shard. Step 3 downloads one small checkpoint (well under 1 GB). Only step 4 may need a large download.
- ASSUMED: `HuggingFaceTB/SmolLM2-135M` is a `LlamaForCausalLM` checkpoint; any small one with that architecture serves.

## Acceptance criteria
- [ ] `apple-manual` Step 1 prints five classes; the import time and any warnings are recorded.
- [ ] `apple-manual` Step 2 raises the `ValueError` of MTC-04 before any shard download.
- [ ] `apple-manual` Step 3 prints generated text through the MLX class.
- [ ] `apple-manual` Step 4: the device is recorded, and the training step result or the reason it was not run.

## Files
- `units/DAM-10-mac-torch-exports-lora-example.md` (the `## Result` section only)
