---
id: DAM-06
title: "Llama path: the open points of doc section 10"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [DAM-01, "Llama MLX constructor checks and cleanup (LMX-06)"]
parallel_with: [DAM-02, DAM-03, DAM-04, DAM-07, DAM-09, DAM-10]
unblocks: []
---

# DAM-06 — Llama points of section 10

## Why
Doc section 10 lists six points about the Llama path that only an Apple silicon run can settle: the KV cache dtypes, the prefill peak memory of the softmax, the failure point for Mistral-Nemo layouts (F5), the bias terms (L2), the effect of `rope_scaling` (L12), and the decode speed.

## Scope
On the Mac of DAM-01, with `meta-llama/Llama-3.1-8B-Instruct` (or the largest Llama 3.1 checkpoint that fits the disk) and `mistralai/Mistral-Nemo-Instruct-2407`:
1. Cache dtypes: add a temporary `print(cache[0][0].dtype, cache[1][0].dtype)` after the prefill loop of `model_generate` in a scratch copy of the file outside the repository, or use a debugger; expected after LMX-05: both float16.
2. Prefill peak: `mx.get_peak_memory()` after a 2K-token prefill.
3. Mistral-Nemo: construct through `AutoModel` and call `generate`; record the first traceback.
4. Bias terms and `rope_scaling`: compare the first-step logits of the MLX class with a Hugging Face `LlamaForCausalLM` run on CPU in float32 for the same prompt, for the Llama 3.1 checkpoint (which sets `rope_scaling`), before and after LMX-03 (check out the two commits). Record the maximum logit difference and whether the argmax agrees.
5. Decode speed: time one decode step; record with the disk speed of DAM-04.

## Out of scope
- Fixing Mistral-Nemo (F5). A checkpoint with `attention_bias` true is only tested if one is at hand; otherwise record "no such checkpoint tested".

## Decisions
- The repository file is not edited for step 1; the print goes into a scratch copy, or the values are read in a debugger. The unit changes no code.
- Step 4 needs the Hugging Face model in RAM (about 32 GB in float32 for 8B); on a smaller Mac use float16 on MPS or a smaller Llama 3.1-style checkpoint and record which.

## Acceptance criteria
- [ ] `apple-manual` The two cache dtypes are recorded.
- [ ] `apple-manual` The prefill peak for 2K tokens is recorded.
- [ ] `apple-manual` The first traceback for Mistral-Nemo is recorded (file, line, exception).
- [ ] `apple-manual` The logit differences before and after LMX-03 are recorded, with the argmax verdicts.
- [ ] `apple-manual` The time of one decode step is recorded.

## Files
- `units/DAM-06-llama-section-10-points.md` (the `## Result` section only)
