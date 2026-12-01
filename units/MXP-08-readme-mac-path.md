---
id: MXP-08
title: "Correct the README for the Mac path: MLX backend, arm64 check, Llama quick start, limits"
module: mlx-platform
phase: phase:docs
milestone: M5
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", "Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", MXP-01, MXP-02, MXP-03, MXP-04, MXP-05]
unblocks: ["Bonsai MLX README Bonsai section (BMX-22)"]
---

# MXP-08 — README Mac path

## Why
The README misleads Mac users (F8). CHECKED by reading `README.md`: line 109 loads `Qwen/Qwen3-32B`, which the macOS gate rejects; line 133 uses `model.device` and line 138 uses `generation_output.sequences`, which the MLX class does not have (`air_llm/airllm/airllm_llama_mlx.py` lines 233 and 302); line 185 says "run the code the same as on linux"; line 188 gives "python native" advice with a Stack Overflow link. P12 is NECESSARY; P3, P5, P13 and P15 are RECOMMENDED.

## Scope
Rewrite the `## MacOS` section (lines 183 to 192) so that it contains:
- A statement that on a Mac `AutoModel` uses the MLX backend by default, not the PyTorch code that runs on Linux (P13). The words "by default" are required: MTC-08 later documents an opt-in PyTorch backend, and this sentence must stay true then.
- The requirements: Apple silicon, macOS 14.0 or later, native arm64 Python; the check command `python3 -c "import platform; print(platform.machine())"` must print `arm64` (P5). Remove the Stack Overflow link.
- `pip install airllm` installs `mlx` on Apple silicon (true after MXP-04). A note that the root `requirements.txt` is for the training code and is not the Mac path (P3).
- A complete Mac quick start with a Llama checkpoint (P12): `AutoModel.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")` (or another `LlamaForCausalLM` repo), tokenizer call with `return_tensors="np"`, `model.generate(input_ids, max_new_tokens=20)` with the ids as the first positional argument, and `print(output)` of the returned string. No `model.device`, no `.sequences`.
- A list of limits of the MLX backend: it runs only `LlamaForCausalLM` and `MistralForCausalLM`; greedy decoding only; no compression; Mistral checkpoints with an explicit `head_dim` (for example Mistral-Nemo) are not supported (P15, which documents F5). This unit writes no Bonsai text; BMX-22 later edits this line and adds the Bonsai subsection.
- Keep the notebook link of line 192.
Add one sentence after the Linux quick start (after line 139) that points Mac users to the MacOS section.

## Out of scope
- The Bonsai subsection (BMX-22). `README_ja.md` (P16). The broken link of P17: already fixed (CHECKED: line 192 has no space between `]` and `(`; commit `71d7134`).
- Any code change.

## Decisions
- The Linux quick start at lines 100 to 139 stays; P12 is met by a separate Mac example, because the Linux example is correct for Linux.
- The example model is a Llama one. Source: P12 ("a Llama or Mistral example"); `MLX_ARCHITECTURES` at `auto_model.py` line 31.
- The README states that `generate` returns text, and the example passes `max_new_tokens=20` explicitly. The README does not say that the argument is required, so the text is correct before LMX-05 (omitting it raises `TypeError`, `airllm_llama_mlx.py` line 297) and after it (a default of 20 exists).

## Acceptance criteria
- [ ] `linux-local` `sed -n '/^## MacOS/,/^## /p' README.md | grep -c "model.device"` prints `0`, and the same pipe with `grep -c "\.sequences"` prints `0`.
- [ ] `linux-local` `sed -n '/^## MacOS/,/^## /p' README.md | grep -c "platform.machine()"` prints at least `1`, and `grep -c "stackoverflow" README.md` prints `0`.
- [ ] `linux-local` `sed -n '/^## MacOS/,/^## /p' README.md | grep -ci "same as on linux"` prints `0`; `grep -c "requirements.txt" README.md` prints at least `1`; `grep -ci "head_dim" README.md` prints at least `1`.
- [ ] `linux-local` The Python block of the MacOS section compiles: extract it with `awk` and run `"$VENV/bin/python" -m py_compile` on a temp copy outside the repository.
- [ ] `linux-local` `git diff --stat` shows only `README.md`.

## Files
- `README.md`
