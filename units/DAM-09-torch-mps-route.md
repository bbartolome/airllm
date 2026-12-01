---
id: DAM-09
title: PyTorch MPS route through AutoModel on Apple silicon
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [DAM-01, "Mac torch compat AutoModel torch backend (MTC-05)"]
parallel_with: [DAM-02, DAM-03, DAM-04, DAM-06, DAM-07, DAM-10]
unblocks: []
---

# DAM-09 — Torch MPS route

## Why
Doc F1 says the PyTorch MPS route "was not run", and review section 6 lists "whether the MPS route works after a fix" as open. MTC-01, MTC-02, MTC-03 and MTC-05 make the route reachable; only a Mac can show that it runs.

## Scope
On the Mac of DAM-01, from `air_llm/`:
1. `python -c "import torch; print(torch.backends.mps.is_available())"`.
2. With a small standard checkpoint (for example `Qwen/Qwen2.5-0.5B-Instruct`): `AutoModel.from_pretrained(repo, backend="torch")`, then the Linux quick start of the README with `max_new_tokens=20`. Record the class name, `model.device`, the output text and the time per token.
3. The same prompt with Hugging Face `AutoModelForCausalLM` on MPS; compare the 20 greedy tokens.
4. In one process: construct an MLX Llama model, then call `AutoModel.from_pretrained(repo, backend="torch")`; record the error.
Record everything in `## Result`.

## Out of scope
- Fixing an MPS failure (it becomes a new MTC unit). Large models.

## Decisions
- A small model is enough: the question is whether the layer streaming of `airllm_base.py` works on the MPS device at all (dtype support, `set_module_tensor_to_device`, the `meta` device moves).
- When step 2 fails, record the first traceback; the README text of MTC-08 then stays "experimental" and names the failure.

## Acceptance criteria
- [ ] `apple-manual` Step 1 prints `True`.
- [ ] `apple-manual` Step 2 returns text; the class is a torch class, `model.device` is `mps`, and the shards on disk are `.safetensors` files, not `.mlx.npz`.
- [ ] `apple-manual` Step 3: the 20 tokens are equal, or the first differing position and both tokens are recorded.
- [ ] `apple-manual` Step 4 raises the `RuntimeError` of MTC-01 before any download.

## Files
- `units/DAM-09-torch-mps-route.md` (the `## Result` section only)
