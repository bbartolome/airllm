---
id: DAM-09
title: PyTorch MPS route through AutoModel on Apple silicon
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [DAM-01, MTC-05, MTC-09]
parallel_with: [DAM-02, DAM-03, DAM-06, DAM-07, DAM-10]
unblocks: []
---

# DAM-09 — Torch MPS route

## Why
Doc F1 says the PyTorch MPS route "was not run", and review section 6 lists "whether the MPS route works after a fix" as open. MTC-01, MTC-02, MTC-03, MTC-05 and MTC-09 make the route reachable and guarded; only a Mac can show that it runs.

## Scope
On the Mac of DAM-01, from `air_llm/`:
1. `python -c "import torch; print(torch.backends.mps.is_available())"`.
2. With a small standard checkpoint (for example `Qwen/Qwen2.5-0.5B-Instruct`): `AutoModel.from_pretrained(repo, backend="torch")`, then the Linux quick start of the README with `max_new_tokens=20`. Record the class name, `model.device`, the output text and the time per token.
3. The same prompt with Hugging Face `AutoModelForCausalLM` on MPS; compare the 20 greedy tokens.
4. Both orders, each in its own fresh process: (a) construct an MLX Llama model, then call `AutoModel.from_pretrained(repo, backend="torch")`; (b) call `AutoModel.from_pretrained(repo, backend="torch")`, then construct an MLX Llama model with `AutoModel.from_pretrained(<Llama repo>)`. Record both errors.
5. Qwen3.5 through the torch route: `AutoModel.from_pretrained(<smallest Qwen3.5 checkpoint at hand>, backend="torch")` and 5 new tokens. This architecture has its own class (`ARCH_OVERRIDES` maps `Qwen3_5ForConditionalGeneration` to `AirLLMQwen3_5`, `auto_model.py` line 25), and the LoRA class of DAM-10 extends it. When no Qwen3.5 checkpoint fits the disk, record "not run" and the size that was needed.
Record everything in `## Result`.

## Out of scope
- Fixing an MPS failure (it becomes a new MTC unit). Large models.

## Decisions
- A small model is enough: the question is whether the layer streaming of `airllm_base.py` works on the MPS device at all (dtype support, `set_module_tensor_to_device`, the `meta` device moves).
- When a step fails, record the first traceback. The failure is routed to a new MTC unit, as `modules/deferred-apple-manual.md` says; this unit changes no code and no README text.
- Step 2 uses a standard architecture on the generic class; step 5 covers the one dedicated torch class that the LoRA classes build on.

## Acceptance criteria
- [ ] `apple-manual` Step 1 prints `True`.
- [ ] `apple-manual` Step 2 returns text; the class is a torch class, `model.device` is `mps`, and the shards on disk are `.safetensors` files, not `.mlx.npz`.
- [ ] `apple-manual` Step 3: the 20 tokens are equal, or the first differing position and both tokens are recorded.
- [ ] `apple-manual` Step 4 (a) raises the `RuntimeError` of MTC-01 before any shard download of the second model.
- [ ] `apple-manual` Step 4 (b) raises the same `RuntimeError` (MTC-09) before any shard download of the second model.
- [ ] `apple-manual` Step 5: the class name, the device and the 5 tokens are recorded, or "not run" with the reason.

## Files
- `units/DAM-09-torch-mps-route.md` (the `## Result` section only)
