---
id: MTC-08
title: "README: the experimental PyTorch backend on macOS"
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
deferred: false
blocked_by: ["Bonsai MLX README Bonsai section (BMX-22)", MTC-04, MTC-05, MTC-06, MTC-07, MTC-09]
parallel_with: []
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)"]
---

# MTC-08 — README torch backend

## Why
MTC-02 to MTC-07 and MTC-09 change what a Mac user can do: the torch classes and the LoRA classes can be imported, `AutoModel` has a `backend` keyword, and compression gives a clear error. The README's MacOS section (written by MXP-08, extended by BMX-22) does not say so, and its limits list would be out of date.

## Scope
In the `## MacOS` section of `README.md`, after the limits list and before the Bonsai subsection, add a short subsection `### PyTorch backend on macOS (experimental)`:
- `AutoModel.from_pretrained(repo, backend="torch")` uses the PyTorch classes on the MPS device. The default of `AutoModel` stays MLX. The torch classes can also be imported by name on a Mac (`from airllm import AirLLMBaseModel`); importing them does not change the default.
- One process can use one backend. Creating a torch model after an MLX Llama model, or an MLX Llama model after a torch model, raises an error that says so: use a new process. The Bonsai class is not affected.
- The status: not verified on Apple silicon until `units/DAM-09` has a result.
- `compression` needs an NVIDIA GPU and raises an error on a Mac.
- The LoRA classes can be imported on macOS and default to the best device; training on MPS is unverified (`units/DAM-10`).
Change the "no compression" item of the limits list to point to this subsection.

## Out of scope
- The Bonsai text (BMX-22) and the Llama quick start (MXP-08). Performance numbers.

## Decisions
- **Order for `README.md`:** MXP-08, then BMX-22, then this unit. BMX-22 is a blocker for that reason only: both add a subsection to the same section. CHECKED: the section is `README.md` lines 183 to 192 today.
- MXP-08 and BMX-22 already word their lines so that they stay true after this unit ("by default", "the default MLX backend"); this unit does not need to rewrite them, only the "no compression" item.
- The README states only what the code units guarantee on Linux tests. ASSUMED: the torch route works on MPS; the text says "experimental" and "not verified" for that reason.
- The word "experimental" and the pointer to DAM-09 are required while no run on Apple silicon exists.

## Acceptance criteria
- [x] `linux-local` `sed -n '/^## MacOS/,/^## /p' README.md | grep -c "### PyTorch backend on macOS"` prints `1`.
- [x] `linux-local` `sed -n '/^### PyTorch backend on macOS/,/^##/p' README.md | grep -c 'backend="torch"'` prints at least `1`; the same pipe with `grep -ci "experimental"` and with `grep -c "compression"` each print at least `1`; the same pipe with `grep -ci "new process"` prints at least `1`.
- [x] `linux-local` `grep -c "### Ternary-Bonsai 2.5" README.md` still prints `1`, and `T tests/test_bonsai_readme_example.py` still passes.
- [x] `linux-local` `git diff --stat` shows only `README.md`.

## Files
- `README.md`
