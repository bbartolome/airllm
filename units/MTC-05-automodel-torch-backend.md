---
id: MTC-05
title: "AutoModel backend keyword: opt-in PyTorch route on macOS"
module: mac-torch-compat
phase: phase:torch-route
milestone: M7
deferred: false
blocked_by: ["Bonsai MLX AutoModel routing (BMX-16)", MTC-02, MTC-03]
parallel_with: ["Bonsai MLX demo gate (BMX-18)", "Bonsai MLX check script (BMX-20)", "Llama MLX index order and ignore list (LMX-08)"]
unblocks: ["Deferred Apple manual Torch MPS route (DAM-09)", MTC-08]
---

# MTC-05 — AutoModel torch backend

## Why
On macOS `AutoModel.from_pretrained` always ends in the MLX class or in the gate's `ValueError` (`air_llm/airllm/auto_model.py` lines 65 to 74; CHECKED). The torch classes, which `default_device()` would run on MPS, cannot be reached (F1). After MTC-02 and MTC-03 the classes are exported on macOS and ask for the right persister; the missing piece is a way to choose them.

## Scope
- `AutoModel.from_pretrained` takes a keyword `backend`, removed from `kwargs` before any constructor is called. Values: `None` (default), `"mlx"`, `"torch"`; anything else raises `ValueError`.
  - macOS, `None` or `"mlx"`: today's behaviour (gate, then `AirLLMLlamaMlx`).
  - macOS, `"torch"`: skip the gate and take the generic path of lines 76 to 79 (`get_module_class`, then the class from the `airllm` package).
  - Other systems, `None` or `"torch"`: today's behaviour. `"mlx"`: `ValueError` (the MLX Llama class is selected on macOS only).
  - A Bonsai pack (BMX-16's routing) with `backend="torch"`: `ValueError` (the pack is MLX-only). With `None` or `"mlx"` it routes as BMX-16 defines, on every system.
- The text of the macOS gate error (lines 70 to 73) gets one more sentence: pass `backend="torch"` to use the PyTorch classes on MPS, which is experimental.
- Tests appended to a new file `air_llm/tests/test_automodel_backend.py`.

## Out of scope
- Changing the macOS default, or falling back to torch automatically when the gate rejects an architecture (open point MTC-OP2). Whether a model runs on MPS (DAM-09).

## Decisions
- **Chosen option for the route part of F1: fix, opt-in.** The default stays MLX, so nothing changes for existing Mac users and for the Bonsai route. The torch route on MPS has never been run (doc F1: "This was not run"), so it must be an explicit choice until DAM-09 has a result.
- The keyword is handled in `AutoModel` only; the model classes never see it.
- **Order for `auto_model.py`:** BMX-16, then this unit. BMX-16 adds the Bonsai routing and wraps the two architecture lookups; this unit adds the `backend` branch around them. BMX-16 is a blocker for that reason only.
- MTC-02 is a blocker because the generic path reads the class from the package (lines 77 and 78), and MTC-03 because the class must ask for the safetensors persister.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_automodel_backend.py::test_macos_torch_backend_skips_gate` sets `auto_model.is_on_mac_os = True` and `auto_model.AirLLMLlamaMlx` to a stub with `monkeypatch`, patches `get_module_class` to return a stub module and class and `get_architecture` to fail the test when called from the gate, and asserts `from_pretrained("org/name", backend="torch")` constructs the stub class without a `backend` keyword.
- [ ] `linux-local` `::test_macos_default_is_unchanged` asserts that with `backend=None` and with `backend="mlx"` the MLX stub is constructed for `"LlamaForCausalLM"`, and the gate `ValueError` is raised for `"Qwen3_5ForConditionalGeneration"` with `backend="torch"` in its text.
- [ ] `linux-local` `::test_linux_backends` asserts on the unpatched Linux host: `backend="torch"` and `None` reach the patched `get_module_class`; `backend="mlx"` raises `ValueError`; `backend="x"` raises `ValueError`.
- [ ] `linux-local` `::test_bonsai_pack_and_backend` asserts `from_pretrained(tiny_pack_dir, backend="torch")` raises `ValueError` naming MLX, and `backend="mlx"` returns the Bonsai class.
- [ ] `linux-local` `T tests/test_bonsai_automodel.py` still passes unchanged.

## Files
- `air_llm/airllm/auto_model.py`
- `air_llm/tests/test_automodel_backend.py` (new)
