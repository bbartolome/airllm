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
- `AutoModel.from_pretrained` takes a keyword `backend`. Order inside the method:
  1. **First statement:** `backend = kwargs.pop("backend", None)`. This is before the Bonsai routing that BMX-16 put at the top, so no model class, and in particular not `AirLLMBonsaiMlx`, ever receives the keyword.
  2. **Value check, before any lookup:** anything but `None`, `"mlx"` or `"torch"` raises `ValueError`. No file is read and no network call is made before this check.
  3. **Bonsai pack given as a local directory** (BMX-16 reads its `config.json` here): `backend="torch"` raises `ValueError` (the pack is MLX-only); `None` or `"mlx"` returns the Bonsai class, on every system.
  4. **macOS, `backend="torch"`:** skip the gate and take the generic path of lines 76 to 79 (`get_module_class`, then the class from the `airllm` package).
  5. **macOS, `None` or `"mlx"`:** today's behaviour (gate, then `AirLLMLlamaMlx`).
  6. **Other systems:** `None` and `"torch"` take today's generic path. `"mlx"` takes the same lookup; when the lookup succeeds, the model is not a Bonsai pack, and `ValueError` is raised (the MLX Llama class is selected on macOS only) before any class is constructed.
  7. **Bonsai pack given as a repo id** (BMX-16's fallback, which runs only after the architecture lookup has failed): the Bonsai/`backend` rule of step 3 is applied there, that is **after** the `AutoConfig` lookup, because only then is the model known to be a Bonsai pack. `"torch"` raises `ValueError`; `None` or `"mlx"` returns the Bonsai class, on every system.
- The text of the macOS gate error (lines 70 to 73) gets one more sentence: pass `backend="torch"` to use the PyTorch classes on MPS, which is experimental.
- New test file `air_llm/tests/test_automodel_backend.py`.

## Out of scope
- Changing the macOS default, or falling back to torch automatically when the gate rejects an architecture (open point MTC-OP2). Whether a model runs on MPS (DAM-09).

## Decisions
- **Chosen option for the route part of F1: fix, opt-in.** The default stays MLX, so nothing changes for existing Mac users and for the Bonsai route. CHECKED: the macOS branch is `auto_model.py` lines 65 to 74 and the generic path is lines 76 to 79. The torch route on MPS has never been run (doc F1: "This was not run"), so it must be an explicit choice until DAM-09 has a result. ASSUMED: the generic classes work on the MPS device.
- The keyword is handled in `AutoModel` only; the model classes never see it. CHECKED: `from_pretrained` passes `**kwargs` on to the constructors (`auto_model.py` lines 74 and 79), and neither `AirLLMLlamaMlx.__init__` (lines 233 to 236) nor the Bonsai constructor (I8) accepts `backend`, so popping it first is required.
- The value check costs nothing and runs first. The Bonsai conflict for a repo id cannot be known before the lookup (S1 in `plans/DECISIONS.md` forbids reading `config.json` first), so it is raised after it. ASSUMED: BMX-16 is implemented as its unit says (local directory first, repo-id fallback after the lookup); this unit's tests fail if not.
- `auto_model.py` binds the name `AirLLMLlamaMlx` on darwin only (lines 10 and 11; CHECKED). Tests that replace it on Linux use `monkeypatch.setattr(auto_model, "AirLLMLlamaMlx", stub, raising=False)`.
- **Order for `auto_model.py`:** BMX-16, then this unit. BMX-16 adds the Bonsai routing and wraps the two architecture lookups; this unit adds the `backend` branch around them. BMX-16 is a blocker for that reason only.
- MTC-02 is a blocker because the generic path reads the class from the package (lines 77 and 78), and MTC-03 because the class must ask for the safetensors persister.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_automodel_backend.py::test_macos_torch_backend_skips_gate` sets `auto_model.is_on_mac_os = True` and sets `auto_model.AirLLMLlamaMlx` to a stub with `monkeypatch.setattr(..., raising=False)`, patches `get_module_class` to return a stub module and class and `get_architecture` to fail the test when called, and asserts `from_pretrained("org/name", backend="torch")` constructs the stub class and that the stub received no `backend` keyword.
- [ ] `linux-local` `::test_macos_default_is_unchanged` (same patches, `get_architecture` returning a fixed string) asserts: with `backend=None` and with `backend="mlx"` the MLX stub is constructed for `"LlamaForCausalLM"`, without a `backend` keyword; with `backend=None` and `"Qwen3_5ForConditionalGeneration"` the gate raises `ValueError`, and the error message contains the hint text `backend="torch"`.
- [ ] `linux-local` `::test_invalid_value_before_any_lookup` patches `get_architecture`, `get_module_class` and `huggingface_hub.hf_hub_download` to fail the test when called and asserts `ValueError` for `backend="x"`, for a repo id and for the tiny pack path.
- [ ] `linux-local` `::test_linux_backends` asserts on the unpatched Linux host, with `get_module_class` patched to return a stub: `backend="torch"` and `None` construct the stub; `backend="mlx"` raises `ValueError` and the stub is not constructed.
- [ ] `linux-local` `::test_bonsai_pack_path_and_backend` asserts `from_pretrained(tiny_pack_dir, backend="torch")` raises `ValueError` naming MLX; `backend="mlx"` and `backend=None` return the Bonsai class (the constructor is not given `backend`).
- [ ] `linux-local` `::test_bonsai_repo_id_and_backend` patches `get_module_class` to raise `ValueError("unrecognized")` and `hf_hub_download` to return the tiny pack's `config.json`, and patches `bonsai_mlx.model.AirLLMBonsaiMlx` with a stub. It asserts: `backend="mlx"` and `None` construct the stub without a `backend` keyword; `backend="torch"` raises `ValueError` naming MLX, and the lookup was called once before that (the check is after the lookup).
- [ ] `linux-local` `T tests/test_bonsai_automodel.py` still passes unchanged.

## Files
- `air_llm/airllm/auto_model.py`
- `air_llm/tests/test_automodel_backend.py` (new)
