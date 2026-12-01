---
id: MTC-09
title: The MLX Llama class asks for the MLX persister, so mixing backends is refused in both orders
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
deferred: false
blocked_by: ["Llama MLX constructor checks and cleanup (LMX-06)", MTC-01, MTC-03]
parallel_with: ["Bonsai MLX generate with EOS stop (BMX-15)", "Bonsai MLX parity with mlx-vlm on the tiny pack (BMX-19)", MTC-02]
unblocks: ["Deferred Apple manual Torch MPS route (DAM-09)", MTC-08]
---

# MTC-09 — MLX Llama requires the MLX persister

## Why
MTC-01 and MTC-03 refuse to create a torch class when an MLX persister is active. The other order was not checked: after a torch class has created the safetensors persister, `AirLLMLlamaMlx` would call `ModelPersister.get_model_persister()`, get the safetensors persister, and fail later with an unclear error. `plans/DECISIONS.md` (Navigator decisions, MTC-OP1) settles it: one persister per process, checked in both directions. `air_llm/airllm/airllm_llama_mlx.py` calls `get_model_persister()` at seven places (lines 275, 320, 347, 367, 416, 437, 453; CHECKED), all after construction, so one check in the constructor covers them.

## Scope
- In `AirLLMLlamaMlx.__init__` (`air_llm/airllm/airllm_llama_mlx.py`), before `find_or_create_local_splitted_path` (line 247 today) and after the argument checks that LMX-06 adds: `ModelPersister.require("mlx")`.
- New test `air_llm/tests/test_mlx_llama_requires_mlx_persister.py`, starting with `pytest.importorskip("mlx.core")`.

## Out of scope
- The Bonsai class: it uses no persister. Any other change to the MLX class.

## Decisions
- Source: `plans/DECISIONS.md`, Navigator decisions, MTC-OP1.
- **Order for `airllm_llama_mlx.py`:** LMX-02, LMX-03, LMX-04, LMX-05, LMX-06, then this unit. LMX-06 is a blocker for that reason: it rewrites the top of the same constructor (L8, P14). This is the only link between the MTC and LMX modules.
- The call is before the split, because the split persists through the global (`air_llm/airllm/utils.py` lines 664 to 816).
- With no persister yet, `require("mlx")` creates the MLX persister on every system, also on Linux. That is the right kind for this class, and it replaces the need to patch the global by hand: LMX-01's `use_mlx_persister` still works (it sets an MLX persister, which `require("mlx")` accepts).
- On Linux the global may already hold a safetensors persister, because some existing tests assign one at import time (`tests/test_kimi_k3_split.py` line 35; CHECKED). A test that constructs `AirLLMLlamaMlx` must therefore set the global first (to `None` or to an MLX persister) with `monkeypatch`, as LMX-01's helper does. Tests of LMX-01 to LMX-06 already do.
- The mock path of `tests/test_mlx_rope_theta.py` is not affected: the call is inside the constructor, which that file never runs.

## Acceptance criteria
- [x] `linux-local` `T tests/test_mlx_llama_requires_mlx_persister.py::test_torch_first_then_mlx_llama_raises` sets the global to `None` with `monkeypatch`, calls `ModelPersister.require("safetensors")` (what a torch class does), patches `airllm.airllm_llama_mlx.find_or_create_local_splitted_path` to fail the test when called, and asserts `AirLLMLlamaMlx("x")` raises `RuntimeError` whose text contains `mlx`, `safetensors` and `process`.
- [x] `linux-local` `::test_mlx_first_then_torch_raises` sets the global to `None`, patches the split of the MLX class to raise a marker exception, constructs `AirLLMLlamaMlx("x")` (the marker is raised and the global is now an `MlxModelPersister`), then asserts `AirLLMBaseModel("x")` raises `RuntimeError` before its own split is called.
- [x] `linux-local` `::test_constructor_creates_mlx_persister` sets the global to `None` and asserts that after the constructor (split patched to raise a marker) the global is an `MlxModelPersister`, on the Linux host.
- [x] `linux-local` `T tests/test_mlx_llama_generate.py tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py` still pass, and `T tests/test_mlx_rope_theta.py --noconftest` passes.
- [x] `linux-local` The suite without the network and CUDA files has no new failure: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` gives 0 failed.

## Files
- `air_llm/airllm/airllm_llama_mlx.py`
- `air_llm/tests/test_mlx_llama_requires_mlx_persister.py` (new)
