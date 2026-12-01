---
id: MTC-03
title: The torch base class asks for the safetensors persister
module: mac-torch-compat
phase: phase:torch-route
milestone: M7
deferred: false
blocked_by: [MTC-01]
parallel_with: ["Bonsai MLX config reader (BMX-01)", "Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX key map and key index (BMX-03)", "Bonsai MLX Hadamard transform and packed linear (BMX-05)", "Bonsai MLX partial RoPE (BMX-07)", "Bonsai MLX gated delta recurrence (BMX-09)", "Bonsai MLX sampler and generation defaults (BMX-12)", "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)"]
unblocks: [MTC-04, MTC-05]
---

# MTC-03 — Base class requires safetensors

## Why
After MTC-01 a class can ask for a persister kind, but the torch base class does not ask. On macOS `AirLLMBaseModel` would still split and load through the MLX persister (F1). The class already picks a usable device on a Mac: `device=None` resolves through `default_device()` to `"mps"` (`air_llm/airllm/airllm_base.py` lines 84 and 158; `air_llm/airllm/utils.py` lines 88 to 101; CHECKED).

## Scope
- In `AirLLMBaseModel.__init__` (`air_llm/airllm/airllm_base.py`), before `find_or_create_local_splitted_path` at line 150: `ModelPersister.require("safetensors")`.
- New test `air_llm/tests/test_base_requires_safetensors.py`.

## Out of scope
- The `AutoModel` route to this class on macOS (MTC-05). Whether the forward pass works on MPS (DAM-09). The compression check (MTC-04).

## Decisions
- **Chosen option for the base-class part of F1: fix.** One line makes the class independent of the platform default. Every subclass (`AirLLMLlama2`, the family classes, the LoRA classes) inherits it through `super().__init__`.
- The call is before the split, because the split itself persists through the global (`utils.py` lines 664 to 816).
- On Linux the call changes nothing: the default kind is already `safetensors`.
- When an MLX persister is already active in the process, the constructor raises the `RuntimeError` of MTC-01 before any shard download (through `AutoModel` with a repo id, `config.json` has been fetched by then).
- The reverse order (a torch class first, then `AirLLMLlamaMlx`) is not guarded; see MTC-01.
- On Linux the constructor now raises where it did not before in one case only: an MLX persister was put in the global by hand (LMX-01's `use_mlx_persister` does this, for the MLX class only, and undoes it). The last criterion guards against other effects.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_base_requires_safetensors.py::test_constructor_requires_safetensors` patches `airllm.airllm_base.find_or_create_local_splitted_path` to raise a marker exception, sets the persister global to `None`, calls `AirLLMBaseModel("x")`, and asserts the marker exception is raised and the global is now a `SafetensorModelPersister`.
- [ ] `linux-local` `::test_conflict_raises_before_split` (`pytest.importorskip("mlx.core")`) sets the global to an `MlxModelPersister`, patches `find_or_create_local_splitted_path` to fail the test when called, and asserts `RuntimeError`.
- [ ] `linux-local` `::test_constructor_does_not_use_the_platform_default` (`pytest.importorskip("mlx.core")`) patches `airllm.persist.model_persister.persister_kind_for` to return `"mlx"` for the duration of the call, sets the global to `None`, and constructs the class (split patched as above). It asserts the global is a `SafetensorModelPersister`. With that patch `get_model_persister()` would create an `MlxModelPersister`, so the test fails when the constructor calls `get_model_persister()` instead of `require("safetensors")`.
- [ ] `linux-local` `T tests/test_default_device.py tests/test_expert_streaming_compression.py` still pass.
- [ ] `linux-local` The suite without the network and CUDA files has no new failure: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` gives 0 failed. Baseline on the tree before any unit: 60 passed, 3 skipped, 0 failed for this command (V13 without the two CUDA tests); the passed count may only grow.

## Files
- `air_llm/airllm/airllm_base.py`
- `air_llm/tests/test_base_requires_safetensors.py` (new)
