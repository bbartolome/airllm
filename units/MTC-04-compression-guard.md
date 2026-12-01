---
id: MTC-04
title: Reject compression early when CUDA is not available
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
deferred: false
blocked_by: [MTC-03]
parallel_with: ["Bonsai MLX config reader (BMX-01)", "Bonsai MLX key map and key index (BMX-03)", "Bonsai MLX Hadamard transform and packed linear (BMX-05)", "Bonsai MLX partial RoPE (BMX-07)", "Bonsai MLX gated delta recurrence (BMX-09)", "Bonsai MLX sampler and generation defaults (BMX-12)", "Llama MLX llama3 rope_scaling (LMX-03)"]
unblocks: ["Deferred Apple manual Mac torch exports, LoRA and example (DAM-10)", MTC-08]
---

# MTC-04 — Compression guard

## Why
Compression needs an NVIDIA GPU: `compress_layer_state_dict` calls `.cuda()` (`air_llm/airllm/utils.py` lines 513 and 523) and `uncompress_layer_state_dict` uses `device="cuda"` and `.cuda()` (lines 118, 120, 134 to 136; CHECKED). On a Mac or a CPU host the torch class fails late, after the download, inside the split, with "Torch not compiled with CUDA enabled" (F3). When `bitsandbytes` is missing, the user is first told to install it (`air_llm/airllm/airllm_base.py` lines 138 to 140), which cannot help on a Mac.

## Scope
- In `air_llm/airllm/airllm_base.py`: a module-level pure function `check_compression_supported(compression, cuda_available: bool) -> None`. It returns for `compression is None`. Otherwise, when `cuda_available` is False, it raises `ValueError` whose text says that `compression` needs an NVIDIA GPU with CUDA, that it is not available on macOS (MPS) or on CPU, and to pass `compression=None`.
- `AirLLMBaseModel.__init__` calls `check_compression_supported(compression, torch.cuda.is_available())` before the `bitsandbytes` check at line 138.
- New test `air_llm/tests/test_compression_guard.py`.

## Out of scope
- Making compression work on MPS or CPU. `utils.py` (no change; LMX-07 and LMX-08 own that file). The MLX Llama class (LMX-06 rejects compression there, P14) and the Bonsai class (BMX-13).

## Decisions
- **Chosen option for F3: reject with a clear error.** A fix would need a quantizer that runs without CUDA: `bitsandbytes` 0.39.0 ships Linux libraries only (review section 4), and the calls are CUDA calls. That is new functionality, not a correction.
- The check is in the class constructor, not in `utils.py`. Every public route to compression goes through `AirLLMBaseModel.__init__` (the family and LoRA classes call `super().__init__`; CHECKED for `airllm_lora.py` lines 110 to 116). A direct call of `split_and_save_layers(compression=...)` on a host without CUDA still fails with the raw torch error; that function is not part of the README's API.
- The CUDA check comes before the `bitsandbytes` check, so a Mac user is not sent to install a package that cannot work.
- The function takes `cuda_available` as an argument so that it is testable without CUDA. The constructor tests patch `torch.cuda.is_available`, so they give the same result on a host with CUDA.
- On Linux without CUDA the constructor now raises `ValueError` where it raised `ImportError` (no `bitsandbytes`) or failed inside the split before. CHECKED: no existing test constructs a class with `compression` set (`grep "compression=" tests/*.py`: only `check_space` calls, a subtest label, and the GPU script `test_streaming_gpu.py` line 42).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_compression_guard.py::test_no_cuda_raises` asserts `ValueError` for `("4bit", False)` and `("8bit", False)`, with `CUDA`, `macOS` and `compression=None` in the text.
- [ ] `linux-local` `::test_none_and_cuda_pass` asserts no error for `(None, False)` and `("4bit", True)`.
- [ ] `linux-local` `::test_constructor_rejects_before_split` sets `torch.cuda.is_available` to return False with `monkeypatch.setattr` (so the result does not depend on the host), patches `find_or_create_local_splitted_path` to fail the test when called, and asserts `AirLLMBaseModel("x", compression="4bit")` raises `ValueError`, also when `airllm.airllm_base.bitsandbytes_installed` is patched to False.
- [ ] `linux-local` `::test_constructor_passes_with_cuda` sets `torch.cuda.is_available` to return True and `bitsandbytes_installed` to True, patches `find_or_create_local_splitted_path` to raise a marker exception, and asserts the marker is raised (the guard let the call through).
- [ ] `linux-local` `T tests/test_base_requires_safetensors.py tests/test_expert_streaming_compression.py` still pass.
- [ ] `linux-local` The suite without the network and CUDA files has no new failure: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` gives 0 failed. Baseline on the tree before any unit: 60 passed, 3 skipped, 0 failed for this command; the passed count may only grow.

## Files
- `air_llm/airllm/airllm_base.py`
- `air_llm/tests/test_compression_guard.py` (new)
