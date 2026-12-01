---
id: LMX-01
title: Tiny random Llama checkpoint that runs generate through the MLX class on Linux
module: llama-mlx
phase: phase:llama-harness
milestone: M6
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: ["Bonsai MLX config reader (BMX-01)", "Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX key map and key index (BMX-03)", "Bonsai MLX Hadamard transform and packed linear (BMX-05)", "Bonsai MLX partial RoPE (BMX-07)", "Bonsai MLX gated delta recurrence (BMX-09)", "Bonsai MLX sampler and generation defaults (BMX-12)", LMX-02, "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [LMX-03]
---

# LMX-01 — Tiny Llama generate harness

## Why
Three MLX test files exist, but none builds a model or calls `generate` (P9; CHECKED: `tests/test_mlx_import_regression.py`, `tests/test_mlx_input_types.py`, `tests/test_mlx_rope_theta.py`). Every later fix of this module changes the forward pass or `generate`, so the module first needs a tiny random Llama checkpoint that goes through the whole MLX class: split, load, prefill, decode.

## Scope
- New `air_llm/tests/mlx_llama_fixtures.py` with interface **J1** of `modules/llama-mlx.md`: `TINY_LLAMA_CONFIG`, `build_tiny_llama`, `use_mlx_persister`.
- New `air_llm/tests/test_mlx_llama_generate.py`, starting with `pytest.importorskip("mlx.core")`.
- Weight init in `build_tiny_llama`: `torch.manual_seed(seed)`; matrices `torch.randn(shape) * 0.05`; norm weights `1 + 0.05 * torch.randn(shape)`; all float32; saved with `safetensors.torch.save_file` as `model.safetensors`.
- The tokenizer files are the `WordLevel` kind of V12 with the vocabulary `{"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5}`.

## Out of scope
- Any change to `airllm_llama_mlx.py`, `utils.py` or the persisters. This unit only adds tests; it pins the current behaviour.
- A numeric comparison with Hugging Face (the units that change numerics add their own references).

## Decisions
- The MLX persister is selected by patching the module global, as the existing split tests select the safetensors persister (CHECKED: `tests/test_kimi_k3_split.py` lines 30 and 31 import `airllm.persist.model_persister` and the persister class; the global is `model_persister`, `air_llm/airllm/persist/model_persister.py` line 4; `test_kimi_k3_split.py` line 35 assigns it).
- ASSUMED (A1): with that patch, `AirLLMLlamaMlx(<tiny dir>)` works on Linux: the split writes `<layer>.mlx.npz` files through `MlxModelPersister.persist_model` (`persist/mlx_model_persister.py` lines 77 to 88) and `load_model` reads them (lines 91 to 113). When this assumption fails, the unit reports the first traceback and stops; it must not change product code to make it pass.
- The split writes into the temp directory of the fixture (`<dst>/splitted_model`), never into the repository.
- The test pins today's behaviour, including the known faults that later units fix: `generate` without `max_new_tokens` raises `TypeError` (line 297). LMX-05 replaces that test.
- `AutoConfig` and `AutoTokenizer` load the tiny directory locally, with no network (the config has `model_type` `llama`).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_mlx_llama_generate.py::test_generate_returns_text` builds the tiny checkpoint, constructs `AirLLMLlamaMlx(str(path))`, calls `generate(np.array([[1, 3, 4]]), max_new_tokens=3)` and asserts a `str` is returned.
- [ ] `linux-local` `::test_model_generate_yields_tokens` takes 3 items from `model_generate(mx.array([[1, 3, 4]]))` and asserts each is an `mx.array` of shape `(1,)` with a value in `[0, 128)`.
- [ ] `linux-local` `::test_generation_is_deterministic` asserts two model objects on the same directory give the same 3 tokens.
- [ ] `linux-local` `::test_split_files_exist` asserts that `<path>/splitted_model/` holds `model.embed_tokens.mlx.npz`, `model.layers.0.mlx.npz`, `model.layers.1.mlx.npz`, `model.norm.mlx.npz`, `lm_head.mlx.npz` and their `.mlx.done` markers.
- [ ] `linux-local` `::test_missing_max_new_tokens_raises_today` asserts `TypeError` for `generate(ids)` (pins the fault of L11).
- [ ] `linux-local` `::test_persister_patch_is_undone` asserts that after a test that used `use_mlx_persister`, `airllm.persist.model_persister.model_persister` is back to its previous value.
- [ ] `linux-local` `T tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py` still pass in the same run as this file (the patch does not leak): `T tests/test_mlx_llama_generate.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py`.

## Demo (M6, first half)
`T tests/test_mlx_llama_generate.py -q`: a random 2-layer Llama model is split into MLX shards and generates 3 tokens through `AirLLMLlamaMlx` on the Linux CPU backend.

## Files
- `air_llm/tests/mlx_llama_fixtures.py` (new)
- `air_llm/tests/test_mlx_llama_generate.py` (new)
