---
id: LMX-06
title: Reject compression, warn on device and dtype, drop the unused import, pick layers by index
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
deferred: false
blocked_by: [LMX-05]
parallel_with: ["Bonsai MLX streaming forward (BMX-14)", "Bonsai MLX AutoModel routing (BMX-16)", "Bonsai MLX hub repo id source (BMX-17)"]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Deferred Apple manual Llama points of section 10 (DAM-06)", "Mac torch compat MLX Llama requires the MLX persister (MTC-09)"]
---

# LMX-06 — Constructor checks and cleanup

## Why
The constructor of the MLX class accepts arguments it cannot honour (`air_llm/airllm/airllm_llama_mlx.py` lines 233 to 236, CHECKED): `device` defaults to `"cuda:0"` and is never used (L8); `compression` is passed to the split (line 249), which then calls `.cuda()` and fails late, after the download (P14, F3; `air_llm/airllm/utils.py` lines 513 and 523). The file also imports `SentencePieceProcessor` without using it (line 13, L9), and it picks a layer out of the loaded shard by list position (`['layers'][il]` at lines 348 and 438, L10).

## Scope
- L8: `device=None` as the default. A non-None `device` or `dtype` gives one `UserWarning` each: MLX chooses the device; the argument is ignored.
- P14: `compression is not None` raises `ValueError` at the top of `__init__`, before `find_or_create_local_splitted_path` (line 247).
- L9: remove the import at line 13.
- L10: a helper `_layer_weights(loaded, layer_index)` that returns the weights of one layer from what `load_model` returned: `loaded["layers"]` may be a list (take the entry whose index is `layer_index` when the list is long enough and that entry is not empty, else the single non-empty entry) or a dict keyed by the index as a string. Use it at both sites.
- Tests appended to `air_llm/tests/test_mlx_llama_generate.py`; one assertion added to `air_llm/tests/test_mlx_import_regression.py`.

## Out of scope
- `max_seq_len` and `prefetching` (accepted and unused; doc section 5.4 lists them without a change ID). The wrong log variable at line 231 and the stale loop index at lines 430 and 448 (doc section 5.5, no change ID): fix them here only as part of touching those lines for L10; no test is required for them.

## Decisions
- A warning for `device` and `dtype`, not an error. Source: L8 ("Reject or warn"); `AutoModel.from_pretrained(path, device=...)` calls written for Linux should keep working on a Mac.
- `compression` raises `ValueError`. Source: P14.
- L10 is OPTIONAL in the doc; it is included because the helper is small and the list-position access depends on how `tree_unflatten` builds a list from a single index (`persist/mlx_model_persister.py` line 102, CHECKED by reading).
- Removing the `sentencepiece` import does not remove the dependency from `setup.py`; other model families use it (`air_llm/airllm/__init__.py` lines 17 to 20, CHECKED).

## Acceptance criteria
- [x] `linux-local` `T tests/test_mlx_llama_generate.py::test_compression_raises_before_split` asserts `ValueError` for `AirLLMLlamaMlx(path, compression="4bit")` and that `<path>/splitted_model.4bit` does not exist afterwards.
- [x] `linux-local` `::test_device_and_dtype_warn` asserts one `UserWarning` for `device="cuda:0"` and one for `dtype="float16"`, and none for the defaults.
- [x] `linux-local` `::test_default_device_is_none` asserts `inspect.signature(AirLLMLlamaMlx.__init__).parameters["device"].default is None`.
- [x] `linux-local` `::test_layer_weights_helper` asserts the helper returns the right entry for: a list of length 2 with index 1; a list of length 1 with index 5 (single entry); a dict `{"3": {...}}` with index 3.
- [x] `linux-local` `T tests/test_mlx_import_regression.py` has a new test asserting the source has no line that starts with `from sentencepiece import`; the existing test still passes.
- [x] `linux-local` `T tests/test_mlx_llama_generate.py` passes as a whole, and `T tests/test_mlx_rope_theta.py --noconftest` passes.

## Demo (M6)
`T tests/test_mlx_llama_generate.py tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py -q`: the tiny Llama model generates through the MLX class with a `rope_parameters` theta, with `llama3` scaling, with bias terms, from a 1-D prompt and without `max_new_tokens`; `compression` is rejected before any split.

## Files
- `air_llm/airllm/airllm_llama_mlx.py`
- `air_llm/tests/test_mlx_llama_generate.py`
- `air_llm/tests/test_mlx_import_regression.py`
