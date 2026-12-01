---
id: LMX-08
title: Prefer the safetensors index and widen the download ignore list
module: llama-mlx
phase: phase:split
milestone: M6
deferred: false
blocked_by: [LMX-07]
parallel_with: ["Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX package init with lazy exports (BMX-23)", LMX-01, LMX-02, "Mac torch compat base class requires safetensors (MTC-03)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Deferred Apple manual 70B split (DAM-07)"]
---

# LMX-08 — Index order and ignore list

## Why
Two smaller faults of the download and split code in `air_llm/airllm/utils.py` (CHECKED by reading):
- L6: the index lookup tries `pytorch_model.bin.index.json` before `model.safetensors.index.json` (lines 591 to 597). A repository that has both is split from the `.bin` shards, which are slower to load and unsafe to unpickle.
- L7: the first `snapshot_download` ignores only `*.safetensors` and `*.bin` (lines 876 to 878). Repositories that also ship `*.pth` files or an `original/` directory (Meta's Llama repositories do) download those too.

## Scope
- L6: check `model.safetensors.index.json` first, then `pytorch_model.bin.index.json`; the two single-file branches keep their order (safetensors first, already so at lines 598 to 609).
- L7: `ignore_patterns=['*.safetensors', '*.bin', '*.pth', 'original/*']` at line 878.
- New test `air_llm/tests/test_split_index_order.py`.

## Out of scope
- `has_index` at lines 882 and 883 (it already accepts either index). The second `snapshot_download` at lines 885 to 887.

## Decisions
- Source: L6 (RECOMMENDED) and L7 (OPTIONAL). L7 is included because it is one line in a function this unit already tests.
- `original/*` matches files directly in `original/`; the Llama repositories keep `consolidated.*.pth` and `params.json` there. ASSUMED: no file of `original/` is needed by the split (the split reads only the index and the shards it names, lines 591 to 613).
- The test for L7 patches `huggingface_hub.snapshot_download` and reads the `ignore_patterns` it gets; no network.

## Acceptance criteria
- [x] `linux-local` `T tests/test_split_index_order.py::test_safetensors_index_wins` builds a temp directory with both index files, where the safetensors index names a real tiny shard and the `.bin` index names a file that does not exist, and asserts `split_and_save_layers` succeeds and `torch.load` (patched to raise) is never called.
- [x] `linux-local` `::test_bin_index_still_works_alone` asserts a directory with only the `.bin` index and its shard still splits.
- [x] `linux-local` `::test_ignore_patterns` patches `huggingface_hub.snapshot_download` to record its arguments and to return a prepared local directory, calls `find_or_create_local_splitted_path("org/name")`, and asserts the first call's `ignore_patterns` contains `*.safetensors`, `*.bin`, `*.pth` and `original/*`.
- [x] `linux-local` `T tests/test_split_single_file.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py` still pass.

## Demo (M6, split)
`T tests/test_split_single_file.py tests/test_split_index_order.py -q`: a single-file checkpoint is split without ever loading the whole file, and a repository with both index kinds is split from safetensors.

## Files
- `air_llm/airllm/utils.py`
- `air_llm/tests/test_split_index_order.py` (new)
