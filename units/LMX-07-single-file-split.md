---
id: LMX-07
title: Split a single-file checkpoint by reading only each layer's keys
module: llama-mlx
phase: phase:split
milestone: M6
deferred: false
blocked_by: []
parallel_with: ["Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", "MLX platform conftest and MLX test guards (MXP-01)", "MLX platform CUDA test skips (MXP-02)", "MLX platform offline AutoModel test (MXP-03)", "MLX platform setup.py dependencies (MXP-04)", "MLX platform arm64 import guard (MXP-05)", "MLX platform README Mac path (MXP-08)"]
unblocks: [LMX-08]
---

# LMX-07 — Single-file split

## Why
For a single-file checkpoint, the split loads the whole weight file again for every layer: the `else` branch at `air_llm/airllm/utils.py` lines 787 to 803 calls `load_file(to_load, device='cpu')` (line 799) inside the per-layer loop and merges it into `state_dict` (CHECKED by reading). A 16 GB file is read once per layer, and the whole file is in RAM each time (F13). L5 is NECESSARY on Macs with 16 GB or 32 GB of RAM.

## Scope
- In `split_and_save_layers`, for a single-file **safetensors** checkpoint: do not call `load_file` on the whole file. For each layer, open the file with `safetensors.safe_open(to_load, framework="pt", device="cpu")` and read only the keys `k` with `layer_owner(k, layers) == layer` (and without the `cpu_resident_marker`, as lines 800 to 802 do today). Put only those tensors into `state_dict`.
- The single-file `.bin` path (`torch.load`, line 797) loads the file once, on the first layer that needs it, and keeps the dict for the following layers; it is not reloaded per layer.
- New test `air_llm/tests/test_split_single_file.py`.

## Out of scope
- The sharded path (lines 754 to 785). `delete_original` on plain files (doc section 5.2). The Bonsai pack: its class does not use the split (Bonsai MLX module decision).

## Decisions
- Per-layer key reads with `safe_open`. Source: L5 ("Load a single-file checkpoint once. Load only the keys of each layer"). `safe_open` is already imported in this file (line 25 and again at line 601, CHECKED).
- The saved shards must be identical to today's. The test compares them tensor by tensor with a split made by the code before the change, reproduced in the test by calling `load_file` and filtering by prefix.
- The existing free-memory step (lines 818 to 823) stays: after a layer is saved, its tensors leave `state_dict`.
- This runs on Linux with the default safetensors persister; no MLX is needed.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_split_single_file.py::test_whole_file_is_never_loaded` builds a single-file checkpoint with an embedding, 3 layers, a norm and a head in a temp directory, patches `airllm.utils.load_file` to raise, runs `split_and_save_layers`, and asserts it succeeds.
- [ ] `linux-local` `::test_shards_have_exactly_their_keys` asserts each saved shard holds exactly the keys with its layer prefix and that every tensor equals the source tensor.
- [ ] `linux-local` `::test_each_key_is_read_once` wraps `safetensors.safe_open` to count `get_tensor` calls per key: every key of the file is read exactly once in total.
- [ ] `linux-local` `::test_bin_checkpoint_is_loaded_once` builds a single-file `pytorch_model.bin`, wraps `torch.load` with a counter, and asserts 2 calls at most: the single-file `.bin` branch already loads the file once at line 607 to list its keys, and the data load is the second. (The sharded index files are JSON, read at lines 592 to 593 and 596 to 597, and are not involved.)
- [ ] `linux-local` `T tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py tests/test_check_space.py` still pass.

## Files
- `air_llm/airllm/utils.py`
- `air_llm/tests/test_split_single_file.py` (new)
