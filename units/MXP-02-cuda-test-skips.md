---
id: MXP-02
title: Skip the CUDA-only compression tests when CUDA is not available
module: mlx-platform
phase: phase:test-base
milestone: M1
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", "Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", MXP-01, MXP-03, MXP-04, MXP-05, MXP-08]
unblocks: [MXP-06, MXP-07]
---

# MXP-02 — CUDA test skips

## Why
`tests/test_compression.py` calls `.cuda()` at lines 20, 21, 47, 48 and 49 (CHECKED by reading). On a machine without CUDA both tests fail with "Torch not compiled with CUDA enabled" (CHECKED, V13: the only 2 failures of the baseline). P6 is NECESSARY: the suite must be green on Apple silicon and on the Linux test host.

## Scope
- `air_llm/tests/test_compression.py`: skip `test_should_compress_uncompress` and `test_one_dim_tensors_stay_uncompressed` when `torch.cuda.is_available()` is False, with the reason `"needs CUDA (bitsandbytes compression)"`.

## Out of scope
- Making compression work without CUDA (F3; MTC-04 rejects it with a clear error).
- The import at line 7 of that file on macOS without mlx (MXP-01 covers it).

## Decisions
- Skip, do not rewrite to CPU. Source: P6 says "Skip the CUDA-only tests when CUDA is not available"; `compress_layer_state_dict` itself calls `.cuda()` (`air_llm/airllm/utils.py` lines 513 and 523, CHECKED), so a CPU tensor would not help.
- The skip is on each test method, not on the module, so a future CPU-only test in the file still runs.

## Acceptance criteria
- [x] `linux-local` `T tests/test_compression.py -rs` gives 0 failed and 2 skipped, and both skip lines show the reason `needs CUDA`.
- [x] `linux-local` `git diff --stat` shows only `air_llm/tests/test_compression.py`.

## Files
- `air_llm/tests/test_compression.py`
