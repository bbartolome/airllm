---
id: MXP-04
title: Declare mlx for macOS arm64, psutil and numpy in setup.py
module: mlx-platform
phase: phase:packaging
milestone: M5
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", "Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", MXP-01, MXP-02, MXP-03, MXP-05, MXP-08]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Deferred Apple manual Intel install error (DAM-05)", MXP-07]
---

# MXP-04 — setup.py dependencies

## Why
`air_llm/setup.py` lines 30 to 42 do not declare `mlx`, `psutil` or `numpy` (CHECKED by reading: the list is `tqdm`, `torch>=2.4`, `transformers>=4.49,<6`, `accelerate>=1.0`, `safetensors`, `huggingface-hub`, `scipy`, `sentencepiece`). On a Mac, `import airllm` then fails until `mlx` is installed by hand (F6). `psutil` and `numpy` are imported by `airllm_llama_mlx.py` line 15 and `persist/mlx_model_persister.py` lines 10 (`psutil`) and 11 (`numpy`). P1 is NECESSARY, P2 is RECOMMENDED.

## Scope
- Add to `install_requires`: `'mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"'`, `'psutil'`, `'numpy'`.
- New test `air_llm/tests/test_setup_requirements.py` that parses `setup.py` with `ast` (it does not run it).

## Out of scope
- Declaring `mlx[cpu]` for Linux (module decision).
- `requirements.txt` (P3 is a README note, MXP-08).
- A version bump of the package.

## Decisions
- The marker text is exactly the one in P1.
- The floor is `0.32.4`. Source: mlx-vlm, whose code the Bonsai class ports, requires `mlx>=0.32.4` (`/Users/bbartolome/workspace/mlx-vlm/requirements.txt` line 1, CHECKED). The planner ran everything on 0.32.5 (V1). ASSUMED (A11): no API used by the plan is missing in 0.32.4. Review section 4 states that `mlx` 0.32.5 needs macOS 14.0 or later.
- `numpy` and `psutil` get no version bound, like the other unpinned entries.
- The test reads the file with `ast` because importing `setup.py` would call `setuptools.setup`.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_setup_requirements.py::test_mlx_marker` finds one requirement that starts with `mlx` and asserts that `packaging.requirements.Requirement` parses it, that its marker evaluates to True for `{"sys_platform": "darwin", "platform_machine": "arm64"}` and to False for `{"sys_platform": "darwin", "platform_machine": "x86_64"}` and for `{"sys_platform": "linux", "platform_machine": "aarch64"}`.
- [ ] `linux-local` `T tests/test_setup_requirements.py::test_psutil_and_numpy_declared` asserts both names are in the list.
- [ ] `linux-local` `T tests/test_setup_requirements.py::test_existing_requirements_kept` asserts that the eight entries listed in **Why** are still in the list, unchanged.

## Files
- `air_llm/setup.py`
- `air_llm/tests/test_setup_requirements.py` (new)
