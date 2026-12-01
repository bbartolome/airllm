---
id: MXP-05
title: Raise a clear ImportError on a Mac that is not arm64
module: mlx-platform
phase: phase:packaging
milestone: M5
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", "Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", MXP-01, MXP-02, MXP-03, MXP-04, MXP-08]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Deferred Apple manual Intel install error (DAM-05)", "Mac torch compat Torch class exports on macOS (MTC-02)"]
---

# MXP-05 — arm64 import guard

## Why
On an Intel Mac, or in a Rosetta Python on Apple silicon, there is no `mlx` wheel (F7; review section 4). `import airllm` then fails inside `airllm_llama_mlx.py` line 11 with a bare `ModuleNotFoundError: No module named 'mlx'`, which does not say why. `air_llm/airllm/__init__.py` lines 5 to 9 check only `platform == "darwin"` (CHECKED by reading). P4 asks for a clear `ImportError` that names Intel and Rosetta.

## Scope
- New module `air_llm/airllm/_platform_guard.py` with a pure function `check_macos_arch(sys_platform: str, machine: str) -> None`. It raises `ImportError` when `sys_platform == "darwin"` and `machine != "arm64"`. The message contains the words `Apple silicon`, `Intel` and `Rosetta`, the machine value it saw, and the check command `python3 -c "import platform; print(platform.machine())"`.
- `air_llm/airllm/__init__.py`: call `check_macos_arch(sys.platform, platform.machine())` before the `if is_on_mac_os:` block at line 8.
- New test `air_llm/tests/test_platform_guard.py`.

## Out of scope
- A check of the macOS version. `mlx` wheels need macOS 14.0 (review section 4); pip enforces that.
- The real run on an Intel Mac (DAM-05).

## Decisions
- The guard is a function with arguments so that Linux can test it (module testing principle). `_platform_guard.py` imports nothing but the standard library. The test imports it as `airllm._platform_guard`; that runs `airllm/__init__.py` first, which is fine on Linux, where the guard does nothing.
- `platform.machine()` reports `x86_64` both on Intel and under Rosetta (review section 7, host check row "Python"), so one condition covers both.
- The call is placed above line 8 and BMX-16 edits the lines inside the darwin branch; the two changes do not overlap (see `units/README.md`, shared files).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_platform_guard.py::test_intel_mac_raises` asserts `ImportError` for `("darwin", "x86_64")` and that the message contains `Intel`, `Rosetta`, `Apple silicon` and `x86_64`.
- [ ] `linux-local` `T tests/test_platform_guard.py::test_supported_hosts_pass` asserts no error for `("darwin", "arm64")`, `("linux", "x86_64")`, `("linux", "aarch64")` and `("win32", "AMD64")`.
- [ ] `linux-local` `T tests/test_platform_guard.py::test_init_calls_guard` reads `air_llm/airllm/__init__.py` as text and asserts that the line with `check_macos_arch(` comes before the line with `from .airllm_llama_mlx import`.
- [ ] `linux-local` `"$VENV/bin/python" -c "import airllm"` run from `air_llm/` still works on Linux.

## Files
- `air_llm/airllm/_platform_guard.py` (new)
- `air_llm/airllm/__init__.py`
- `air_llm/tests/test_platform_guard.py` (new)
