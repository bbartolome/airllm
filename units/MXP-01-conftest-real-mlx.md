---
id: MXP-01
title: "Test base: load the real MLX before collection, run MLX tests on any OS, guard macOS without mlx"
module: mlx-platform
phase: phase:test-base
milestone: M1
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", "Mac torch compat Persister kind and require (MTC-01)", "Mac torch compat LoRA default device (MTC-06)", "Mac torch compat Inference example (MTC-07)", MXP-02, MXP-03, MXP-04, MXP-05, MXP-08]
unblocks: ["Bonsai MLX config reader (BMX-01)", "Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX key map and key index (BMX-03)", "Bonsai MLX Hadamard transform and packed linear (BMX-05)", "Bonsai MLX partial RoPE (BMX-07)", "Bonsai MLX gated delta recurrence (BMX-09)", "Bonsai MLX sampler and generation defaults (BMX-12)", "Bonsai MLX package init with lazy exports (BMX-23)", "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", MXP-06, MXP-07]
---

# MXP-01 — Conftest and MLX test guards

## Why
Bonsai tests need the real `mlx`. `tests/test_mlx_rope_theta.py` installs a mock `mlx` in `sys.modules` when `mlx.core` is not loaded yet (lines 22 to 51; CHECKED, V17). If that file is collected before a test that needs the real MLX, the later test fails. `tests/test_mlx_input_types.py` skips on every OS but macOS (line 5), although MLX runs on Linux (V1). On macOS without `mlx`, every test module that imports `airllm` at the top fails at collection (P7; review section 4). This unit fixes all three (P7, and the skip part of P8).

## Scope
- New `air_llm/tests/conftest.py`:
  - At import, try `import mlx.core` and `import mlx.nn`. Set `HAS_MLX` to True or False. This runs before any test module is imported, so the mock of `test_mlx_rope_theta.py` is never installed when the real MLX exists.
  - A pure helper `modules_to_ignore(platform: str, has_mlx: bool, tests_dir: Path) -> list[str]`. It returns `[]` unless `platform == "darwin" and not has_mlx`. In that case it returns the sorted names of the `test_*.py` files in `tests_dir` that have a top-level line matching `^(from|import)\s+(\.\.)?airllm`, without `test_mlx_rope_theta.py`.
  - `collect_ignore = modules_to_ignore(sys.platform, HAS_MLX, Path(__file__).parent)`.
- `air_llm/tests/test_mlx_input_types.py`: replace the darwin-only `skipUnless` at line 5 with a skip that depends only on whether `mlx.core` can be imported (`importlib.util.find_spec`, wrapped so that a missing parent package gives a skip, not an error).
- New `air_llm/tests/test_conftest_guards.py` with the tests below.

## Out of scope
- The CUDA skips (MXP-02) and the network call in `test_automodel.py` (MXP-03).
- Removing the mock from `test_mlx_rope_theta.py`. It stays (module decision).
- The `tiny_pack_dir` fixture. BMX-02 appends it to this conftest.

## Decisions
- The guard is a conftest import, not a plugin and not a change to `test_mlx_rope_theta.py`. Source: the mock test checks `"mlx.core" in sys.modules` and a non-None `__spec__` at lines 23 to 26 (CHECKED by reading), so a real import beforehand is enough (CHECKED, V17).
- The ignore rule is a top-level import scan, not a fixed list. CHECKED with `grep`: ten files match. Five are the files of P7: `test_automodel.py`, `test_check_space.py`, `test_compression.py`, `test_default_device.py`, `test_expert_streaming_compression.py`. Five more are not in the doc: `test_kimi_k3_split.py`, `test_lora_data.py`, `test_qwen38_flash_next_split.py`, `test_qwen3_8_split.py`, `test_streamed_lora.py`. `test_mlx_rope_theta.py` also matches and is excluded by name. `test_mlx_input_types.py` and `test_streaming_gpu.py` import inside functions and are not matched.
- The helper takes the platform as an argument so that Linux can test the darwin branch (module testing principle).
- `HAS_MLX` is a module constant of the conftest. Other test files do not import it; they use `pytest.importorskip("mlx.core")`.

## Acceptance criteria
- [ ] `linux-local` With the real MLX installed, the mock is not active after collection: `T tests/test_conftest_guards.py::test_real_mlx_is_loaded_before_collection` asserts that `sys.modules["mlx.core"]` has the attribute `hadamard_transform`.
- [ ] `linux-local` Order does not matter: `T tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py` gives 6 passed, 0 skipped.
- [ ] `linux-local` The mock path still works: `T tests/test_mlx_rope_theta.py --noconftest` gives 3 passed.
- [ ] `linux-local` `T tests/test_conftest_guards.py::test_modules_to_ignore_on_darwin_without_mlx` builds a temp directory with three files (one with `from airllm.utils import x` at the top, one with the import indented, one named `test_mlx_rope_theta.py` with a top-level import) and asserts the result is the first file only for `("darwin", False)`, and `[]` for `("darwin", True)` and `("linux", False)`.
- [ ] `linux-local` `T tests/test_conftest_guards.py::test_ignore_list_matches_repo` asserts that `modules_to_ignore("darwin", False, <tests dir>)` contains the ten files named in **Decisions** and does not contain `test_mlx_rope_theta.py`, `test_mlx_input_types.py` or `test_streaming_gpu.py`.
- [ ] `linux-local` `T tests --deselect tests/test_automodel.py` reports no skip with the reason "MLX is only available on macOS".

## Files
- `air_llm/tests/conftest.py` (new)
- `air_llm/tests/test_conftest_guards.py` (new)
- `air_llm/tests/test_mlx_input_types.py`
