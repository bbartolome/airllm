---
id: BMX-23
title: Create bonsai_mlx/__init__.py once, with lazy exports of every public name
module: bonsai-mlx
phase: phase:foundations
milestone: M2
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-02, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Llama MLX index order and ignore list (LMX-08)", "Mac torch compat base class requires safetensors (MTC-03)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: [BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12]
---

# BMX-23 — Package init with lazy exports

## Why
The package file `air_llm/airllm/bonsai_mlx/__init__.py` was to be created by whichever of six parallel units merged first. `plans/DECISIONS.md` (Navigator decisions, "Shared file") replaces that: the file has one owner, an earlier unit that creates it with all exports, and no other unit touches it. The exports must be lazy, because `airllm.auto_model` imports `airllm.bonsai_mlx.config` on machines without MLX (BMX-16), and most modules of the package import `mlx`.

## Scope
- New `air_llm/airllm/bonsai_mlx/__init__.py`:
  - A docstring: `"""MLX runtime for the Ternary-Bonsai pack (model_type prism_hadamard_qwen35)."""`.
  - A dict `_EXPORTS` that maps every public name of the package to its submodule, exactly the table "Package layout" of `modules/bonsai-mlx.md`:
    - `config`: `BONSAI_MODEL_TYPE`, `BonsaiConfig`, `read_raw_config`, `is_bonsai_config`, `load_bonsai_config`
    - `keymap`: `component_names`, `component_prefix`, `BonsaiKeyIndex`
    - `loader`: `BonsaiWeights`
    - `hadamard`: `hadamard_transform`, `HadamardQuantizedLinear`, `make_linear`, `HadamardQuantizedEmbedding`
    - `rope`: `rope_inv_freq`, `apply_partial_rope`
    - `attention`: `BonsaiAttention`
    - `gated_delta`: `compute_g_beta`, `gated_delta_step`, `gated_delta_sequential`, `gated_delta_chunked`, `gated_delta_update`
    - `gdn`: `BonsaiGatedRMSNorm`, `BonsaiGatedDeltaNet`
    - `block`: `BonsaiMLP`, `BonsaiDecoderLayer`
    - `cache`: `BonsaiCache`, `make_cache`
    - `sampling`: `GenerationDefaults`, `load_generation_defaults`, `sample_next`
    - `source`: `resolve_pack_dir`
    - `model`: `AirLLMBonsaiMlx`
  - `__all__ = sorted(_EXPORTS)`.
  - A module-level `__getattr__(name)` (PEP 562): for a name in `_EXPORTS`, `importlib.import_module("." + _EXPORTS[name], __name__)` and return `getattr(module, name)`; for any other name raise `AttributeError`. `__dir__()` returns `__all__`.
  - No other statement. In particular no `import mlx` and no eager import of a submodule.
- New test `air_llm/tests/test_bonsai_package_init.py`.

## Out of scope
- Any submodule. A name whose submodule does not exist yet raises `ModuleNotFoundError` when it is asked for; that is expected until the owning unit merges.
- The export of `AirLLMBonsaiMlx` from the top-level `airllm` package (BMX-16).

## Decisions
- One owner, lazy exports. Source: `plans/DECISIONS.md`, Navigator decisions, "Shared file `air_llm/airllm/bonsai_mlx/__init__.py`". The unit is small (one dict and two functions), so the serialised alternative is not needed.
- The file lists the exports of **all** thirteen modules, not only of the six first units, so that no later unit (BMX-04, 06, 08, 10, 11, 13) has to edit it. A unit that later adds a public name not in this table must be given this file through a blocker, as any shared file.
- Importing the package imports nothing else. That keeps `import airllm.bonsai_mlx.config` free of `mlx` (BMX-01's subprocess test, BMX-16's routing). CHECKED: PEP 562 module `__getattr__` is available on Python 3.7 and later; the venv has 3.12.
- Units and tests keep importing from the submodules (`from airllm.bonsai_mlx.config import BonsaiConfig`); the lazy names are a convenience for users.
- The tests do not need any submodule to exist: they put fake modules into `sys.modules`.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_package_init.py::test_import_is_lazy` runs a subprocess that imports `airllm.bonsai_mlx` by file path with `importlib.util` and asserts that no key of `sys.modules` starts with `mlx` and none starts with `airllm.bonsai_mlx.`.
- [ ] `linux-local` `::test_export_table` asserts `__all__` equals the sorted list of the 32 names of **Scope**, and that `_EXPORTS` maps each to the submodule given there.
- [ ] `linux-local` `::test_name_resolves_to_its_module` puts a fake module with an attribute `BonsaiConfig` into `sys.modules["airllm.bonsai_mlx.config"]` with `monkeypatch.setitem` and asserts `airllm.bonsai_mlx.BonsaiConfig` is that attribute; the same for `sample_next` with a fake `sampling` module.
- [ ] `linux-local` `::test_unknown_name` asserts `AttributeError` for `airllm.bonsai_mlx.nope`.
- [ ] `linux-local` `::test_every_export_resolves_when_its_module_exists` loops over `_EXPORTS`; for each submodule file that exists in the package directory it asserts `getattr(airllm.bonsai_mlx, name)` is `getattr(<submodule>, name)`. Names whose file does not exist yet are skipped, so the test tightens as units merge.
- [ ] `linux-local` `git status --short` shows only the two files of this unit.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new)
- `air_llm/tests/test_bonsai_package_init.py` (new)
