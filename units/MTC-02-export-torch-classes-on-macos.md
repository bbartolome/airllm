---
id: MTC-02
title: Export the torch and LoRA classes on macOS through one shared export function
module: mac-torch-compat
phase: phase:torch-route
milestone: M7
deferred: false
blocked_by: ["Bonsai MLX AutoModel routing (BMX-16)", "MLX platform arm64 import guard (MXP-05)"]
parallel_with: ["Bonsai MLX generate with EOS stop (BMX-15)", "Bonsai MLX parity with mlx-vlm on the tiny pack (BMX-19)", MTC-09]
unblocks: ["Deferred Apple manual Mac torch exports, LoRA and example (DAM-10)", MTC-05]
---

# MTC-02 — Torch class exports on macOS

## Why
On macOS the package exports only `AirLLMLlamaMlx` and `AutoModel` (`air_llm/airllm/__init__.py` lines 8 to 10; CHECKED). The torch classes, the LoRA classes and `AirLLMLlama2` are exported in the `else` branch only (lines 11 to 47). So on a Mac `from airllm import AirLLMLoRA` fails (F9), `from airllm import AirLLMLlama2` fails (F10, `inference_example.py` line 1), and `AutoModel`'s generic path cannot find `AirLLMBaseModel` on the package (`auto_model.py` lines 77 and 78 do `getattr(importlib.import_module("airllm"), class_name)`; F1).

## Scope
- New `air_llm/airllm/_exports.py` with `export_torch_classes(namespace: dict, package: str) -> None`. It holds the logic of today's `else` branch (lines 14 to 47), but it is **not a verbatim move**. Three substitutions are required, because the code now runs inside a function of another module:
  1. The four core names are imported inside the function and then bound explicitly: `namespace["AirLLMBaseModel"] = AirLLMBaseModel`, and the same for `AutoModel`, `split_and_save_layers` and `NotEnoughSpaceException`. A plain `from .airllm_base import AirLLMBaseModel` inside a function creates a function local only, and `from airllm import AutoModel` would then fail on Linux.
  2. The loop imports with `__import__(package + _module, fromlist=[_name])`, not with `__name__`: inside `_exports.py`, `__name__` is `airllm._exports`.
  3. The loop stores with `namespace[_name] = ...`, not with `globals()[_name]`: `globals()` there is the dict of `_exports.py`.
  The warning text and the tuple of 13 optional classes are unchanged.
- `air_llm/airllm/__init__.py`: the `else` branch becomes one call, `export_torch_classes(globals(), __name__)`. The darwin branch keeps its MLX imports (and the Bonsai import of BMX-16) and then makes the same call. The `if is_on_mac_os:` … `else:` structure stays.
- New test `air_llm/tests/test_package_exports.py`.

## Out of scope
- Whether those classes work on a Mac (MTC-03 to MTC-06; DAM-09, DAM-10). The arm64 guard (MXP-05). Exporting the Bonsai class on Linux (OP8).

## Decisions
- **Chosen option for the export part of F9 and F10: fix.** The classes are plain torch code. CHECKED on the Linux CPU host: all 13 optional names plus `AirLLMBaseModel` import without CUDA. That shows that the imports need no CUDA; it does not show that they succeed on darwin. ASSUMED for a real Mac; DAM-10 step 1 proves it. The darwin branch itself is run on Linux by `test_darwin_branch_imports_torch_classes`, with the platform patched in a subprocess (possible because `airllm_llama_mlx` imports on Linux with `mlx[cpu]`, V17). The defensive loop already turns a failing optional import into a warning.
- **Importable by name, not the default.** After this unit `from airllm import AirLLMBaseModel` (and the family and LoRA classes) works on darwin. That does not change what `AutoModel.from_pretrained` returns on a Mac: its default stays the MLX class, and the torch classes are chosen only with `backend="torch"` (MTC-05) or by constructing a class by name. A user who constructs a torch class by name on a Mac has opted in by doing so.
- The code moves into a function in its own module so that Linux can test it and so that both branches run the same code. The names exported on Linux do not change.
- The `if`/`else` structure is kept on purpose: BMX-16's test `test_darwin_branch_exports_class` asserts that the Bonsai import line sits between `if is_on_mac_os:` and `else:`.
- **Order for `airllm/__init__.py`:** MXP-05 (guard above line 8), then BMX-16 (one import in the darwin branch), then this unit. Both are blockers of this unit, because this unit rewrites the block they edit. MXP-05 comes before BMX-16 by their waves (0 and 4), the same order as in the shared-file table of `units/README.md`.
- On macOS `import airllm` now also imports `airllm_base` and the optional families. `transformers` is imported there already (`airllm_llama_mlx.py` line 16), and `torch` arrives transitively: line 17 imports `.utils` and line 14 imports `.persist`, and `utils.py` line 23 imports `torch`. So the added cost is `airllm_base` and the families' own modules. Measured on a Mac by DAM-10.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_package_exports.py::test_linux_exports_unchanged` asserts that `airllm` has `AirLLMBaseModel`, `AutoModel`, `split_and_save_layers`, `NotEnoughSpaceException`, `AirLLMLlama2`, `AirLLMChatGLM`, `AirLLMQWen`, `AirLLMQWen2`, `AirLLMBaichuan`, `AirLLMInternLM`, `AirLLMMistral`, `AirLLMMixtral`, `AirLLMKimiK3`, `AirLLMQwen3_5`, `AirLLMQwen4Exp`, `AirLLMLoRA`, `AirLLMLoRAQwen4Exp`.
- [ ] `linux-local` `::test_export_function_fills_a_namespace` calls `export_torch_classes(ns, "airllm")` with an empty dict, with warnings turned into errors, and asserts: (a) the four core names are in `ns` (fails when they are left as function locals); (b) the 13 optional names are in `ns` and no warning was raised (fails when the loop uses `__name__`, because `airllm._exports.airllm_chatglm` does not exist and every optional import would warn); (c) the module `airllm._exports` has no attribute `AirLLMLlama2` and none of the other 12 optional names (fails when the loop writes to `globals()`).
- [ ] `linux-local` `::test_from_import_works` runs `from airllm import AutoModel, AirLLMBaseModel, split_and_save_layers, NotEnoughSpaceException` in a subprocess from `air_llm/` and asserts exit status 0.
- [ ] `linux-local` `::test_failing_optional_class_warns` patches `builtins.__import__` so that `airllm.airllm_chatglm` raises `ImportError`, and asserts one warning that names `AirLLMChatGLM`, no exception, and that `AirLLMBaseModel` is still exported.
- [ ] `linux-local` `::test_darwin_branch_imports_torch_classes` (`pytest.importorskip("mlx.core")`) runs a subprocess from `air_llm/` that, before anything else, sets `sys.platform = "darwin"` and replaces `platform.machine` with a function that returns `"arm64"` (so the guard of MXP-05 passes), then runs `import airllm` and prints `airllm.AirLLMBaseModel`, `airllm.AirLLMLlama2`, `airllm.AirLLMLoRA`, `airllm.AirLLMLlamaMlx` and `airllm.AutoModel`. It asserts exit status 0 and five class names. The package is imported once, in a fresh process, under the patched platform; nothing is re-imported in the test process. The same subprocess asserts that `airllm.persist.model_persister.model_persister` is still `None` (importing creates no persister) and that `airllm.auto_model.is_on_mac_os` is True (so `AutoModel`'s default branch is the MLX one).
- [ ] `linux-local` `::test_both_branches_call_the_export` (a text check: it proves the call is written in the darwin branch, not that the branch runs; the run is DAM-10 step 1) reads `airllm/__init__.py` as text and asserts `export_torch_classes(globals(), __name__)` occurs once between `if is_on_mac_os:` and `else:` and once after `else:`, and that the line `from .airllm_llama_mlx import AirLLMLlamaMlx` is still in the darwin branch.
- [ ] `linux-local` `T tests/test_bonsai_automodel.py tests/test_platform_guard.py` still pass.

## Files
- `air_llm/airllm/_exports.py` (new)
- `air_llm/airllm/__init__.py`
- `air_llm/tests/test_package_exports.py` (new)
- `air_llm/tests/test_qwen3_8_split.py`
- `air_llm/tests/test_qwen38_flash_next_split.py`

Added by Navigator decision on 2026-12-01 (one line each: the test also searches the text of _exports.py; assertions unchanged). See plans/DECISIONS.md, MTC-02.
