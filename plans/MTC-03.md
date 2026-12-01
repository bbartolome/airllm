---
id: MTC-03
title: "Torch base class requires the safetensors persister"
unit: units/MTC-03-base-class-requires-safetensors.md
module: mac-torch-compat
based_on: 8d8ea8c938a0686656b552ad53b1c7c03d38571b
status: planned
---

# MTC-03 — Plan: base class requires safetensors

This plan implements `units/MTC-03-base-class-requires-safetensors.md`. It changes two files: `air_llm/airllm/airllm_base.py` (one statement in `AirLLMBaseModel.__init__`, no import change) and `air_llm/tests/test_base_requires_safetensors.py` (new, three tests). No other file changes. Planned on `8d8ea8c` with a clean tree (`git status --short` empty when checked).

Summary: before the split, the torch base class calls `ModelPersister.require("safetensors")` (MTC-01). On Linux this changes nothing unless an MLX persister is already active in the process. On macOS the torch class no longer gets the MLX persister. When an MLX persister is active, the constructor raises MTC-01's `RuntimeError` before any split and before any shard download.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Fix, not reject, for the base-class part of F1: one `require` call in `AirLLMBaseModel.__init__`. Every subclass inherits it. | Unit, Decisions, first bullet; `modules/mac-torch-compat.md`, table row F1 |
| D2 | One persister per process, checked in both directions. This unit is the torch side. A mix raises the MTC-01 `RuntimeError`. | `plans/DECISIONS.md`, MTC-OP1 (line 49, reason line 50); module, "Cross-cutting decisions" |
| D3 | The call goes immediately before `find_or_create_local_splitted_path(` and after the compression checks, because the split persists through the global. | Unit, Decisions, third and fourth bullets; `utils.py` split uses the persister at lines 678, 696, 754, 834 (CHECKED) |
| D4 | The constructor calls `require("safetensors")`, never `get_model_persister()`. | Unit AC 3; `plans/MTC-01.md` D7 |
| D5 | macOS-only behaviour is tested through a mock of `persister_kind_for`, not by re-importing the package under a patched platform. | Module, "Cross-cutting decisions" (test rule); unit AC 3 |
| D6 | The macOS default stays MLX. Nothing here changes `AutoModel`, the `device` default or the exports. | Module, "Chosen behaviour" and "Cross-cutting decisions"; `plans/DECISIONS.md` OP6 (line 41, line 87) |
| D7 | No change to `persist/model_persister.py`, `utils.py`, `conftest.py` or any `bonsai_mlx` file. | Module, "Cross-cutting decisions" (line 69); `units/README.md`, shared-file table (rows for `airllm_base.py`, and line 183) |
| D8 | The new test imports the top-level package `airllm`, as the unit's AC names do (`airllm.airllm_base`, `airllm.persist.model_persister`) and as `tests/test_kimi_k3_split.py` and `tests/test_default_device.py` do. The two module trees, `airllm` and `air_llm.airllm`, each have their own global (`plans/MTC-01.md`, "Test trees"); this plan fixes the choice for this unit. | Unit ACs; planner's choice (see 6.2 for MTC-09) |
| D9 | The check is `linux-local`. The Apple-side check of this route is DAM-09 step 4 (a); nothing here is verified on a Mac. | Unit ACs (`linux-local`); `units/DAM-09-torch-mps-route.md`, step 4 |
| D10 | The passed-test baseline for AC 5 is measured by the implementer at the start, not copied from the unit (see open point O2). | Planner's choice |

## 2. Facts checked and assumptions

### 2.1 Checked (at `8d8ea8c`, read or grepped in this planning round)

- **C1** `air_llm/airllm/airllm_base.py`: line 21 `from .persist import ModelPersister` (no import to add). Constructor (`__init__`) starts at line 84 with `device=None`. Line 138 to 140: the `bitsandbytes` `ImportError`. Line 146: `restore_relocated_transformers_symbols()`. Line 148: `self.set_layer_names_dict()`. Line 150: `self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(`. Line 158: `self.running_device = device if device is not None else default_device()`. Line 167: `AutoConfig.from_pretrained`. Line 217: `self.set_layers_from_layer_names()`. Line 221 to 222: `if install_hooks: self._install_streaming_hooks()`.
- **C2** Lines 84 to 149 of `__init__` do not read or write the persister. Nothing before line 150 touches disk or network (profiler, compression check, relocated-symbol re-export, layer-name dict). So a constructor call on `"x"` reaches line 150 offline.
- **C3** Every use of the persister global in `air_llm/airllm/`: `utils.py` lines 470, 678, 696, 754, 834 (the split and load paths); `airllm_base.py` line 806 (name test); `airllm_llama_mlx.py` lines 275, 320, 347, 367, 416, 437, 453 (`ModelPersister.get_model_persister()`, matching `plans/DECISIONS.md` line 50). No call precedes line 150 in `AirLLMBaseModel.__init__`.
- **C4** `air_llm/airllm/persist/model_persister.py` as merged by MTC-01 (commit `549a74e`): module function `persister_kind_for(platform)`; `ModelPersister.get_model_persister()` calls it by module-global name at call time; `ModelPersister.require(kind)` raises `ValueError` for a kind other than `"mlx"` or `"safetensors"`, creates the persister when the global is `None`, returns it when the kind matches, and raises `RuntimeError` (text: "This process already uses the {active} persister, and one process can use one backend only, ... Start a new process to use the {kind} backend.") when the kind differs. An unknown class of persister raises `RuntimeError` through `_kind_of`.
- **C5** `air_llm/airllm/utils.py` `default_device()` at lines 88 to 101; `find_or_create_local_splitted_path` at line 854; `split_and_save_layers` at line 583.
- **C6** Subclasses of `AirLLMBaseModel` (grep over `air_llm/airllm`, all 13 classes): `AirLLMBaichuan`, `AirLLMInternLM`, `AirLLMChatGLM`, `AirLLMQWen`, `AirLLMLlama2` (`airllm.py`), `AirLLMMistral`, `AirLLMMixtral`, `AirLLMQWen2` define `__init__(self, *args, **kwargs)` and call `super(Cls, self).__init__`. `AirLLMQwen4Exp`, `AirLLMKimiK3`, `AirLLMQwen3_5` define no `__init__`. `AirLLMLoRA` and `AirLLMLoRAQwen4Exp` (`airllm_lora.py`) call `super().__init__(` as the first statement of their body (lines 110 and 418). `AirLLMLlamaMlx` and the Bonsai class are not subclasses.
- **C7** Line 777 (`self._setup_expert_streaming()`) is inside `_install_streaming_hooks` (def at line 757), which `__init__` calls at line 222. It runs after the new `require` line, so the name test at line 806 sees the safetensors persister on macOS. (`plans/MTC-01.md`, A-4 says "inside `__init__`"; that is loose wording, the conclusion holds.)
- **C8** Existing Linux tests that could reach the base-class constructor: none constructs one. `tests/test_default_device.py` and `tests/test_expert_streaming_compression.py` use `AirLLMBaseModel.__new__` (no `__init__`). Constructions of `AirLLMLlamaMlx` are in the MLX tests only. `tests/test_bonsai_automodel.py` replaces the module class with stubs (`_use_stub_module`). `tests/test_automodel.py` (deselected by AC 5 and AC 6) is the test that builds real torch classes through `AutoModel`; `tests/test_bonsai_demo.py` and `tests/test_bonsai_automodel.py` reach the Bonsai class (no persister) or stubs.
- **C9** Test-global handling: `tests/mlx_llama_fixtures.py` lines 84 to 89 (`use_mlx_persister`) use `monkeypatch`, so the MLX global is restored after each test. `tests/test_kimi_k3_split.py` line 35, `tests/test_qwen3_8_split.py` line 31 and `tests/test_qwen38_flash_next_split.py` line 31 assign a `SafetensorModelPersister` to the global at import time, not through `monkeypatch`. `tests/test_split_single_file.py` line 31 uses `monkeypatch`.
- **C10** `tests/conftest.py`: `collect_ignore` is empty on Linux (`modules_to_ignore` returns `[]` unless the platform is `darwin` and mlx is missing). On darwin without mlx, every test module that imports `airllm` (top-level or relative) is ignored. The new file is therefore not collected there; that is fine for `linux-local`.
- **C11** `air_llm/__init__.py` and `air_llm/tests/__init__.py` exist (both empty). The test commands run from `air_llm/` (`units/README.md` lines 84 to 101), so `airllm` is importable as a top-level package.
- **C12** Test venv `$HOME/.venvs/airllm-bonsai` exists. A read-only `find_spec` probe in that venv found `torch`, `mlx.core`, `accelerate`, `transformers`, `safetensors` and `pytest`. Nothing was installed.
- **C13** `plans/DECISIONS.md` lines 41, 49, 50, 87 and `units/README.md` lines 172 to 185 say what is recorded in 1; the module's table row F1 and open points MTC-OP1 to MTC-OP3 are as quoted. `units/MTC-03-*.md` has no revision note (grep for "revis", "changed" and "note" finds none).
- **C14** Files of other units that name `airllm_base.py`, checked by grep of `units/*.md` and `plans/*.md`: `units/MTC-04-compression-guard.md` changes it; `units/MTC-02-*.md`, `units/MTC-06-*.md` and `units/DAM-09-*.md` mention it without changing it (`units/DAM-10-*.md` does not); `plans/LMX-02.md` and `plans/LMX-08.md` (both draft or in review) list no shared file with this unit (LMX-08 changes only `utils.py`). No other draft or planned plan changes `airllm_base.py`.
- **C15** The unit's `airllm_base.py` line numbers (84, 138 to 140, 150, 158, 167) are current. Its `utils.py` numbers (664 to 816) are stale: LMX-07 moved them. The persister calls in the split are now at 678, 696, 754 and 834.
- **C16** (Reviser, at `46db0f3`.) Offline reachability, read-only run in the venv without writing a file: with `airllm.airllm_base.find_or_create_local_splitted_path` patched to raise a marker and the global set to `None`, `AirLLMBaseModel("x")` raises the marker and leaves the global `None` (the red state of test 1 in step 3). `airllm.persist.mlx_model_persister.MlxModelPersister` imports in the venv. `airllm/persist/__init__.py` only does `from .model_persister import ModelPersister`, so `from airllm.persist import model_persister` gives the submodule.

### 2.2 Assumed (not verified in this round)

- **A1** The baseline counts in AC 5 (60 passed, 3 skipped, 0 failed) are not current: many units merged after them. The planner did not run the suite; the implementer measures the baseline (step 2 of section 4).
- **A2** The three new tests run under the venv's `mlx[cpu]` (C12 shows `mlx.core` importable; not run here).
- **A3** `pytest` run from `air_llm/` with `python -m pytest` puts the package on `sys.path` (stated in `units/README.md` line 84; not run here).
- **A4** Apple-side behaviour (MPS, real shards on a Mac, the `RuntimeError` reaching the user through `AutoModel`) is not verified. It is DAM-09's job.

## 3. Files to change

### 3.1 `air_llm/airllm/airllm_base.py` (edit, one statement)

In `AirLLMBaseModel.__init__`, after `self.set_layer_names_dict()` and before the statement `self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(` (line 150 at `8d8ea8c`), insert:

```python
        # One backend per process (MTC-OP1): this class splits and loads through the safetensors persister.
        ModelPersister.require("safetensors")

```

Anchor by text, not by line number, because MTC-04 edits the same method (section 6.1). No other edit in this file. The import at line 21 already exists.

### 3.2 `air_llm/tests/test_base_requires_safetensors.py` (new)

Three tests, named as the unit's ACs. The file uses `monkeypatch` for every global, so each test restores the global at teardown (C9). Skeleton:

```python
import pytest

from airllm import airllm_base
from airllm.persist import model_persister as persist_module
from airllm.persist.safetensor_model_persister import SafetensorModelPersister


class _Split(Exception):
    """Raised by the patched split, so the constructor stops right after the persister check."""


def _raise_split(*args, **kwargs):
    raise _Split()


def _fail_split(*args, **kwargs):
    pytest.fail("the split ran before the persister was checked")


def test_constructor_requires_safetensors(monkeypatch):
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _raise_split)
    with pytest.raises(_Split):
        airllm_base.AirLLMBaseModel("x")
    assert isinstance(persist_module.model_persister, SafetensorModelPersister)


def test_conflict_raises_before_split(monkeypatch):
    pytest.importorskip("mlx.core")
    from airllm.persist.mlx_model_persister import MlxModelPersister

    monkeypatch.setattr(persist_module, "model_persister", MlxModelPersister())
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _fail_split)
    with pytest.raises(RuntimeError):
        airllm_base.AirLLMBaseModel("x")


def test_constructor_does_not_use_the_platform_default(monkeypatch):
    pytest.importorskip("mlx.core")
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(persist_module, "persister_kind_for", lambda platform: "mlx")
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _raise_split)
    with pytest.raises(_Split):
        airllm_base.AirLLMBaseModel("x")
    assert isinstance(persist_module.model_persister, SafetensorModelPersister)
```

Notes: `monkeypatch.setattr` on `persister_kind_for` fails loudly if MTC-01's function is missing, which is wanted. The `RuntimeError` text is not asserted here (AC 2 asks for the type only); MTC-01's test covers the text.

## 4. Procedure

Run the tests from `air_llm/`. Define `T` as `cd /Users/bbartolome/workspace/airllm/air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider`, with `VENV=${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}` (`units/README.md` lines 84 to 101).

1. Pre-check: `git status --short` must be empty for the two files of this plan. Grep `find_or_create_local_splitted_path(` in `airllm_base.py`: exactly one call, inside `__init__`. If MTC-04 has merged, line numbers have moved; use the text anchors of 3.1.
2. Baseline, before any edit: run `T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` in the environment, and `T tests/test_default_device.py tests/test_expert_streaming_compression.py`. Record passed, skipped and failed counts (open point O2).
3. Write the test file (3.2). Run `T tests/test_base_requires_safetensors.py`. Expected red: test 1 fails at the final `assert` (the global is still `None`), test 2 fails with `Failed` from `_fail_split`, test 3 fails at the final `assert`. Record the output.
4. Insert the statement (3.1). Run the same file. Expected green: three passed (or three skipped if mlx is absent; in the venv mlx is present, so three passed).
5. Mutation check, one at a time, restoring the line after each:
   - (a) move the `require` line below the `find_or_create_local_splitted_path(` statement: all three tests fail (the patched split runs first: tests 1 and 3 leave the global `None`, test 2 hits `_fail_split`).
   - (b) replace it with `ModelPersister.get_model_persister()`: tests 2 and 3 fail (test 2: the active MLX persister is returned without error, then `_fail_split` runs; test 3: the patched kind `"mlx"` makes an MLX persister); test 1 still passes on Linux.
   - (c) replace it with `ModelPersister.require("mlx")`: all three tests fail (tests 1 and 3: the global becomes an `MlxModelPersister`; test 2: the MLX persister is accepted and `_fail_split` runs).
   - (d) delete the line: all three tests fail (same outcomes as step 3).
6. Run `T tests/test_default_device.py tests/test_expert_streaming_compression.py` (AC 4). Expected: pass.
7. Run the full AC 5 command. Expected: 0 failed; passed count equal to the baseline plus 3 (the new tests); skipped count unchanged. Also check the AC's own bound: the passed count is at least 60 (the unit's baseline; it may only grow).
8. Check the diff: `git status --short` lists exactly `air_llm/airllm/airllm_base.py` (modified) and `air_llm/tests/test_base_requires_safetensors.py` (new). `git diff` shows one added comment line, one added statement, one blank line. Do not commit (the orchestrator commits).

## 5. Test for each acceptance criterion

| AC | Check (all `linux-local`) | Test | What it catches |
|---|---|---|---|
| AC 1 | `T tests/test_base_requires_safetensors.py::test_constructor_requires_safetensors` | `test_constructor_requires_safetensors` | No `require`; `require` after the split; `require("mlx")` |
| AC 2 | `T tests/test_base_requires_safetensors.py::test_conflict_raises_before_split` | `test_conflict_raises_before_split` | No `require`; a split that runs before the check |
| AC 3 | `T tests/test_base_requires_safetensors.py::test_constructor_does_not_use_the_platform_default` | `test_constructor_does_not_use_the_platform_default` | `get_model_persister()` instead of `require` (mutation b) |
| AC 4 | `T tests/test_default_device.py tests/test_expert_streaming_compression.py` | existing files, no new test | a changed device default or an expert-streaming regression |
| AC 5 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` | the suite, no new test | any new failure elsewhere |

ACs 4 and 5 have no new test; the command is the check. The macOS branch is covered by AC 3: the patched `persister_kind_for` returns the darwin kind on Linux. No Mac run is part of this unit.

## 6. Agreement with other units, and merge order

### 6.1 MTC-04 (`airllm_base.py`, blocked by MTC-03)

MTC-04 adds, in the same file, a module-level function `check_compression_supported(compression, cuda_available)` and one call in `__init__`: `check_compression_supported(compression, torch.cuda.is_available())`, placed before the `bitsandbytes` check (line 138 at `8d8ea8c`). Its guard returns at once for `compression is None`.

Both orders are correct:
- MTC-03 first (the order the unit chain gives): the guard lands above the `bitsandbytes` check, and the `require` stays directly above the split. No shared anchor.
- MTC-04 first: the same placement results, since the guard is above the `require` line in both orders. The `require` line is still directly above the split.
- This unit's tests use `compression` unset, so they pass with or without MTC-04. MTC-04's guard raises before the persister is created, so a `compression="4bit"` constructor without CUDA fails with `ValueError` before any shard download in both orders (DAM-10 step 2 relies on this).
- MTC-04's AC 5 runs this unit's test file, which exists only after MTC-03. The `blocked_by` entry of MTC-04 encodes that; no change is needed.
- After this unit, every `AirLLMBaseModel` construction calls `require("safetensors")` before the split. MTC-04's `test_constructor_passes_with_cuda` expects the marker from the patched split, so its planner must set the persister global to `None` (or a `SafetensorModelPersister`) with `monkeypatch` first, as the tests here do; otherwise an MLX persister left in the global by another test would give `RuntimeError` instead of the marker. Noted for the MTC-04 planner; no unit change is needed.

### 6.2 MTC-09 (`airllm_llama_mlx.py`, blocked by LMX-06 and MTC-01)

MTC-09's AC 2, `test_mlx_first_then_torch_raises`, expects `AirLLMBaseModel("x")` to raise `RuntimeError` after an MLX Llama model has created the MLX persister. That behaviour is this unit's. Without MTC-03, `AirLLMBaseModel("x")` does not read the persister before its split, so AC 2 fails at its last assertion. This unit is correct in either order: its tests do not use MTC-09. The order is now a blocker: commit `00f07eb` added MTC-03 to MTC-09's `blocked_by` and MTC-09 to this unit's `unblocks` (O1, resolved). MTC-09 stays in wave 6 (MTC-03 is in wave 1), so the waves and `parallel_with` lists do not change. `modules/mac-torch-compat.md` (dependency graph, "MTC-09 ... (needs 01; ...)") does not show the new edge; module files are not changed by revisers, so this is noted for the orchestrator. The planner of MTC-09 should use the top-level `airllm` tree too, as D8 says.

### 6.3 MTC-05 (`auto_model.py`, blocked by BMX-16, MTC-02, MTC-03)

No change needed. With this unit, `AutoModel.from_pretrained(..., backend="torch")` on macOS reaches a torch class that asks for the safetensors persister. MTC-05's tests use stubs.

### 6.4 MTC-06 (`airllm_lora.py`)

Both LoRA classes call `super().__init__` as their first statement (C6), so they inherit the `require`. MTC-06 changes only the default `device` value. No conflict.

### 6.5 MTC-02, MTC-07, MTC-08

MTC-02 (`airllm/__init__.py`, `airllm/_exports.py`) and MTC-07 (`inference_example.py`) do not touch the base class. MTC-08 (README) may quote MTC-01's `RuntimeError` text; it needs nothing from this unit beyond the behaviour.

### 6.6 DAM-09 and DAM-10 (deferred Mac checks)

- DAM-09 step 2 expects `.safetensors` shards and `model.device` `mps`. This unit makes the shards safetensors on macOS; the device comes from `default_device()` (unchanged).
- DAM-09 step 4 (a) expects the MTC-01 `RuntimeError` before any shard download of the second model. The `require` placed directly above the split gives that.
- DAM-09 step 4 (b) is MTC-09's. DAM-10 step 2 is MTC-04's.
- Expected side effect on macOS: after `require("safetensors")` the expert-streaming name test (C7) sees the safetensors persister, so expert streaming can engage for torch classes on a Mac. DAM-09 should record it if it occurs.

### 6.7 Units that share no file with this unit

`utils.py` (LMX-07 done, LMX-08 in review on its branch) is not changed here; the unit's stale line numbers are replaced by the current ones (C15). The units in `parallel_with` of MTC-03 (LMX-01, LMX-02, LMX-08, BMX-02, BMX-23, MXP-06, MXP-07) change none of `airllm_base.py` (C14).

## 7. Open points

- **O1 (MTC-09 `blocked_by`): RESOLVED by the reviser.** MTC-09's AC 2 needs MTC-03's torch-side check (6.2). Commit `00f07eb` (`docs(MTC-03,MTC-09): block MTC-09 on MTC-03`) adds MTC-03 to `blocked_by` of `units/MTC-09-*.md` and MTC-09 to `unblocks` of `units/MTC-03-*.md`. No cycle (MTC-03 is blocked by MTC-01 only). MTC-09 was not in the pipeline (no plan, no branch). Left for the orchestrator: the module file's dependency graph does not show the edge.
- **O2 (baseline numbers in AC 5).** The unit's "60 passed, 3 skipped" predates the MXP, LMX, BMX and MTC-01 merges; `units/README.md` line 103 gives another set of numbers for an earlier point. The plan fixes no number: the implementer records the count at step 2 and requires 0 failed and a passed count that is the baseline plus the three new tests. The orchestrator may update the unit's numbers.
- **O3 (stale `utils.py` line numbers in the unit).** The unit's 664 to 816 do not match the current file (C15); its 88 to 101 for `default_device()` are current (C5). No effect on this code; the plan uses current lines and text anchors.
- **O4 (darwin without mlx).** `conftest.py` ignores this file there (C10). No action for `linux-local`; a Mac run is DAM-09's.

## 8. Not changed by this plan

`persist/model_persister.py`, `utils.py`, `conftest.py`, `airllm_lora.py`, `auto_model.py`, `airllm/__init__.py`, `docs/apple-silicon-limitations.md`, `README.md`, `units/*`, `modules/*` and `plans/*` other than this file. The unit file and the module file are not edited by the planner. (The reviser's blocker change in commit `00f07eb`, O1, is a unit-file change outside this plan's code.)

## 9. Review parts

One part (small plan).

| Part | Steps | Tests and checks | Files |
|---|---|---|---|
| P1 | Section 4, steps 1 to 8 (with 3.1 and 3.2) | `test_constructor_requires_safetensors` (AC 1), `test_conflict_raises_before_split` (AC 2), `test_constructor_does_not_use_the_platform_default` (AC 3), the AC 4 command, the AC 5 command | `air_llm/airllm/airllm_base.py`, `air_llm/tests/test_base_requires_safetensors.py` |
