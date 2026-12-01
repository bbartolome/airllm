---
id: MTC-04
title: "Compression guard"
unit: units/MTC-04-compression-guard.md
module: mac-torch-compat
based_on: 46afada
status: planned
---

# MTC-04 — Plan: compression guard

This plan implements `units/MTC-04-compression-guard.md`. It changes two files: `air_llm/airllm/airllm_base.py` (one module-level function and one statement in `AirLLMBaseModel.__init__`) and `air_llm/tests/test_compression_guard.py` (new, four tests). No other file changes. Planned on `46afada` (HEAD); `git status --short` was empty when checked. The planner ran no test and installed nothing.

Summary: compression needs CUDA, because the quantizer calls `.cuda()` (`utils.py`). Without CUDA, the constructor now raises a `ValueError` that names CUDA, macOS and `compression=None`. The check runs before the `bitsandbytes` check and before the persister is set, so no shard is split or downloaded. On Linux without CUDA, the only visible change is the exception type for a case no existing test uses.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | F3 is rejected with a clear error. Compression is not ported to a CUDA-free quantizer. | Unit, Decisions, first bullet; `modules/mac-torch-compat.md` table row F3; `plans/DECISIONS.md` line 51 (MTC-OP3) |
| D2 | The check is in `AirLLMBaseModel.__init__`, not in `utils.py`. `utils.py` is not changed. | Unit, Decisions, second bullet; `airllm_lora.py` lines 110 and 117 and 418 and 425 pass `compression` to `super().__init__` (C6) |
| D3 | The check runs before the `bitsandbytes` check (line 138 at HEAD), so a Mac user is not sent to install a package that cannot work. | Unit, Decisions, third bullet |
| D4 | `check_compression_supported(compression, cuda_available: bool) -> None` is a module-level pure function. The constructor passes `torch.cuda.is_available()`. The constructor tests patch `torch.cuda.is_available`. | Unit, Scope and Decisions, fourth bullet; `modules/mac-torch-compat.md` "Cross-cutting decisions" (test rule) |
| D5 | The guard is placed above the `ModelPersister.require("safetensors")` statement that MTC-03 added. It therefore raises before the persister is created and before any download. `plans/MTC-03.md` 6.1 and DAM-10 step 2 rely on this. The order follows from the unit: the unit puts the call before the `bitsandbytes` check, and that check is above the `require` line (C1). | `plans/MTC-03.md` 6.1; `units/DAM-10-mac-torch-exports-lora-example.md` step 2; `airllm_base.py` line 151 (C1) |
| D6 | The guard returns at once for `compression is None` and does not validate other values. Any other value counts as compression, as line 138 already does (`is not None`). | Unit, Scope; `airllm_base.py` line 138 (C1) |
| D7 | The error text is fixed here (section 3.1). DAM-10 records it and MTC-08 paraphrases it. | Unit, Scope (text rule); `units/DAM-10-*.md` step 2; `units/MTC-08-*.md` Scope |
| D8 | The tests import the top-level `airllm` tree, as the unit's AC names do (`airllm.airllm_base.bitsandbytes_installed`) and as MTC-03's test does. | Unit ACs; `plans/MTC-03.md` D8 |
| D9 | Four test functions. The cases are loops inside the tests, so that the test count is the four names of the unit's ACs. | Unit ACs; planner's choice |
| D10 | The baseline for AC 6 is measured by the implementer, not copied from the unit. | Planner's choice; `plans/MTC-03.md` D10 |
| D11 | The constructor tests set the persister global to `None` with `monkeypatch`. This makes them independent of an MLX persister left by another test (`plans/MTC-03.md` 6.1). Test 3 also asserts that the global is still `None` after the `ValueError`, which checks D5. | `plans/MTC-03.md` 6.1; the assertion is the planner's addition |
| D12 | No change to `utils.py`, `persist/`, `airllm_lora.py`, `auto_model.py`, `README.md` or any `bonsai_mlx` file. | Unit, Out of scope and Files; `modules/mac-torch-compat.md` "Cross-cutting decisions" |

## 2. Facts checked and assumed

### 2.1 Checked (HEAD `46afada`)

- **C1** `air_llm/airllm/airllm_base.py`: line 21 `from .persist import ModelPersister`; lines 23 to 29 the `bitsandbytes` try block that sets `bitsandbytes_installed`; line 58 `class AirLLMBaseModel:`; line 84 `__init__`; line 131 `self.profiler = LayeredProfiler()`; line 137 blank; line 138 `if compression is not None and not bitsandbytes_installed:`; lines 139 to 140 its `ImportError`; line 142 `self.compression = compression`; line 148 `self.set_layer_names_dict()`; line 150 the MTC-03 comment; line 151 `ModelPersister.require("safetensors")`; line 153 `self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(`; line 161 `default_device()`.
- **C2** Git: commit `4aa047d` (MTC-03, merged) changed `airllm_base.py` (+3 lines) and added `tests/test_base_requires_safetensors.py` (45 lines). MTC-04 is not started: `grep` over `*.py` and `*.md` finds no `check_compression_supported` symbol, no `tests/test_compression_guard.py`, and no `plans/MTC-04.md` before this one (only the unit, the module and the MTC-03 plan name the function).
- **C3** The unit file has no revision note. Its history is three docs commits (`26ba761`, `0dc4a50`, `a2a4339`). `plans/DECISIONS.md` has no entry that records a change of the MTC-04 unit (the MTC-04 name appears only in the OP6 and MTC-OP3 text and in the MTC-08 and MTC-03 notes).
- **C4** `air_llm/airllm/utils.py`: `uncompress_layer_state_dict` starts at line 104; its CUDA lines 118, 120 and 134 to 136 match the unit. `compress_layer_state_dict` starts at line 519; its `.cuda()` calls are at lines 527 and 537. The unit's Why cites lines 513 and 523 for them. Those numbers are stale by 14 lines (LMX-07 moved them, as with the MTC-03 numbers).
- **C5** `air_llm/airllm/profiler.py` line 20 is the only CUDA call in the profiler. It runs inside `add_profiling_time` and only when `print_memory` is set. The constructor creates `LayeredProfiler()` with the default `print_memory=False` (`airllm_base.py` line 131). So a patched `torch.cuda.is_available` that returns True reaches no CUDA call before the split.
- **C6** Subclasses: the family classes forward `*args, **kwargs` to `super().__init__` (MTC-03 plan C6). `AirLLMLoRA.__init__` (`airllm_lora.py` def line 90, `compression=None` line 98, `super().__init__(` line 110, `compression=compression` line 117) and `AirLLMLoRAQwen4Exp` (def line 397, `compression` line 405, `super().__init__(` line 418, `compression=compression` line 425) pass `compression` on. So every torch route to compression reaches the guard. The Bonsai class and `AirLLMLlamaMlx` are not subclasses (MTC-03 C6).
- **C7** Existing tests near compression: `tests/test_expert_streaming_compression.py` builds its objects with `AirLLMBaseModel.__new__` (`_make_obj`, lines 56 to 66), so no `__init__` runs. `tests/test_compression.py` is CUDA-skipped (`skipUnless(torch.cuda.is_available())`, lines 18 and 46) and is deselected by AC 6. `tests/test_bonsai_model_init.py` lines 53 to 57 and `tests/test_bonsai_automodel.py` lines 90 to 91 test the Bonsai class's own compression error; they do not reach `AirLLMBaseModel`. No test expects an `ImportError` for compression on the base class (grep of `tests/` for `ImportError` and `bitsandbytes`). The `check_space` tests pass `compression` to `check_space`, not to a class.
- **C8** `tests/test_conftest_guards.py`: `test_ignore_list_matches_repo` checks that `TEN_IGNORED` is a subset of the ignored list, so the new file does not change it. `tests/conftest.py` ignores any test that imports `airllm` on darwin without mlx (MTC-03 C10).
- **C9** `units/README.md`: wave 2 (line 149) holds MTC-04, and its `parallel_with` is the rest of that wave (BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12, LMX-03). The shared-file row for `airllm_base.py` (line 174) reads "MTC-03, then MTC-04 ... a chain". `plans/QUEUE.md` line 51: MTC-04 "Blocked by MTC-03".
- **C10** Downstream and parallel units that name compression or `airllm_base.py`:
  - `units/DAM-10-mac-torch-exports-lora-example.md`: blocked by MTC-04. Step 2, `AutoModel.from_pretrained(<small repo>, backend="torch", compression="4bit")`, expects the `ValueError` "before any shard download".
  - `units/MTC-08-readme-torch-backend.md`: blocked by MTC-04. Its README item says `compression` needs an NVIDIA GPU and raises an error on a Mac. Its AC greps the word `compression` only.
  - `units/MTC-05-automodel-torch-backend.md`: no compression logic. Its Decisions say `from_pretrained` passes `**kwargs` to the constructors (`auto_model.py` lines 74 and 79, per that unit; not re-checked here).
  - `plans/MTC-06.md` line 161: MTC-04's guard applies to the LoRA classes. MTC-06 changes only the `device` defaults of `airllm_lora.py`.
  - `plans/BMX-18.md` line 158: `airllm_base.py` (MTC-03, then MTC-04) is outside the closure of BMX-18.
  - `plans/MTC-02.md` lines 86 and 366 and `plans/MTC-07.md` line 47: they mention `airllm_base.py` and do not change it.
- **C11** `docs/apple-silicon-limitations.md` line 46 is row F3, the row this unit fixes. Its `utils.py` numbers are the stale 513 and 523 of C4. This unit does not change the doc.

### 2.2 Assumed (not run)

- **A1** `torch.cuda.is_available()` returns False on macOS without raising. The Mac path relies on this.
- **A2** `pytest.fail` (used in `_fail_split`) raises an exception that `pytest.raises(ValueError)` does not catch. This is pytest's documented behaviour; not run here.
- **A3** `restore_relocated_transformers_symbols()` and `set_layer_names_dict()` run on Linux without CUDA in the venv. MTC-03's tests take this path unchanged; not re-run here.
- **A4** The venv imports `airllm.airllm_base`, as MTC-03's test does.
- **A5** The baseline counts of AC 6. The unit's "60 passed, 3 skipped" is stale (O2).
- **A6** The macOS behaviour (the error text on a Mac, the DAM-10 step 2 result) is not verified. It is DAM-10's job.

## 3. Files to change

### 3.1 `air_llm/airllm/airllm_base.py` (edit, two insertions)

**Insertion A: the module-level function.** Anchor: the line `class AirLLMBaseModel:` (line 58 at HEAD). Insert the function above it, with two blank lines between the function and the class:

```python
def check_compression_supported(compression, cuda_available: bool) -> None:
    """Reject ``compression`` without CUDA: the quantizer calls ``.cuda()`` (``utils.py``)."""
    if compression is None or cuda_available:
        return
    raise ValueError(
        f"compression={compression!r} needs an NVIDIA GPU with CUDA. It is not available on "
        "macOS (MPS) or on CPU. Pass compression=None to load the model without compression."
    )
```

**Insertion B: the call in `__init__`.** Anchor: the line `if compression is not None and not bitsandbytes_installed:`. Insert one line above it, after the blank line that follows `self.hf_quantizer = None`:

```python
        check_compression_supported(compression, torch.cuda.is_available())
```

The order in `__init__` after both edits: `self.hf_quantizer = None`, blank, the new call, the `bitsandbytes` `if` and its `raise`, `self.compression = compression`, ..., `self.set_layer_names_dict()`, blank, the MTC-03 comment and `ModelPersister.require("safetensors")`, blank, `find_or_create_local_splitted_path(`.

No import is added: `torch` is imported at line 8 (C1).

### 3.2 `air_llm/tests/test_compression_guard.py` (new)

Four tests. The constructor tests call `airllm_base.check_compression_supported` through the module, so before the edit the file imports cleanly and each test fails on its own.

```python
import pytest
import torch

from airllm import airllm_base
from airllm.persist import model_persister as persist_module


class _Marker(Exception):
    """Raised by the patched split: the constructor got past the guard."""


def _raise_marker(*args, **kwargs):
    raise _Marker()


def _fail_split(*args, **kwargs):
    pytest.fail("the split ran although compression needs CUDA and CUDA is missing")


def test_no_cuda_raises():
    for compression in ("4bit", "8bit"):
        with pytest.raises(ValueError) as info:
            airllm_base.check_compression_supported(compression, False)
        for word in ("CUDA", "macOS", "compression=None"):
            assert word in str(info.value)


def test_none_and_cuda_pass():
    assert airllm_base.check_compression_supported(None, False) is None
    assert airllm_base.check_compression_supported("4bit", True) is None


def test_constructor_rejects_before_split(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _fail_split)
    for installed in (True, False):
        monkeypatch.setattr(airllm_base, "bitsandbytes_installed", installed)
        with pytest.raises(ValueError, match="CUDA"):
            airllm_base.AirLLMBaseModel("x", compression="4bit")
        # The guard runs before require("safetensors"), so no persister is created.
        assert persist_module.model_persister is None


def test_constructor_passes_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(airllm_base, "bitsandbytes_installed", True)
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(airllm_base, "find_or_create_local_splitted_path", _raise_marker)
    with pytest.raises(_Marker):
        airllm_base.AirLLMBaseModel("x", compression="4bit")
```

Notes:
- Before the edit, `test_constructor_rejects_before_split` fails: with `installed=True` the split runs (`_fail_split`); with `installed=False` the `ImportError` is raised.
- `test_constructor_passes_with_cuda` passes before the edit, because no guard is needed when CUDA is present. It guards against a guard that is too strict. This is expected and is not a red test.
- The `None` global matters because after MTC-03 the constructor calls `require("safetensors")`. An MLX persister left by another test would raise MTC-01's `RuntimeError` before the marker (`plans/MTC-03.md` 6.1).

## 4. Procedure

`T` is `cd /Users/bbartolome/workspace/airllm/air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider`, with `VENV=${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}` (`units/README.md` lines 84 to 101).

0. **Pre-check.** `git status --short -- air_llm/airllm/airllm_base.py air_llm/tests/test_compression_guard.py` is empty (other agents share the tree; other paths, such as `plans/`, may show changes and are not this plan's concern). Each anchor of section 3.1 occurs once in `airllm_base.py`: `class AirLLMBaseModel:`, `if compression is not None and not bitsandbytes_installed:`, and `ModelPersister.require("safetensors")`. If an anchor is missing, stop and report; MTC-03 must already be merged.
1. **Baseline, before any edit.** `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py`. Record passed (N0), skipped (S0) and failed. Expect 0 failed.
2. **Red.** Write `tests/test_compression_guard.py` (3.2). Run `T tests/test_compression_guard.py`. Expected: `test_no_cuda_raises` and `test_none_and_cuda_pass` fail with `AttributeError` (no `check_compression_supported` yet); `test_constructor_rejects_before_split` fails (`Failed` from `_fail_split` for `installed=True`); `test_constructor_passes_with_cuda` passes (3.2). Record the output.
3. **Green.** Insert A and B (3.1). Run the same file. Expected: four passed.
4. **Mutation checks.** One at a time, restore after each, run `T tests/test_compression_guard.py`:
   - (a) delete insertion B: test 3 fails.
   - (b) put B below the `bitsandbytes` `if` (before `self.compression = compression`): test 3 fails in the `installed=False` pass (`ImportError`).
   - (c) put B below `ModelPersister.require("safetensors")`: test 3 fails at the `is None` assertion, although the `ValueError` is raised.
   - (d) in A, return for `compression is None` only (ignore `cuda_available`): tests 2 and 4 fail.
   - (e) in A, return when `cuda_available` is True only (ignore `compression`): test 2 fails for `(None, False)`.
   - (f) pass `True` instead of `torch.cuda.is_available()` in B: test 3 fails.
   - (g) remove `macOS` from the message: test 1 fails.
5. **Neighbour files (AC 5).** `T tests/test_base_requires_safetensors.py tests/test_expert_streaming_compression.py`. Expected: passed, no failure.
6. **Full suite (AC 6).** `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py`. Expected: 0 failed; passed = N0 + 4; skipped = S0.
7. **Tree.** `git status --short -- air_llm` lists exactly `air_llm/airllm/airllm_base.py` (modified) and `air_llm/tests/test_compression_guard.py` (new). `git diff` shows one added function (about ten lines with its blank lines) and one added call line, and nothing else. No commit: the orchestrator commits.

## 5. One test for each acceptance criterion

All `linux-local`, run with T.

| AC | Check | Test | What it catches |
|---|---|---|---|
| AC 1 | `T tests/test_compression_guard.py::test_no_cuda_raises` | `test_no_cuda_raises` | No function; wrong message (g) |
| AC 2 | `T tests/test_compression_guard.py::test_none_and_cuda_pass` | `test_none_and_cuda_pass` | Raises for `(None, False)` (e); raises with CUDA (d) |
| AC 3 | `T tests/test_compression_guard.py::test_constructor_rejects_before_split` | `test_constructor_rejects_before_split` | No call (a); call after the `bitsandbytes` check (b); call after `require` (c); constructor passes `True` (f) |
| AC 4 | `T tests/test_compression_guard.py::test_constructor_passes_with_cuda` | `test_constructor_passes_with_cuda` | A guard that raises whenever compression is set |
| AC 5 | `T tests/test_base_requires_safetensors.py tests/test_expert_streaming_compression.py` | existing files, no new test | regression of MTC-03 or of expert streaming |
| AC 6 | the full command of step 6 | the suite, no new test | any other failure; passed count must be N0 + 4 |

## 6. Agreement with other units, and merge order

### 6.1 MTC-03 (`airllm_base.py`, merged at `4aa047d`)

MTC-03 added three lines in `__init__`: the comment at line 150, `ModelPersister.require("safetensors")` at line 151 and a blank line, directly above `find_or_create_local_splitted_path(` (C1). This plan's edits are anchored by text, do not touch those lines, and sit above the `bitsandbytes` check at line 138, which is above the MTC-03 lines.

Both orders are correct, because the two changes do not depend on each other:
- **MTC-03 first** (the actual order; `blocked_by` requires it): the call B lands above the `bitsandbytes` `if`, the function A is module-level, and `require` stays directly above the split.
- **MTC-04 first** (not possible under `blocked_by`; checked for the merge rule): the same placement results. MTC-03's lines, added later, sit between `set_layer_names_dict()` and the split, which B does not touch. MTC-04's test `test_constructor_passes_with_cuda` sets the persister global to `None`, so it passes with or without the `require` line.

MTC-03's tests leave `compression` unset, so the guard returns at once for them. MTC-03's file is not changed here and its tests are unaffected.

MTC-03 plan 6.1 asked for two things, both met here: the `monkeypatch` of the persister global in the CUDA-present constructor test (D11, section 3.2), and a guard that raises before the persister is created (D5, asserted in test 3).

### 6.2 Units that depend on this unit's behaviour

- **DAM-10** (blocked by MTC-04), step 2: `AutoModel.from_pretrained(<small repo>, backend="torch", compression="4bit")` on a Mac. The guard runs before `find_or_create_local_splitted_path`, so no shard is downloaded or written. DAM-10 records the text; this plan fixes it (D7).
- **MTC-08** (blocked by MTC-04): the README item "compression needs an NVIDIA GPU and raises an error on a Mac" matches the message. MTC-08's AC does not pin the text. No change.
- **MTC-05** (`auto_model.py`): the Mac `backend="torch"` path forwards `**kwargs`, so `compression` reaches the guard. MTC-05's tests use stubs and no `compression`. No change.
- **MTC-06** (`airllm_lora.py`, `plans/MTC-06.md` line 161): both LoRA classes pass `compression` to `super().__init__` (C6). MTC-06 changes only their `device` defaults. No shared file, no conflict.
- **MTC-09** and the MLX Llama class: not an `AirLLMBaseModel` subclass (C6). Its compression rule is LMX-06's (P14). No effect.
- **The Bonsai class** (BMX-13): its own compression error (`tests/test_bonsai_model_init.py` lines 53 to 57). No effect.

### 6.3 Other files

`plans/MTC-07.md` C-7 cites `airllm_base.py` lines 161, 162, 195, 935 and 936 as facts; MTC-07 does not edit the file, and this plan's insertions (about ten lines above the class, one in `__init__`) only shift those numbers, so MTC-07 stays correct in either merge order. `plans/MTC-02.md` imports `airllm_base` in a darwin-patched child; insertion A adds no import-time work, so that child is unaffected. No other draft or planned plan changes `airllm_base.py` (MTC-03 plan C14; re-checked for this plan: `plans/MTC-02.md` lines 86 and 366, `plans/MTC-07.md` line 47 and `plans/BMX-18.md` line 158 do not change it). `utils.py` (LMX-08, in review) is not changed here.

### 6.4 Test-suite interactions

`tests/test_conftest_guards.py` checks a subset (C8), so the new file does not affect it. On darwin without mlx, `conftest.py` ignores the new file, as it ignores `test_base_requires_safetensors.py` (O4).

## 7. Open points (decided by the planner)

- **O1. Stale line numbers in the unit.** The unit's Why cites `utils.py` lines 513 and 523 for the `.cuda()` calls of `compress_layer_state_dict`. They are now 527 and 537 (C4). Row F3 of `docs/apple-silicon-limitations.md` (line 46) has the same stale numbers. The planner does not change the unit; the orchestrator may correct it. No effect on the code.
- **O2. Baseline counts.** The unit's "60 passed, 3 skipped" predates the merges since. The implementer records N0 and S0 at step 1, and the target is N0 + 4 (D10). The orchestrator may update the unit's numbers.
- **O3. Values other than `None`.** The guard treats any non-`None` value as compression (D6). Unknown strings are not rejected here; the split reports them as before.
- **O4. darwin without mlx.** `conftest.py` ignores the new file there (C8). This is not a `linux-local` case; the Mac check is DAM-10 step 2.
- **O5. Unit README row.** `units/README.md` line 174 says "Two statements in `__init__`". MTC-04 also adds a module-level function. The row is still correct for the `__init__` statements; the orchestrator may reword it.
- **O6. The CUDA call runs on every construction**, even with `compression=None`. The unit states the call literally, so this plan keeps it. The cost is negligible (C5). A short-circuit `compression is not None and not ...` would also be correct; it was not chosen, so that mutation (f) stays meaningful.

## 7a. Reviser checks (HEAD `99ac3e1`)

- **R1** Re-read `airllm_base.py` as merged by MTC-03: the anchors of 3.1 (`class AirLLMBaseModel:`, the `bitsandbytes` `if`, `ModelPersister.require("safetensors")`) each occur once, in the order of C1. `persist/model_persister.py` has the module global `model_persister`, and `require` sets it only through `_new_persister`, so test 3's `is None` assertion holds exactly when the guard raises above `require` (mutation (c) is meaningful). In the MTC-04-first order the assertion also holds (no `require` line).
- **R2** Ran, outside the repository and without writing files, the body of `test_constructor_passes_with_cuda` with `torch.cuda.is_available` patched to True before `airllm` was imported (the worst case for import-time CUDA probes): the constructor reached the patched split (marker raised). This verifies A3, A4 and C5 for test 4.
- **R3** The mutations (a) to (g) were traced against the test code: each fails the test named in step 4 (in (b) the `installed=False` pass raises `ImportError`, which `pytest.raises(ValueError)` does not catch).
- **R4** No other draft or planned plan changes `airllm_base.py` or the new test file (searched `plans/*.md` with status draft, planned, review or implementation; see 6.3).

## 8. Not changed by this plan

`air_llm/airllm/utils.py`, `air_llm/airllm/persist/`, `airllm_lora.py`, `auto_model.py`, `airllm/__init__.py`, `tests/conftest.py`, `tests/test_base_requires_safetensors.py`, `docs/apple-silicon-limitations.md`, `README.md`, `units/*`, `modules/*`, and `plans/*` other than this file.

## 9. Review parts

One part (small plan).

| Part | Steps | Tests and checks | Files |
|---|---|---|---|
| P1 | Section 4, steps 0 to 7, with 3.1 and 3.2 | `test_no_cuda_raises` (AC 1), `test_none_and_cuda_pass` (AC 2), `test_constructor_rejects_before_split` (AC 3), `test_constructor_passes_with_cuda` (AC 4), the AC 5 command, the AC 6 command | `air_llm/airllm/airllm_base.py`, `air_llm/tests/test_compression_guard.py` |
