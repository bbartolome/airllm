---
id: MTC-06
title: "LoRA classes default device"
unit: units/MTC-06-lora-default-device.md
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
based_on: be56c64
status: planned
---

# MTC-06 — Plan: LoRA default device

This plan implements `units/MTC-06-lora-default-device.md`. It changes two files: `air_llm/airllm/airllm_lora.py` (an edit of two lines, one per class signature) and `air_llm/tests/test_lora_default_device.py` (new, two tests). No other file changes. The plan was written on `fa4de9f` and revised on `be56c64` (MTC-03's code, `4aa047d`, is on the branch; it adds three lines to `airllm_base.py`, so base line numbers below are those of `be56c64`). Other units commit in the same tree; the checks in section 4 are limited to this unit's paths.

Summary of the change: `AirLLMLoRA.__init__` and `AirLLMLoRAQwen4Exp.__init__` default `device` to `None` instead of `"cuda:0"`. The value is passed on unchanged to the base class, which already resolves `None` through `default_device()` (CUDA, then MPS, then CPU). The LoRA classes gain no device logic.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Both LoRA `__init__` signatures take `device=None`. Nothing else in the signatures changes. The unit's option is "fix"; there is one default per class. | Unit MTC-06, Decisions (first bullet); `modules/mac-torch-compat.md` "Chosen behaviour", row F9 ("Fix") |
| D2 | `None` is resolved by the base class, not by the LoRA classes. `AirLLMBaseModel.__init__` line 161 (line 158 before MTC-03) is `self.running_device = device if device is not None else default_device()`. `default_device()` (`airllm/utils.py` lines 88 to 101) returns `"cuda:0"`, then `"mps"`, then `"cpu"`. No device logic is added to `airllm_lora.py`. | Unit MTC-06, Why; CHECKED C-2 and C-3 |
| D3 | The LoRA classes keep passing `device=device` to `super().__init__` (lines 112 and 420). The value `None` flows through unchanged. | Unit MTC-06, Scope ("pass it to the base class"); CHECKED C-1 |
| D4 | An explicit device still wins, because the base class takes a non-`None` value unchanged. The test checks this once (section 5, test 2). | Unit MTC-06, Decisions ("an explicit `device="cuda:0"` still works"); base docstring `airllm_base.py` lines 93 to 95 |
| D5 | The edit is one line for one line in each place, so no line number in `airllm_lora.py` moves. The line numbers that other files cite stay correct: line 79 (DAM-10), lines 110 to 116 (MTC-04), lines 93 and 400 (`docs/apple-silicon-limitations.md` row F9), lines 112 and 420. | Planner, checked against C-1, `units/DAM-10-*.md` Decisions, `units/MTC-04-*.md` line 28, and the F9 row |
| D6 | Nothing else in `airllm_lora.py` changes: `_vram_gb` (lines 324 to 327, which already returns `0.0` without CUDA), the methods aliased onto the Qwen4Exp class (lines 459 to 473), and the imports. | Unit MTC-06, Out of scope; CHECKED C-1 |
| D7 | The new test imports from the top-level package `airllm` (run from `air_llm/`), as `tests/test_default_device.py`, `tests/test_streamed_lora.py` and `tests/test_lora_data.py` do. It does not use the `..airllm` form of `test_persister_require.py`. | Planner decision (O1). The import works in the linux-local venv (CHECKED C-5) |
| D8 | The recorder replaces `AirLLMBaseModel.__init__` with `monkeypatch`, so no weights, disk or network are touched, and the patch is undone after each test. | Unit MTC-06, AC 2; `modules/mac-torch-compat.md` "Cross-cutting decisions" (tests through arguments or `monkeypatch`) |
| D9 | Test ids are the names in the unit's acceptance criteria, as pytest functions. `test_defaults_are_none` checks both classes in a loop, with no `parametrize`, so the ids stay as written. | Planner (keeps the criteria ids literal); unit MTC-06, AC 1 and AC 2 |
| D10 | The unit file records no change. Its last commit is its creation (`26ba761`), and `plans/DECISIONS.md` has no MTC-06 entry. Nothing in the unit is reinterpreted. | CHECKED C-9 |
| D11 | Red before green: the new file is run before the edit, and both tests must fail on the current `"cuda:0"` default. | Planner (shows the tests exercise the change) |

## 2. Facts checked and assumed

### 2.1 Checked

Checked by reading the files, by `grep`, or by an import probe in the linux-local venv (`python -c` from `air_llm/`, `PYTHONDONTWRITEBYTECODE=1`; no pytest run, no file written).

- **C-1** `air_llm/airllm/airllm_lora.py`: line 79 `class AirLLMLoRA(AirLLMQwen3_5)`; line 93 `device="cuda:0",` (in the `AirLLMLoRA.__init__` signature); lines 110 to 116 the `super().__init__(` call with `device=device` at line 112; lines 324 to 327 `_vram_gb`; line 381 `class AirLLMLoRAQwen4Exp(AirLLMQwen4Exp)`; line 400 `device="cuda:0",` (second signature); lines 418 to 420 the `super().__init__(` call with `device=device` at line 420; lines 459 to 473 aliases of `AirLLMLoRA` methods. `grep` shows that the exact text `device="cuda:0"` occurs on lines 93 and 400 only, and that `torch.cuda` is used on lines 325 and 327 only. No code runs before `super().__init__` in either constructor (lines 110 and 418 are the first statements after the signatures).
- **C-2** `air_llm/airllm/airllm_base.py`: line 20 imports `default_device` from `utils`; line 84 `def __init__(self, model_local_path_or_repo_id, device=None, ...)`; line 161 resolves `None`; line 162 `self.device = torch.device(self.running_device)`. Line 151 is MTC-03's `ModelPersister.require("safetensors")` (merged at `4aa047d`) and line 153 the call to `find_or_create_local_splitted_path`. The MTC-06 unit's Why cites "lines 84 and 158"; 158 is now 161 (the unit's statement still holds; the number is stale by three lines, and the acceptance criteria do not cite it). (Reviser, at `be56c64`.)
- **C-3** `air_llm/airllm/utils.py`: `default_device()` at lines 88 to 101 (CUDA, then MPS when `torch.backends.mps.is_available()`, then `"cpu"`). `clean_memory()` at lines 78 to 85 calls `torch.cuda.empty_cache()` without a guard (line 85).
- **C-4** Method resolution, from the probe: `AirLLMLoRA.__mro__` is `AirLLMLoRA, AirLLMQwen3_5, AirLLMBaseModel, object`; `AirLLMLoRAQwen4Exp.__mro__` is `AirLLMLoRAQwen4Exp, AirLLMQwen4Exp, AirLLMBaseModel, object`. Of these classes, only `AirLLMLoRA`, `AirLLMLoRAQwen4Exp` and `AirLLMBaseModel` define `__init__`. So `super().__init__` in both LoRA classes reaches `AirLLMBaseModel.__init__`, and a patch of that attribute is seen at call time.
- **C-5** Probe in `$HOME/.venvs/airllm-bonsai` (Python from that venv, transformers 5.24.1, `torch.cuda.is_available()` False, `torch.backends.mps.is_available()` False): `from airllm.airllm_lora import AirLLMLoRA, AirLLMLoRAQwen4Exp` and `from airllm.airllm_base import AirLLMBaseModel` succeed. Current defaults: `device` is `'cuda:0'` for both classes. This is the red state that step 2 of section 4 must show.
- **C-6** Callers. No file under `air_llm/tests/` names `airllm_lora` or `AirLLMLoRA`. `air_llm/examples/train_qwen38_lora.py` (lines 62 to 63) and `air_llm/examples/train_qwen38_flash_next_lora.py` (line 81) pass `device=args.device`, whose argparse defaults are `"cuda:0"` (lines 32 and 45). `README.md` lines 421 to 425 build `AirLLMLoRAQwen4Exp` without a device. On a CUDA host all of them behave as before; on a Mac or CPU host the README call now works.
- **C-7** Existing tests of this area. `air_llm/tests/test_default_device.py` (added by commit `5667691`) tests `default_device()` with mocks, and one of its tests only simulates the `None` line; it does not build a model class. `test_streamed_lora.py` and `test_lora_data.py` test `LoRALinear`, injection and the dataset; both install a stub `airllm` package when none is loaded. Neither constructs a LoRA class.
- **C-8** Other units and plans that touch `airllm_lora.py`: none. `plans/MTC-03.md` section 6.4 says MTC-06 "changes only the default `device` value" and section 8 lists `airllm_lora.py` among files MTC-03 does not change. `plans/MTC-01.md` section 3 and `plans/MXP-01.md` (D11) say the same for their units. `plans/MTC-02.md` section 3 lists `_exports.py`, `airllm/__init__.py` and two test files; its export list names `AirLLMLoRA` in `.airllm_lora` (lines 123 to 124), which is an import, not an edit. `units/MTC-04-*.md` line 28 cites `airllm_lora.py` lines 110 to 116 and changes nothing there. The "Files that more than one unit changes" table in `units/README.md` does not list `airllm_lora.py`, and its text says the file is changed by one unit only (MTC-06).
- **C-9** Unit and decision history. `units/MTC-06-lora-default-device.md` has no change note and no later commit than `26ba761`. `plans/DECISIONS.md` has no entry that names MTC-06 (grep), so no change of the unit is recorded there.
- **C-10** Downstream text, read (not changed): `units/MTC-08-readme-torch-backend.md` (blocked by MTC-06) says "The LoRA classes can be imported on macOS and default to the best device". `units/DAM-10-mac-torch-exports-lora-example.md` (blocked by MTC-06) step 4 says "construct `AirLLMLoRA` ... without a `device` argument; record `model.device`", and its Decisions cite `airllm_lora.py` line 79.
- **C-11** Git. `plans/QUEUE.md` lists MTC-06 as "No blockers", available now. The planner's starting point was `f39beea`; at the check the head was `fa4de9f`. Between the two, `git diff` shows one changed line in `plans/DECISIONS.md` (the MTC-03 review note) and no change to `airllm_lora.py`, `airllm_base.py`, the MTC-06 unit or the module file. Reviser, at `be56c64`: since `fa4de9f` the branch adds MTC-03 (`airllm_base.py` +3 lines, a new test, the MTC-03 unit and plan); `airllm_lora.py`, the MTC-06 unit and the module file are unchanged.
- **C-12** `docs/apple-silicon-limitations.md` row F9 (line 52): "LoRA classes are not exported on macOS. The LoRA defaults are `cuda:0`." It cites `airllm_lora.py` lines 93 and 400. No unit owns this file.
- **C-13** The MTC-06 unit's own facts are current except one line number: `airllm_base.py` line 84 holds, the `None` resolution is now line 161, not 158 (C-2), `airllm_lora.py` lines 93, 112, 400 (C-1), `_vram_gb` at 325 to 327 (C-1). The unit's "CHECKED" claim that `torch.cuda` is used only at 325 and 327 holds (C-1).

### 2.2 Read from the docs, not run

- `units/MTC-06-lora-default-device.md` (all sections), `modules/mac-torch-compat.md` (Chosen behaviour, Cross-cutting decisions, Open points), `units/README.md` (test environments, the Linux venv, the shared-file table, OP6 row), `plans/DECISIONS.md` (OP6 entries, Navigator decisions), `units/DAM-10-*.md`, `units/MTC-08-*.md`, `plans/MTC-01.md` (structure), `plans/MTC-03.md` section 6.4.

### 2.3 Assumed (not run)

- **A-1** On a Mac with MPS and without CUDA, `default_device()` returns `"mps"` and `AirLLMLoRA(repo)` ends with `model.device == mps`. This follows from C-3 and the base line 161, but it is not run here. DAM-10 step 4 is the check.
- **A-2** `torch.cuda.empty_cache()` (`utils.py` line 85) does nothing harmful when CUDA is absent. Not used by any MTC-06 test. It matters only for LoRA training on MPS, which is DAM-10's result (O4).
- **A-3** The `T` command of `units/README.md` runs `tests/test_lora_default_device.py` with the top-level `airllm` import from `air_llm/`, as `test_default_device.py` already does. Not run by the planner; the probe in C-5 shows the import works.
- **A-4** Pytest collects `air_llm/tests/test_lora_default_device.py` in the same session as the stub-installing tests (`test_streamed_lora.py`, `test_lora_data.py`). Either order gives the same module objects for `airllm.airllm_lora` and `airllm.airllm_base`, because the stub package has the same directory as `__path__`. Partly checked by the reviser: with the stub package installed first (as those tests do), `from airllm.airllm_base import AirLLMBaseModel` and `from airllm.airllm_lora import ...` import, both defaults read `'cuda:0'`, and the MRO is as in C-4 (probe, `python -c`, no file written). The pytest run itself is not run.

## 3. Files to change

- `air_llm/airllm/airllm_lora.py` (edit, two lines): line 93 and line 400, `device="cuda:0",` becomes `device=None,`. Nothing else in the file.
- `air_llm/tests/test_lora_default_device.py` (new): two tests, one per acceptance criterion (section 5).

No other file is read for writing and none is changed. In particular `airllm_base.py`, `utils.py`, `airllm/__init__.py`, `_exports.py`, `README.md`, `docs/apple-silicon-limitations.md`, the examples and the existing LoRA tests are not touched.

## 4. Procedure

Work from `air_llm/`. `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Every run uses `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider`, called T below.

**Step 0. Starting state and baseline.** `git status --short -- air_llm/airllm/airllm_lora.py air_llm/tests/test_lora_default_device.py` prints nothing. `grep -n 'device="cuda:0"' air_llm/airllm/airllm_lora.py` prints exactly the lines 93 and 400. Run `T tests/test_default_device.py tests/test_streamed_lora.py tests/test_lora_data.py` and record the counts; all pass.

**Step 1. Write `tests/test_lora_default_device.py`.** Content (the test bodies are final; the docstring may be worded freely):

```python
"""LoRA classes pass device=None to the base class, which picks the best device (MTC-06, F9)."""

import inspect

import pytest

from airllm.airllm_base import AirLLMBaseModel
from airllm.airllm_lora import AirLLMLoRA, AirLLMLoRAQwen4Exp

LORA_CLASSES = (AirLLMLoRA, AirLLMLoRAQwen4Exp)


class _Stop(Exception):
    """Raised by the recorder, so the constructor stops before any work."""


def test_defaults_are_none():
    for cls in LORA_CLASSES:
        default = inspect.signature(cls.__init__).parameters["device"].default
        assert default is None, cls.__name__


def test_none_reaches_the_base_class(monkeypatch):
    seen = []

    def recorder(self, *args, **kwargs):
        seen.append(kwargs.get("device", "<missing>"))
        raise _Stop()

    monkeypatch.setattr(AirLLMBaseModel, "__init__", recorder)
    for cls in LORA_CLASSES:
        seen.clear()
        with pytest.raises(_Stop):
            cls("x")
        assert seen == [None], cls.__name__
    # an explicit device still reaches the base class unchanged (unit Decisions)
    seen.clear()
    with pytest.raises(_Stop):
        AirLLMLoRA("x", device="cpu")
    assert seen == ["cpu"]
```

Points the implementer must keep:

- The recorder is set on `AirLLMBaseModel` (not on the LoRA classes), because the LoRA classes reach it through `super()` (C-4).
- No `parametrize`: the two classes are checked in a loop, so the node ids are the ones the unit names.
- No model path, weights or network: `"x"` is never read, the recorder raises first.

**Step 2. Red run.** `T tests/test_lora_default_device.py`. Expected: two failed, no collection error. `test_defaults_are_none` fails with `assert 'cuda:0' is None` for `AirLLMLoRA`; `test_none_reaches_the_base_class` fails with `['cuda:0'] == [None]`. If a test passes now, or the module fails to import, stop and report; the plan is wrong.

**Step 3. Edit `airllm_lora.py`.** Read the file first (the Edit tool requires it). With the Edit tool: `old_string` `device="cuda:0",`, `new_string` `device=None,`, `replace_all: true`. The text occurs exactly twice (C-1), both in the LoRA signatures, so both are replaced and nothing else. Check with `grep -n "device=None," air_llm/airllm/airllm_lora.py` (lines 93 and 400) and `grep -c 'cuda:0' air_llm/airllm/airllm_lora.py` (prints `0`).

**Step 4. Green run.** `T tests/test_lora_default_device.py tests/test_streamed_lora.py tests/test_lora_data.py tests/test_default_device.py`. All pass. The new file gives two passed and no skipped test. Record the counts against step 0: the existing counts are unchanged.

**Step 5. Tree check, limited to this unit's paths.** `git diff --stat -- air_llm/airllm/airllm_lora.py` shows one line added and one removed (two changed lines in total). `git status --short -- air_llm/airllm/airllm_lora.py air_llm/tests/test_lora_default_device.py` shows exactly ` M air_llm/airllm/airllm_lora.py` and `?? air_llm/tests/test_lora_default_device.py`. Other paths in `git status` belong to other units and are not this unit's concern.

**Step 6. Stop.** No commit (the orchestrator commits). No install. No other test run is required by this unit.

## 5. One test for each acceptance criterion

All in `air_llm/tests/test_lora_default_device.py`, tag `linux-local`, run with T. Neither test needs MLX, CUDA, MPS, weights or network.

| AC | Test | What it asserts | Platform dependence |
|---|---|---|---|
| 1 | `test_defaults_are_none` | `inspect.signature(cls.__init__).parameters["device"].default is None` for `AirLLMLoRA` and `AirLLMLoRAQwen4Exp` | None (reads signatures). Red before step 3 |
| 2 | `test_none_reaches_the_base_class` | With `AirLLMBaseModel.__init__` replaced by a recorder that raises `_Stop`, `AirLLMLoRA("x")` records `device` `None`. The same holds for `AirLLMLoRAQwen4Exp("x")` (the second edit, through the same `super()` path). An explicit `device="cpu"` is recorded as `"cpu"` (D4) | None (the base constructor is replaced, so no device is resolved on Linux). Red before step 3 |
| 3 | run criterion | `T tests/test_streamed_lora.py tests/test_lora_data.py` pass in the same run as the new file | Step 4 of section 4 |

What the tests do not show, and where it is shown instead: that `None` resolves to `"mps"` on a Mac (DAM-10 step 4), and that `default_device()` returns the right value per platform (`tests/test_default_device.py`, with mocks). See O2.

## 6. Agreement with downstream and parallel units

**Downstream units that use the output:**

- **MTC-08** (README, blocked by MTC-06). Its sentence "the LoRA classes ... default to the best device" is what D2 gives: `None` resolves through `default_device()` to CUDA, MPS or CPU. The README must not say that the default is `mps`, because on a CUDA host it is `cuda:0`. MTC-08's acceptance criteria do not test that sentence, so the agreement rests on this text. Agreed; no change to MTC-08 is needed.
- **DAM-10** (blocked by MTC-06). Step 4 constructs `AirLLMLoRA` "without a `device` argument" and records `model.device`. D1 and D2 make that possible; A-1 predicts `mps` on the Mac, which DAM-10 records. DAM-10 cites `airllm_lora.py` line 79 for the base class; D5 keeps that line. Agreed; no change to DAM-10.
- **DAM-10, step 1 and MTC-02** (exports). Step 1 imports `AirLLMLoRA` from `airllm` on darwin. That depends on MTC-02's export, not on the default, so MTC-06 does not affect it. The export loop imports `airllm_lora` unchanged.

**Other units that touch nearby code:**

- **MTC-04** (`airllm_base.py`, after MTC-03). Its unit cites `airllm_lora.py` lines 110 to 116 for "the LoRA classes call `super().__init__`" (C-1). D5 keeps those lines. The compression argument reaches the base class unchanged, so MTC-04's guard applies to the LoRA classes as it does to the others.
- **MTC-03** (`airllm_base.py`, `require("safetensors")` before the split). Its plan section 6.4 says the same as this plan: MTC-06 changes only the default value, and there is no conflict. Test 2 replaces `AirLLMBaseModel.__init__` whole, so it neither needs nor is broken by MTC-03's line, in either order. MTC-03 is done and on the branch since `4aa047d` (C-2); the recorder also skips MTC-03's `require` call, so test 2 sets no persister state.
- **MTC-02, MTC-05, MTC-07, MTC-09, MTC-01**: none names the LoRA default (C-6, C-8). No shared file with MTC-06 (C-8).
- **Examples and README** (C-6): the two example scripts pass `--device` with default `"cuda:0"`, so they are unchanged. The README example at lines 421 to 425 needs no change; the macOS subsection is MTC-08's.
- **`docs/apple-silicon-limitations.md` row F9** (C-12): the row describes the defect in the present tense. It is a source document that no unit owns. The planner does not change it (O5).

**Either merge order.** The only file this unit changes is `airllm_lora.py`, and no other unit changes it (C-8). Test 2 does not depend on any base-class change, so MTC-06 merges in either order with MTC-03 and MTC-04. Each of the downstream claims above holds whether or not DAM-10's or MTC-08's own units have run: they read the behaviour, not the diff.

## 7. Open points (decided by the planner, recorded here)

- **O1. Test tree.** Decided: top-level `airllm` (D7), as `tests/test_default_device.py` and the two LoRA test files do. The `..airllm` form is not needed: nothing in this test depends on the package path, and the top-level form is the one the existing LoRA tests and the base-default test use.
- **O2. The `None` to device step is not run on Linux by the new tests.** Decided: accepted. Running the real base constructor needs config and a split of real shards, which is too heavy and not what the criterion asks. The resolution is covered by the base line 161 (read), `tests/test_default_device.py` (mocks of `default_device()`), and the Mac check in DAM-10 step 4. Rejected: a test that patches `default_device` and runs the real base constructor (needs weights or a stub config).
- **O3. Extra assertions inside test 2.** Decided: the second class and an explicit `device="cpu"` are checked inside the same test function. This covers the second edit (line 400) and decision D4 without adding a test id. The AC's literal case (`AirLLMLoRA("x")`) is the first check in the loop.
- **O4. `utils.clean_memory()` calls `torch.cuda.empty_cache()` unguarded** (`utils.py` line 85), and the LoRA training path calls it. On a Mac this is assumed harmless (A-2). `utils.py` is outside every MTC unit by the module rule, so the planner does not propose a change. If DAM-10 step 4 fails there, that is a new unit, not this one.
- **O5. Documentation rows that need no unit.** Two orchestrator notes, not changed by this plan. (a) `docs/apple-silicon-limitations.md` row F9 still says the defaults are `cuda:0` (C-12). (b) The `units/README.md` OP6 row says "`airllm_base.py` and `airllm_lora.py` are now changed by MTC-03, MTC-04 and MTC-06". Read against the shared-file table and C-8, `airllm_lora.py` is changed by MTC-06 only; the row's wording could say so. Neither blocks MTC-06.
- **O6. Full suite not required.** The unit's criteria name three checks; the planner does not ask for a full suite run. The only callers of the LoRA classes without a device are the README example and the tests (C-6), and the change keeps every CUDA-host default the same.
- **O7. Acceptance wording in the unit.** The unit's AC 1 and AC 2 say "for both classes" and "constructs `AirLLMLoRA("x")`". Both are met (section 5). No change to the unit text is needed.

## 8. Summary of checked and assumed

- Checked: the two signatures, the two `super()` calls, `_vram_gb`, the base class line 161 and its import, `default_device()` and `clean_memory()`, the method resolution order of both LoRA classes (probe), the import of both LoRA modules in the linux-local venv (probe), the callers in examples and README, the existing device and LoRA tests, the other units and plans that name `airllm_lora.py` (only MTC-06 changes it), the unit history, the downstream texts of MTC-08 and DAM-10, and the git state (C-1 to C-13).
- Assumed: A-1 to A-4 in section 2.3. None was run, and the planner ran no pytest and installed nothing. The probe in C-5 ran Python to import modules and print attributes only.

## 9. Review parts

One part (the change is two lines and one short test file).

- **Part 1 (all of it).** Steps 0 to 6 of section 4; the edit of `air_llm/airllm/airllm_lora.py` (lines 93 and 400); `air_llm/tests/test_lora_default_device.py` with `test_defaults_are_none` (AC 1) and `test_none_reaches_the_base_class` (AC 2); the run of `tests/test_streamed_lora.py tests/test_lora_data.py` (AC 3, step 4).
