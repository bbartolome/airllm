---
id: BMX-24
title: "Package exports resolve: one test that each export of a present submodule is that submodule's object"
unit: units/BMX-24-package-exports-resolve.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: 1531488
status: planned
---

# BMX-24 — Plan: every lazy export resolves to its submodule's object

This plan implements `units/BMX-24-package-exports-resolve.md`. It changes one existing file and creates none:

1. `air_llm/tests/test_bonsai_package_init.py` (modified): one import line added, one test appended.

No other file changes. `air_llm/airllm/bonsai_mlx/__init__.py` and every submodule stay as they are (BMX-23 owns the first; the criterion needs no change in a submodule). The unit file is not changed.

Planning was started at `6bb0585`. The branch moved to `1531488` while the plan was written (BMX-15 merged at `2b432c2`; BMX-17 and BMX-22 doc commits). None of those commits changes the test file or `__init__.py`, and every fact below was re-checked at `1531488`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | The test is `test_every_export_resolves_when_its_module_exists`, appended to `air_llm/tests/test_bonsai_package_init.py`. It loops over `_EXPORTS`. | Unit criterion 1 and Scope; `plans/DECISIONS.md`, 2026-12-01 entry "BMX-23 / BMX-24 (unit change, split, commit cd47bf9)" (criterion text unchanged); BMX-23 plan D15 | Unit text |
| D2 | A name is checked only when the file `PACKAGE_DIR / "<module>.py"` exists. Otherwise the name is skipped. The `.py` source file counts, not a `.pyc` left in `__pycache__`. | Unit criterion 1 ("each submodule file that exists in the package directory"); the `.py` suffix is a planner choice (a stale `.pyc` would otherwise count) | Unit text; suffix is planner choice |
| D3 | A present submodule is imported by its full name, `airllm.bonsai_mlx.<module>`, and each name is compared with `is`. | Unit Decisions, bullet 1 | Unit text |
| D4 | The skip is a `continue` inside the loop. It is not `pytest.skip`, which would also skip the names that are present. | Planner choice; the criterion says the names whose file is missing "are skipped", and "the test tightens as units merge" | Planner choice (simplest reading) |
| D5 | The loop reads `bonsai_mlx._EXPORTS`, as the criterion says. It does not read `EXPECTED`. `test_export_table` (BMX-23) already asserts that `_EXPORTS` equals `EXPECTED`. `EXPECTED` and `PACKAGE_DIR` stay at module level, where BMX-24 reuses them. | Unit criterion 1; BMX-23 plan D15 and section 4, Step 2 | Unit text |
| D6 | `import importlib` is added as the first import line, before `import pathlib` (alphabetical). It is not in the file at HEAD (checked, C-6). | Unit Scope, last sentence ("Add `import importlib` ... if it is not there") | Unit text |
| D7 | No assertion that at least one name was checked. | Planner choice (simplest). `blocked_by` puts BMX-06 before this unit, so `hadamard.py` exists and the test cannot pass with zero checks. See OP-1 | Planner choice |
| D8 | The four BMX-23 tests and the BMX-23 docstring are not changed. The new test is appended at the end of the file. | Unit Out of scope, second bullet; BMX-23 plan section 4 | Unit text |
| D9 | BMX-24 is blocked by BMX-23 (the owner of the file) and BMX-06 (the last unit that adds a table name to an existing submodule). | Unit frontmatter and Decisions, bullet 2; `units/README.md` "Files that more than one unit changes", row `air_llm/tests/test_bonsai_package_init.py` (BMX-23, then BMX-24) | CHECKED (C-2) |
| D10 | Only the test file changes. The planner and the implementer do not commit; the orchestrator commits. | Planner brief; `plans/DECISIONS.md`, "Orchestrator policy" | Process |
| D11 | The file keeps its top-level `import airllm.bonsai_mlx`. On darwin without `mlx`, MXP-01's rule then ignores the file. On Linux (`mlx[cpu]`) and on the Mac with `mlx`, it runs. | `air_llm/tests/conftest.py` line 16 (regex) and lines 20 to 32 (`modules_to_ignore`), read; BMX-23 plan D11 | CHECKED by reading (C-12) |
| D12 | The test runs with the check command T of `units/README.md` (`cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider`), with `-rs` so that a skip is printed. | `units/README.md` "Test environments" and the check command T; BMX-23 plan section 4 | Convention |
| D13 | One owner of `bonsai_mlx/__init__.py` (BMX-23). This plan does not change it. | `plans/DECISIONS.md`, Navigator decisions, "Shared file `air_llm/airllm/bonsai_mlx/__init__.py`"; `modules/bonsai-mlx.md` "Package layout", row `__init__.py` | Obeyed |
| D14 | M1: the whole suite has 0 failed after every merge. The check that the criterion would break between BMX-05 and BMX-06 is the reason for the blocker. | `units/README.md` milestone M1 row; unit Why | Obeyed (D9) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Tree.** At review, HEAD is `0731868`, which only adds this plan (`git diff --stat 1531488 HEAD`). At planning, HEAD was `1531488` on `feat/bonsai-mlx`. `git status --short` was empty at the last check (after the planner's own test runs, which wrote nothing). Commits since `6bb0585`: BMX-15 (`2b432c2`, approval `29b5cd4`, `becb84e`) and the BMX-17 and BMX-22 doc commits. `git diff 6bb0585 HEAD` on `air_llm/tests/test_bonsai_package_init.py`, `air_llm/airllm/bonsai_mlx/__init__.py` and `units/BMX-24-package-exports-resolve.md` is empty.
- **C-2 Blockers.** BMX-23 is `aeb86f9` (the only commit that touches the test file) and BMX-06 is `98bf2b5` (`hadamard.py`). Both are ancestors of HEAD. `plans/BMX-06.md` and `plans/BMX-23.md` are `status: done`.
- **C-3 Submodules.** All 13 submodule files exist at HEAD: `attention`, `block`, `cache`, `config`, `gated_delta`, `gdn`, `hadamard`, `keymap`, `loader`, `model`, `rope`, `sampling`, `source` (`ls air_llm/airllm/bonsai_mlx/`). The skip branch is therefore not exercised at HEAD. Every one of the 32 names is checked.
- **C-4 Names, static.** An AST read (no import) of the 13 files at `6bb0585` finds each of the 32 names as a top-level definition or import of its module. Nothing is missing. After BMX-15, `model.py` has two new private helpers (`_as_mx_ids`, `_eos_set`) and two imports. No table name was added.
- **C-5 Names, runtime.** At HEAD `1531488`, in the venv `$HOME/.venvs/airllm-bonsai` (Python 3.12), with `python -I -B` and `sys.path` set to `air_llm/` (no file written): for each `_EXPORTS` entry whose file exists, `getattr(pkg, name) is getattr(importlib.import_module("airllm.bonsai_mlx.<module>"), name)`. Result: 32 checked, 0 skipped, 0 failing. The parent `airllm` and `mlx` import (A-4 is checked).
- **C-6 Test file at HEAD.** `air_llm/tests/test_bonsai_package_init.py` (BMX-23) imports `pathlib`, `subprocess`, `sys`, `types`, `pytest` and `airllm.bonsai_mlx as bonsai_mlx`. It has no `importlib` import. It has `PACKAGE_DIR`, `EXPECTED` (13 modules, 32 names) and four tests: `test_import_is_lazy`, `test_export_table`, `test_name_resolves_to_its_module`, `test_unknown_name`. `T tests/test_bonsai_package_init.py` at `1531488` gives `4 passed in 2.54s`, no skip.
- **C-7 Candidate test, in a scratch copy.** The test of section 4, Step 1, was run in a new directory outside the repo, with copies of `air_llm/airllm` and `air_llm/tests` (the directory was removed afterwards):
  - (a) Positive: `5 passed`.
  - (b) Negative A, `hadamard.py` with `HadamardQuantizedEmbedding` renamed (the state between BMX-05 and BMX-06): `1 failed, 4 passed`. The failure is `AttributeError: module 'airllm.bonsai_mlx.hadamard' has no attribute 'HadamardQuantizedEmbedding'`.
  - (c) Negative B, `model.py` deleted (skip by missing file): `5 passed`.
- **C-8 Blocker symmetry.** BMX-24 `blocked_by` is `[BMX-23, BMX-06]`. BMX-23 and BMX-06 `unblocks` both list BMX-24. BMX-24 `unblocks` is `[DAM-01]`, and DAM-01 `blocked_by` lists BMX-24. BMX-11 and BMX-13 `parallel_with` list BMX-24, and so does LMX-05. BMX-24 `parallel_with` is `[BMX-11, BMX-13, LMX-05]`. Wave 4 in `units/README.md`.
- **C-9 Shared file.** `units/README.md`, "Files that more than one unit changes": `air_llm/tests/test_bonsai_package_init.py`, `BMX-23, then BMX-24`, "BMX-24 only appends one test". Grep of `units/`: the file appears in the `Files` section of BMX-23 and BMX-24 only. BMX-18 names it in its closure-run criterion, not as a changed file. `plans/BMX-17.md` (`planned`) has a `Files` section that does not list it (`source.py`, `test_bonsai_source.py`, `test_bonsai_model_init.py`). It mentions the file only in its C-6 grep of `resolve_pack_dir` callers. `plans/BMX-16.md` (done) lists it in a regression command.
- **C-10 Later changes to submodules add no table name.** BMX-14 (`model.py`, methods `make_cache` and `forward`, merged at `52bbf43`), BMX-15 (`model.py`, methods `generate_ids` and `generate` and the two private helpers, merged at `2b432c2`) and BMX-17 (`source.py`, replaces the "not a local pack directory" branch; `planned`, so not merged; its unit text adds the module constant `PACK_FILES`) add no name of `_EXPORTS`. Checked by reading the unit Scope texts and `git diff 6bb0585 HEAD -- air_llm/airllm/bonsai_mlx/model.py`.
- **C-11 Downstream references.** Grep of `units/` and `modules/` for `bonsai_mlx import` and `bonsai_mlx.<name>`: BMX-16 imports `.bonsai_mlx.config` and `.bonsai_mlx.model` (submodule paths). MTC-05 patches `bonsai_mlx.model.AirLLMBonsaiMlx`. No unit uses a package-level lazy name. `scripts/` has no reference to `bonsai_mlx`.
- **C-12 conftest.** `air_llm/tests/conftest.py` lines 16 and 20 to 32 (read): `modules_to_ignore` returns names only when the platform is `darwin` and `mlx` is missing. The test file has a top-level `import airllm` line, so it matches the regex on line 16.
- **C-14 Remaining merge orders (reviser, at `0731868`).** Every unit that creates a submodule (BMX-01, 03 to 13) and BMX-14, BMX-15, BMX-23 is `done`; all 13 files exist. Grep of `units/` for `bonsai_mlx`: the only units not merged that name a `bonsai_mlx` path are BMX-17 (changes the body of `resolve_pack_dir` in `source.py`, adds the non-exported constant `PACK_FILES`) and MTC-05 (patches `bonsai_mlx.model.AirLLMBonsaiMlx` in its own test by `monkeypatch`, restored after the test). Neither adds, removes or renames an `_EXPORTS` name, so the test passes before and after each of them, in any order. The candidate test was re-run by the reviser in a scratch copy at `0731868`: file `5 passed`, the test alone `1 passed`.
- **C-13 DAM-01.** Its Step 3 runs `cd air_llm && python -m pytest tests -q -p no:cacheprovider -rs` on the Mac. Its criterion says "0 failed" with no count. No count changes for DAM-01.

### 2.2 Assumed (not run)

- **A-1 Whole-suite count.** The planner did not run `T tests`. The implementer records the count before the change. The expected change is +1 passed and no new failure.
- **A-2 The Mac.** The test imports the 13 submodules with `mlx` installed and passes there. Reasoned from the test files of the same modules, which import them on the Mac too. DAM-01's host run is the real check.
- **A-3 Monkeypatching.** BMX-16 and MTC-05 patch `bonsai_mlx.model.AirLLMBonsaiMlx` with `monkeypatch`. The attribute is restored after each test. The new test reads both sides live, so the identity holds in any order. Reasoned, not run.
- **A-4 Test order.** BMX-23's `test_name_resolves_to_its_module` puts fakes into `sys.modules` by `monkeypatch`. If the new test ran first, the real submodules would be in `sys.modules`; `monkeypatch` replaces them and restores them. Reasoned, not run.

## 3. Files to change

Exactly one existing file. The implementer changes no other file and does not change the unit file or this plan.

1. `air_llm/tests/test_bonsai_package_init.py` (modified). Section 4, Steps 1a and 1b.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py`, every submodule, `air_llm/tests/conftest.py`, `units/BMX-24-package-exports-resolve.md`, `plans/DECISIONS.md`, `plans/QUEUE.md`, every other plan.

## 4. Procedure

The implementer works in the worktree of `unit/BMX-24`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Test commands run from `air_llm/` with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`.

**Step 0. Preconditions and baseline.** `git merge-base --is-ancestor aeb86f9 HEAD` and `git merge-base --is-ancestor 98bf2b5 HEAD` both succeed. Record the baseline: `T tests` (whole suite, no deselect), noting `N passed, M skipped, 0 failed`.

**Step 1a. Import line.** In `air_llm/tests/test_bonsai_package_init.py`, insert `import importlib` as the first line of the import block, before `import pathlib`.

**Step 1b. Append the test.** After the last line of the file (`bonsai_mlx.nope`), append two blank lines and this function:

```python
def test_every_export_resolves_when_its_module_exists():
    for name, module in bonsai_mlx._EXPORTS.items():
        if not (PACKAGE_DIR / f"{module}.py").exists():
            continue  # the owning unit is not merged yet: skipped by missing file
        submodule = importlib.import_module(f"airllm.bonsai_mlx.{module}")
        assert getattr(bonsai_mlx, name) is getattr(submodule, name), name
```

**Step 2. The file.** `T tests/test_bonsai_package_init.py` gives `5 passed in ...`, with no skip line.

**Step 3. The suite.** `T tests` gives 0 failed. Passed equals the Step 0 baseline plus 1. Skipped equals the baseline.

**Step 4. Negative controls (not criteria; the implementer reports them).** In a new empty directory outside the repository, copy `air_llm/airllm` and `air_llm/tests`, run the test file from that copy with the same command, and delete the directory afterwards.
- A: in the copy's `airllm/bonsai_mlx/hadamard.py`, rename `HadamardQuantizedEmbedding` (for example with `sed`). Expected: `1 failed, 4 passed`, and the failure is `AttributeError` on `HadamardQuantizedEmbedding`. This is the state between BMX-05 and BMX-06.
- B: in the copy, delete `airllm/bonsai_mlx/model.py`. Expected: `5 passed` (the name is skipped).

**Step 5. The tree.** `git status --short` lists ` M air_llm/tests/test_bonsai_package_init.py` as this unit's only entry. Entries of other agents are left alone.

**Step 6. Hand-over.** The implementer does not tick the criterion in the unit file and does not change this plan. The orchestrator commits the file by path.

## 5. One test for each acceptance criterion

The unit has one criterion. The check command is T (`units/README.md`), from `air_llm/`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_package_init.py::test_every_export_resolves_when_its_module_exists` | `1 passed`, no skip | new, Step 1b |

Evidence beyond the criterion (not criteria): Step 2 (file: `5 passed`), Step 3 (suite: +1 passed, 0 failed), and Step 4 control A (the test has teeth: it fails when a present module lacks a name) and control B (a missing file is skipped).

## 6. Agreement with the downstream units and the shared-file table

- **DAM-01** (blocked by BMX-24; the only unit that BMX-24 unblocks). Its Step 3 runs the whole suite on the Mac, so the new test runs there and must pass. DAM-01 has no count, so it needs no change. Its closure check (Step 0) already includes BMX-24.
- **BMX-11 and BMX-13** (`parallel_with` BMX-24, wave 4). Both are already merged (`done`); their files `block.py`, `cache.py`, `source.py` and `model.py` are present and complete. Neither changes this test file.
- **LMX-05** (`parallel_with` BMX-24). No shared file.
- **BMX-15** (merged at `2b432c2`) and **BMX-17** (`planned`). Both add methods, private helpers or a module constant, and no `_EXPORTS` name (C-10). The test is unaffected in either merge order.
- **BMX-16** (done). Its regression command includes this test file; the file still passes (C-6).
- **BMX-18** (closure). It includes this test file; it passes once the submodules are complete.
- **MTC-05 and BMX-16** (monkeypatch of `bonsai_mlx.model.AirLLMBonsaiMlx`). Restored after each test (A-3).
- **BMX-23** (done). Its four tests and `EXPECTED` and `PACKAGE_DIR` are used as they are (D5, D8).

## 7. Review parts

One part (one import line plus one appended test function).

| Part | Steps | Tests of its acceptance criteria |
|---|---|---|
| P1 — the exports-resolve test | Steps 0 to 6 | AC1 `test_every_export_resolves_when_its_module_exists` |

## 8. Open points

- **OP-1 (planner choice, recorded).** No "at least one name checked" assertion (D7). A zero-check pass cannot happen on any merge order that `blocked_by` allows, because `hadamard.py` (BMX-05) exists before BMX-24 and `PACKAGE_DIR` is derived from the package itself. An owner who wants a guard against a moved package directory can add `checked = 0` with `assert checked > 0`. That assertion holds at HEAD (13 of 13 present). It is not added here, because the criterion does not ask for it.
- **OP-2 (planner choice, recorded).** The module docstring "(BMX-23)" stays as it is (D8). The change is append-only.
- **OP-3 (not an issue for this unit).** BMX-17 adds the module constant `PACK_FILES` to `source.py`. It is not an export and not in `_EXPORTS`, so the test ignores it. Any future export needs a change to `__init__.py`, which BMX-23 owns and which is done; that would be a new unit, not this one.
- **OP-4 (open for the implementer).** The whole-suite baseline (A-1) is not known to the planner. The implementer records it in Step 0.

## 9. Summary of checked and assumed

Checked: the blockers merged (C-2); all 13 submodule files exist at HEAD, so every name is checked (C-3); each of the 32 names is defined in its module, statically (C-4) and at runtime, by identity, in the venv (C-5); the test file's current content and its 4 passing tests (C-6); the candidate test, positive and with two negative controls, in a scratch copy (C-7); the blocker, shared-file and parallel rows (C-8, C-9); that no later unit adds a table name to an existing submodule (C-10); the downstream references (C-11 to C-13); the remaining merge orders (C-14).

Assumed or reasoned, not run: the whole-suite count (A-1); the Mac run (A-2); monkeypatch restoration and test order (A-3, A-4). The merge orders of the remaining units are checked (C-14).
