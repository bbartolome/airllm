---
id: MXP-02
title: "Skip the CUDA-only compression tests when CUDA is not available"
unit: units/MXP-02-cuda-test-skips.md
module: mlx-platform
phase: phase:test-base
milestone: M1
based_on: 73666e60609ec1cc0463f7262c92f0b185287948
status: planned
---

# MXP-02 — Plan: CUDA test skips

This plan implements `units/MXP-02-cuda-test-skips.md`. It changes one file, `air_llm/tests/test_compression.py`, by adding one skip decorator above each of its two test methods. No code under `air_llm/airllm/` changes.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Skip the two CUDA-only tests. Do not rewrite them to run on CPU. | Unit MXP-02, Decisions, first bullet; P6 (`docs/apple-silicon-limitations.md` line 252: "Skip the CUDA-only tests when CUDA is not available"). `compress_layer_state_dict` calls `.cuda()` at `air_llm/airllm/utils.py` lines 513 and 523 (CHECKED, C-4), so a CPU tensor in the test would still fail inside the function. |
| D2 | The skip is a decorator on each test method, `test_should_compress_uncompress` and `test_one_dim_tensors_stay_uncompressed`. It is not on the class or the module, so a CPU-only test added later to the file still runs. | Unit MXP-02, Decisions, second bullet. The class has these two methods and no other test (CHECKED, C-3). |
| D3 | The condition is `torch.cuda.is_available()` and the reason is `"needs CUDA (bitsandbytes compression)"`. | Unit MXP-02, Scope. |
| D4 | The decorator is `unittest.skipUnless`, the idiom of this file. The class is a `unittest.TestCase` (line 12) and the module imports `unittest` (line 2). `tests/test_mlx_input_types.py` line 5 uses the same decorator. `pytest.mark.skipif` is not used. This is the smallest choice; it is recorded here, not in `plans/DECISIONS.md`. | `air_llm/tests/test_compression.py` lines 2 and 12; `air_llm/tests/test_mlx_input_types.py` line 5 (CHECKED by reading). |
| D5 | Nothing else in the file changes. No import is added, moved or removed. `import torch` (line 4) and the top-level `from airllm.utils import ...` (line 7) stay. Line 7 must stay at the top level, because the ignore scan of MXP-01 matches it. | Unit MXP-02, Out of scope (the import at line 7 belongs to MXP-01); `plans/MXP-01.md` section 8, which says MXP-02 "must keep [its] top-level `airllm` imports", and its criterion AC5. |
| D6 | The `sys.path.insert(0, '../airllm')` line (line 5) and the bodies of the tests stay as they are. They are not in the way. | Unit MXP-02, Scope (only the skips). |
| D7 | Compression is not made to work without CUDA. The F3 failure stays open. | Unit MXP-02, Out of scope; OP6 in `plans/DECISIONS.md` (open, owner not confirmed). |
| D8 | No file other than `air_llm/tests/test_compression.py` changes. | Unit MXP-02, Files. `units/README.md`, "Files that more than one unit changes" (the table under line 161): `test_compression.py` is in no row (CHECKED, C-11). |
| D9 | Environment: the shared venv `$HOME/.venvs/airllm-bonsai`; the command T of `units/README.md`, run from `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. No `pip install -e`, no npm, no Node. | `prompt.md`, Environment; `units/README.md`, "The Linux venv" and "The check command, called T". |

Search of `plans/DECISIONS.md` for MXP-02: no entry names the unit (CHECKED by grep). The only open entry that touches this unit is OP6, through D7. No Navigator decision is needed: the unit file settles every choice in this plan.

## 2. Facts checked and assumed

### 2.1 Checked

The runs used `$HOME/.venvs/airllm-bonsai` from `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. The edited copies were made in `/tmp` and deleted after the runs. Nothing was written to the repository by this planner.

- **C-1** Venv: Python 3.12.3, torch 2.15.0+cpu, mlx 0.32.5. `torch.cuda.is_available()` returns False without an error.
- **C-2** Baseline `T tests/test_compression.py -rs` in the repository: `2 failed`. Both fail with `AssertionError: Torch not compiled with CUDA enabled`, raised at a `.cuda()` call (the first traceback points to line 20).
- **C-3** The file, read with `cat -n`: imports at lines 1 to 7 (`import sys`, `import unittest`, `import torch`, the `sys.path.insert` line 5, and `from airllm.utils import compress_layer_state_dict, uncompress_layer_state_dict` at line 7). The class `TestCompression(unittest.TestCase)` starts at line 12. `test_should_compress_uncompress` is defined at line 18 and calls `.cuda()` at lines 20 and 21. `test_one_dim_tensors_stay_uncompressed` is defined at line 45 and calls `.cuda()` at lines 47, 48 and 49. No other CUDA call is in the file.
- **C-4** `air_llm/airllm/utils.py` lines 505 to 524: `compress_layer_state_dict`. `.cuda()` is at line 513 (the 4-bit branch: `bnb.functional.quantize_nf4(v.cuda(), blocksize=64)`) and at line 523 (the 8-bit branch: `bnb.functional.quantize_blockwise(v.cuda(), blocksize=2048)`). Line numbers were counted from the output of `sed -n 495,535p`.
- **C-5** Probe A (a copy of `air_llm/` in `/tmp`, with the planned two lines inserted above the two `def` lines): `T tests/test_compression.py -rs` gives exit 0, `2 skipped in 1.88s`, and two lines `SKIPPED [1] tests/test_compression.py:<n>: needs CUDA (bitsandbytes compression)`. Grep counts: `needs CUDA` 2 lines, `failed` 0 lines.
- **C-6** Probe A, whole suite: `T tests --deselect tests/test_automodel.py -rs` gives `60 passed, 5 skipped, 1 deselected, 5 subtests passed` and no failure. This is MXP-02 alone, without MXP-01.
- **C-7** Repository baseline, whole suite, read only: `T tests --deselect tests/test_automodel.py -rs` gives `2 failed, 60 passed, 3 skipped, 1 deselected`. The 3 skips are `tests/test_mlx_input_types.py` lines 7, 20 and 29. This matches `units/README.md` V13 and `plans/MXP-01.md` C-b.
- **C-8** Probe B (a copy in `/tmp`): Probe A plus the code of `plans/MXP-01.md` section 4, steps 1 to 3 (the conftest, the guard test file, and the skip change in `test_mlx_input_types.py`). The whole suite gives `66 passed, 2 skipped, 1 deselected` and no failure. `T tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py` gives `6 passed`. The `--noconftest` control gives `3 passed, 3 skipped`, which confirms MXP-01 A-6.
- **C-9** In Probe A, the top-level import rule of MXP-01 (`^(from|import)\s+(\.\.)?airllm`, multiline) still matches `test_compression.py`.
- **C-10** `air_llm/tests/test_default_device.py` lines 17 to 26 replace `torch.cuda.is_available` while a test runs, and restore it in `tearDown`. The decorator reads the value once, when the module is imported, which is during collection and before any test runs. In Probes A and B both tests still skip in the whole suite, so the run-time replacement does not reach them.
- **C-11** `blocked_by` and `unblocks`: MXP-02 has `blocked_by: []` and `unblocks: [MXP-06, MXP-07]`. MXP-06 and MXP-07 both list MXP-02 in `blocked_by`. The `parallel_with` list of MXP-02 names MXP-01, MXP-03, MXP-04, MXP-05, MXP-08, LMX-07, MTC-01, MTC-06 and MTC-07 (wave 0 of `units/README.md`), and each of them names MXP-02 back (grep). The Files lists of those units do not contain `test_compression.py`: MXP-01 (three test files), MXP-03 (`test_automodel.py`), MXP-04 (`setup.py`, a new test), MXP-05 (`_platform_guard.py`, `__init__.py`, a new test), MXP-08 (`README.md`), LMX-07 (`utils.py`, a new test), MTC-01 (`persist/model_persister.py`, a new test), MTC-06 (`airllm_lora.py`, a new test), MTC-07 (`inference_example.py`, a new test). (Reviser, at `a2a4339`.)
- **C-12** `plans/` holds `DECISIONS.md`, `QUEUE.md`, `MXP-01.md` and this plan. At `a2a4339` `plans/MXP-01.md` has status `planned` and the branch `unit/MXP-01` exists. `plans/DECISIONS.md` has no MXP-02 entry. No file under `air_llm/` changed between `73666e6` (`based_on`) and `a2a4339` (reviser, `git diff --stat`).
- **C-13** `plans/MXP-01.md` (planned) section 5a allows only the 2 CUDA failures of `test_compression.py` while MXP-02 is not merged, and no failure once it is. This agrees with C-6 and C-8 in both merge orders. This plan does not touch that file.
- **C-14** Reviser, at `a2a4339`: Probe A repeated on a fresh copy of `air_llm/` in a temporary directory: `T tests/test_compression.py -rs` gives `2 skipped`, with `SKIPPED [1] tests/test_compression.py:18: needs CUDA (bitsandbytes compression)` and `...:46: ...`. The copy was deleted.

### 2.2 Read from the docs, not run

- P6 (`docs/apple-silicon-limitations.md` line 252) and F3 (line 46): the lines of the two CUDA-only tests and of the `.cuda()` calls.
- `docs/apple-silicon-review.md` lines 33 and 64: the CUDA calls at `utils.py` lines 118, 120, 134 to 136 (uncompress), 513 and 523 (compress). Lines 118 to 136 of `utils.py` were not read by this planner.
- The criteria and the **Scope** of `units/MXP-06-ci-linux-workflow.md` and `units/MXP-07-ci-macos-workflow.md`.

### 2.3 Assumed

- **A-1** On macOS, `torch.cuda.is_available()` returns False without an error. Not run: no Mac is available. It is used in section 8 for the macOS CI job of MXP-07.
- **A-2** On a host with CUDA, the decorator evaluates to True and the two tests run as before. Not run: no GPU. No criterion needs it.
- **A-3** The implementer's worktree gives the same results as Probes A and B. It has the same files as the copy; only the path differs.
- **A-4** Pytest reports the skip line at the decorator or at the `def` line. No check depends on that number.

## 3. Files to change

Exactly one file: `air_llm/tests/test_compression.py` (changed). Two lines are added, one decorator line above each of the two `def` lines. No other line changes. The implementer changes no other file.

## 4. Procedure

The implementer works in the worktree of `unit/MXP-02`. The orchestrator makes the branch from `feat/bonsai-mlx`, because the branch does not exist yet. `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Add the decorator.** Insert one line directly above each of the two `def` lines. Before the change, these are line 18 (`    def test_should_compress_uncompress(self):`) and line 45 (`    def test_one_dim_tensors_stay_uncompressed(self):`). The decorator line is the same for both, with 4 spaces of indent. There is no blank line between the decorator and its `def`:

```python
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (bitsandbytes compression)")
    def test_should_compress_uncompress(self):
```

```python
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA (bitsandbytes compression)")
    def test_one_dim_tensors_stay_uncompressed(self):
```

**Step 2. Check the diff.** `git diff --stat` must show `air_llm/tests/test_compression.py` with 2 insertions and no deletion. Anything else means the change is wrong; correct it.

**Step 3. Run AC1** (section 5). Its output must be `exit=0`, `2`, `0`, and a last line `2 skipped in <t>s`.

**Step 4. Run R1** (section 5). No failure may appear.

**Step 5. Check the tree.** `git status --short` must show exactly ` M air_llm/tests/test_compression.py`.

**Step 6. Commit by path** on `unit/MXP-02`:
`git commit -m "feat(MXP-02): skip the CUDA-only compression tests without CUDA" -- air_llm/tests/test_compression.py`. Do not use `git add -A` or `git commit -a`.

**Step 7. Run AC2** (section 5). The three-dot diff against `feat/bonsai-mlx` must show only this file, with 2 insertions. `git status --short` must be empty.

The implementer does not mark the checkboxes of the unit, does not change the plan, and does not change the decorator text. If the decorator cannot be placed, the implementer sends PLAN DOES NOT WORK with the cause.

## 5. One test for each acceptance criterion

The unit has two criteria, so there are two tests. The commands run from `air_llm/`, where T is `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>`. Output goes to `/tmp`, outside the repository.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `cd air_llm && T tests/test_compression.py -rs > /tmp/mxp02-ac1.txt 2>&1; echo "exit=$?"; grep -c "SKIPPED.*needs CUDA" /tmp/mxp02-ac1.txt; grep -c "failed" /tmp/mxp02-ac1.txt; tail -1 /tmp/mxp02-ac1.txt` | `exit=0`; `2`; `0`; last line `2 skipped in <t>s` (probe A, C-5) | the decorators of step 1 |
| AC2 | `linux-local` | After the commit: `git diff --stat feat/bonsai-mlx...unit/MXP-02`, then `git status --short`. Before the commit, the same first check is `git diff --stat`. | One file, `air_llm/tests/test_compression.py`, `1 file changed, 2 insertions(+)`. Status is empty after the commit. | the existing repository state |

Notes:

- AC1 uses `-rs`, so each skip prints its reason. The reason is checked with the substring `needs CUDA`, which is the unit's wording. A `failed` count of 0 means there is no failure.
- AC2: after the commit, the unit's literal `git diff --stat` is empty, because the working tree equals the commit. The three-dot form shows the same change against the integration branch. The criterion's text is unchanged (R-1).

Additional check, not a unit criterion. The orchestrator runs it under `prompt.md`, Step 3, item 3.

- **R1.** `cd air_llm && T tests --deselect tests/test_automodel.py -rs`, then `grep -c failed` on its output. The expected result depends on the state of `feat/bonsai-mlx` when the check runs:
  - MXP-01 not on `feat/bonsai-mlx`: `60 passed, 5 skipped, 1 deselected, 5 subtests passed`, 0 failed (C-6);
  - MXP-01 on `feat/bonsai-mlx`: `66 passed, 2 skipped, 1 deselected, 5 subtests passed`, 0 failed (C-8).

  These counts are for reference only. Other wave-0 units (MXP-03 … MXP-05, LMX-07, MTC-01, MTC-06, MTC-07) add tests, so the passed count grows with each merge, and once MXP-03 is merged `tests/test_automodel.py` no longer needs the deselect. The pass condition of R1 is: `failed` does not appear, there is no collection error, and the two `SKIPPED ... needs CUDA` lines are present.

## 6. Decisions the reviser should confirm

- **R-1. AC2.** Confirmed by the reviser. The unit's literal `git diff --stat` cannot show the change after the commit. The plan uses the three-dot form against `feat/bonsai-mlx`, which shows the same change. The text of the criterion is not changed.
- **R-2. R1 counts.** Confirmed by the reviser, with a change: the counts are for reference only, because other wave-0 units add tests. The pass condition is 0 failed and the two `needs CUDA` skip lines (section 5).
- **R-3. Decorator style.** Confirmed by the reviser: `unittest.skipUnless` (D4), not `pytest.mark.skipif`. It needs no new import and matches the file's `unittest.TestCase` style.

## 7. Review parts

- **Part 1 (the whole unit).** Steps 1, 2, 3, 4, 5, 6 and 7 (section 4). Tests: AC1 and AC2 (section 5). R1 is not a criterion; the reviewer reads its result in the report. The reviewer also checks that the diff adds exactly the two decorator lines of step 1 and changes nothing else.

## 8. Agreement with the downstream units and the other plans

- **MXP-06 and MXP-07** (`blocked_by` includes MXP-02). MXP-06's third criterion runs the whole test command and needs exit 0. MXP-07 defines a macOS workflow step that runs the same command. With MXP-02 merged, the two CUDA tests skip and the exit is 0 (C-6, C-8). Without it, a host with mlx gets the failures of C-2. The blocker is correct. On macOS, the file is collected only when mlx is installed (MXP-01's `collect_ignore`), and then it skips (A-1). No change to MXP-06 or MXP-07 is needed.
- **MXP-03** (wave 0, parallel). Its third criterion runs `--deselect tests/test_compression.py` and notes that MXP-02 is parallel. After MXP-02 the deselect is no longer needed, but it still gives 0 failed. Its Files (`test_automodel.py`) do not overlap with this plan. MXP-03's planner decides whether to keep the deselect. No change here.
- **MXP-01** (wave 0, parallel; `plans/MXP-01.md` is planned and `unit/MXP-01` exists). No shared file. Its ignore scan still matches `test_compression.py` after this change (C-9). Its whole-suite counts depend on the merge order, and its section 5a states both: `2 failed` before MXP-02 and no failure after it. That agrees with C-6 and C-8. Its criterion AC6, the grep of "MLX is only available on macOS" equal to 0, holds in both orders. No change to this plan is needed.
- **BMX units, LMX units, MTC units, MXP-04, MXP-05, MXP-08**: none changes `test_compression.py` (C-11). No change.
- **MTC-03, MTC-04, MTC-09** run the suite with `--deselect tests/test_compression.py`; that gives the same result whether MXP-02 is merged or not. MTC-04 adds a guard in `airllm_base.py` and a new `test_compression_guard.py`, not in this file; the skip here stays correct after it. No change.
- **BMX-18** lists its test files explicitly and does not include `test_compression.py`. No change.
- `units/README.md` line 99 ("2 failed (CUDA, fixed by MXP-02)") describes the baseline before any unit. It stays correct after the merge. No change.
- `docs/apple-silicon-limitations.md` row P6: no change.

## 9. Open points

- **OP-a. Merge order of MXP-01 and MXP-02.** The order changes the whole-suite counts (C-6, C-8). It does not change whether either change is correct. The MXP-01 plan must keep its AC6 as a grep result of 0, with the counts given for both orders, which its section 5a now does. The orchestrator checks this when MXP-01 is committed. This is a plan correction, not a Navigator question.
- **OP-b. AC2 wording.** The reviser confirms R-1.
- **OP-c. CUDA host.** Not run (A-2). No criterion needs it, so no check is added.
- **OP-d. OP6 and F3 (D7).** The skip hides the F3 failure on machines without CUDA; it does not fix it. The unit keeps this out of scope, and OP6 stays open for the owner. A later unit for compression on CPU would replace the skip.
- **OP-e. macOS behaviour (A-1).** Not run here. The first real check is the macOS CI job of MXP-07, whose first run is DAM-08.

This plan proposes no entry for `plans/DECISIONS.md`.
