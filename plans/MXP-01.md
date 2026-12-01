---
id: MXP-01
title: "Test base: load the real MLX before collection, run MLX tests on any OS, guard macOS without mlx"
unit: units/MXP-01-conftest-real-mlx.md
module: mlx-platform
phase: phase:test-base
milestone: M1
based_on: 36ffe515781af45c11f2dfc326f6503f8c838789
status: draft
---

# MXP-01 — Plan: conftest and MLX test guards

This plan implements `units/MXP-01-conftest-real-mlx.md`. It changes three test files and no other file: a new `air_llm/tests/conftest.py`, a new `air_llm/tests/test_conftest_guards.py`, and a change to `air_llm/tests/test_mlx_input_types.py`. No code under `air_llm/airllm/` changes.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The guard is a conftest import that runs before any test module. `test_mlx_rope_theta.py` is not changed and keeps its mock. | Unit MXP-01, Decisions 1; `modules/mlx-platform.md`, "The mock ... stays" (mock at lines 22 to 51) |
| D2 | The ignore rule is a scan of the top-level lines of `test_*.py` with `^(from\|import)\s+(\.\.)?airllm`, excluding `test_mlx_rope_theta.py` by name. It returns ten files on this repo. | Unit MXP-01, Decisions 2 and Scope; the count was checked (facts C-f) |
| D3 | `modules_to_ignore(platform, has_mlx, tests_dir)` is pure. It takes the platform as an argument and never patches `sys.platform`. | Unit MXP-01, Decisions 3; `modules/mlx-platform.md`, "Testing principles" |
| D4 | `HAS_MLX` is a module constant of the conftest. Other test files do not import it and use `pytest.importorskip("mlx.core")`. | Unit MXP-01, Decisions 4; `units/LMX-01-tiny-llama-generate.md` and `units/BMX-19-parity-mlx-vlm-tiny.md` use `importorskip` |
| D5 | MLX runs on Linux with `mlx[cpu]==0.32.5`. The tests must not need Metal. | `modules/mlx-platform.md`, "Real MLX runs on Linux" (V1); `units/README.md`, "The Linux venv" |
| D6 | Tests run from `air_llm/` with `python -m pytest` in the shared venv. No `pip install -e`, no npm, no Node. No new test dependency. | `prompt.md`, Environment; `modules/mlx-platform.md`, "How tests run" and "No new test dependency"; `units/README.md`, command T |
| D7 | Out of scope: the CUDA skips (MXP-02), the network call in `test_automodel.py` (MXP-03), the `tiny_pack_dir` fixture (BMX-02), removing the mock. | Unit MXP-01, Out of scope |
| D8 | The `darwin` branch and the skip of `test_mlx_input_types.py` change only the skip condition. The skip reason changes, so the old reason "MLX is only available on macOS" disappears. | Unit MXP-01, Scope and criterion 6 |
| D9 | Shared files: `conftest.py` is changed by MXP-01, then BMX-02 (appends a fixture), then BMX-14 (may change a seed). `test_mlx_input_types.py` is changed by MXP-01, then LMX-05. MXP-01 goes first in both. | `units/README.md`, "Files that more than one unit changes" |
| D10 | OP2 (round 1, provisional): LMX units keep their waves. The one file that MXP-01 shares with an LMX unit is `test_mlx_input_types.py` (LMX-05). | `plans/DECISIONS.md`, entry OP2 |
| D11 | OP6 (open, owner not confirmed): `airllm_base.py` and `airllm_lora.py` stay untouched. MXP-01 touches neither. | `plans/DECISIONS.md`, entry OP6 and the 2026-12-01 implementation-start entry |
| D12 | OP1 (open) concerns `generate` only. MXP-01 has no `generate` code, so it is unaffected. | `plans/DECISIONS.md`, entry OP1 |
| D13 | P7 asks for `importorskip` "or an equivalent guard". The conftest ignore list is that equivalent. P8's first half (skip `test_mlx_input_types.py` when mlx is missing) is in this unit. P8's second half (the `test_automodel.py` mock) is MXP-03. | `docs/apple-silicon-limitations.md` rows P7 (line 253) and P8 (line 254) |
| D14 | The failure that this unit removes: "Five test modules fail at collection on macOS without mlx." | `docs/apple-silicon-review.md`, section 4 (line 46) |

Search of `plans/DECISIONS.md` for MXP-01: no entry names the unit. The entries that touch it are OP2 (D10) and the open items OP6 and OP1 (D11, D12). No planning-round entry gives a decision for MXP-01.

## 2. Facts checked and assumed

### 2.1 Checked

Each fact below was checked in this session. The commands were run from `air_llm/` with `$HOME/.venvs/airllm-bonsai`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. Probes ran with `python -I` from `/tmp` or with `-c`. None wrote into the repository. `git status --short` was empty after all runs.

- **C-a** The venv exists. Python 3.12.3, `mlx` 0.32.5, `mlx-cpu` 0.32.5, pytest 9.2.0. `mx.hadamard_transform` exists. The default device is `cpu`. (V1, V2.)
- **C-b** Baseline `T tests --deselect tests/test_automodel.py -rs`: 60 passed, 2 failed, 3 skipped, 1 deselected. The 2 failures are in `test_compression.py` (`Torch not compiled with CUDA enabled`). The 3 skips are `tests/test_mlx_input_types.py` lines 7, 20 and 29, reason "MLX is only available on macOS". This matches `units/README.md`, V13.
- **C-c** Baseline `T tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py`: 3 passed, 3 skipped. `T tests/test_mlx_rope_theta.py --noconftest`: 3 passed.
- **C-d** With the real `mlx.core` and `mlx.nn` imported first (what the conftest will do), `T tests/test_mlx_rope_theta.py` gives 3 passed. `sys.modules["mlx.core"]` keeps `hadamard_transform`.
- **C-e** The three tests of `test_mlx_input_types.py` pass on Linux with the real MLX when their `skipUnless` line is removed in memory (3 ran, OK). This was a probe. No file was changed.
- **C-f** The ignore regex over `air_llm/tests/test_*.py` (14 files) gives exactly ten names: `test_automodel.py`, `test_check_space.py`, `test_compression.py`, `test_default_device.py`, `test_expert_streaming_compression.py`, `test_kimi_k3_split.py`, `test_lora_data.py`, `test_qwen38_flash_next_split.py`, `test_qwen3_8_split.py`, `test_streamed_lora.py`. `test_mlx_rope_theta.py` matches and is excluded by name. `test_mlx_input_types.py` and `test_streaming_gpu.py` do not match.
- **C-g** The mock order. Importing `test_mlx_rope_theta.py` before any real MLX leaves `sys.modules["mlx.core"]` as the mock: no `hadamard_transform`. After that, `importlib.util.find_spec("mlx.core")` returns the mock's spec (not None). That spec has `loader` None. The real spec's loader is `ExtensionFileLoader`.
- **C-h** `importlib.util.find_spec("mlx.core")` with the parent `mlx` unavailable raises `ModuleNotFoundError`. It must be wrapped.
- **C-i** `units/MXP-01-conftest-real-mlx.md` names MXP-01 in `blocked_by` of BMX-01, BMX-02, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12, LMX-01, LMX-02, MXP-06 and MXP-07. This is the `unblocks` list of MXP-01, so the two lists agree.
- **C-j** `units/MXP-01-conftest-real-mlx.md` has no revision note. No file in `units/` or `modules/` gives a note for MXP-01.
- **C-k** `plans/` has only `DECISIONS.md` and `QUEUE.md`. No other plan exists, so no `draft` or `planned` plan changes the same files. No committed example plan exists, so the structure follows the sections of the unit file.
- **C-l** Current content: `test_mlx_rope_theta.py` lines 22 to 26 (the mock guard), 51 (the mock call), 53 (`from ..airllm.airllm_llama_mlx import ...`). `test_mlx_input_types.py` line 1 is `import sys`, and `sys` is used only at line 5.
- **C-m** `air_llm/airllm/lora_data.py` uses `from __future__ import annotations`. `setup.py` has no `python_requires`.

### 2.2 Read from the docs, not run

- The P7 and P8 rows (`docs/apple-silicon-limitations.md` lines 253 and 254), and the review row at line 46 ("Five test modules fail at collection on macOS without mlx"). The review says it was read from source and not run.

### 2.3 Assumed (not run)

- **A-1** On macOS without mlx, the ten files are not collected and the others are. No Mac is available here. The only test of this path is the pure helper (criterion 4). A deferred DAM run on a Mac is the only real check.
- **A-2** pytest does not apply `collect_ignore` to a file that is passed explicitly on the command line. Not run. It affects only explicit runs on macOS without mlx.
- **A-3** `from .conftest import HAS_MLX, modules_to_ignore` in `test_conftest_guards.py` resolves to the module that pytest loads for the conftest, because `air_llm/tests/__init__.py` exists and pytest uses the default import mode. This follows the same mechanism as the existing `..airllm` imports, which were checked (C-c). The implementer confirms it when the tests run.
- **A-4** `find_spec("mlx.core")` on a real macOS arm64 install behaves as on Linux (a spec with a loader). Not run.
- **A-5** After MXP-01 the whole suite gives 66 passed, 2 failed, 0 skipped, 1 deselected. The derivation: 60 + 3 (the input-type tests now run) + 3 (new tests). The 2 failures are the CUDA tests that MXP-02 fixes. Not yet run; the implementer confirms it.
- **A-6** With `--noconftest`, `T tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py` gives 3 passed and 3 skipped. The mock has a spec with no loader, so the skip predicate is false. Predicted from C-g, not run.

## 3. Files to change

Exactly three files. The implementer changes no other file.

1. `air_llm/tests/conftest.py` (new). See section 4, step 1.
2. `air_llm/tests/test_conftest_guards.py` (new). See section 4, step 3. It holds three tests.
3. `air_llm/tests/test_mlx_input_types.py` (changed). Line 1 (`import sys`) is deleted. The line `import importlib.util` and the helper `_mlx_core_importable` are added above the class. Line 5 (the `skipUnless`) changes. No other line changes. Nothing is added after the last test, so `LMX-05` can append there.

Not changed: `air_llm/tests/test_mlx_rope_theta.py`, every file under `air_llm/airllm/`, `air_llm/setup.py`, `README.md`, `docs/`, `units/`, `modules/`, `plans/` (except this plan, which the orchestrator commits).

## 4. Procedure

The implementer works in the worktree of `unit/MXP-01`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Create `air_llm/tests/conftest.py`.** Its content, in this order:

```python
"""Shared test setup. The real MLX is loaded here, before any test module is imported."""

from __future__ import annotations

import re
import sys
from pathlib import Path

try:
    import mlx.core  # noqa: F401  (load the real MLX before test modules are collected)
    import mlx.nn  # noqa: F401
    HAS_MLX = True
except ImportError:
    HAS_MLX = False

_TOP_LEVEL_AIRLLM = re.compile(r"^(from|import)\s+(\.\.)?airllm", re.MULTILINE)
_MOCK_FILE = "test_mlx_rope_theta.py"  # keeps its own mock; excluded by name


def modules_to_ignore(platform: str, has_mlx: bool, tests_dir: Path) -> list[str]:
    if platform != "darwin" or has_mlx:
        return []
    names = []
    for path in sorted(Path(tests_dir).glob("test_*.py")):
        if path.name == _MOCK_FILE:
            continue
        if _TOP_LEVEL_AIRLLM.search(path.read_text(encoding="utf-8")):
            names.append(path.name)
    return names


collect_ignore = modules_to_ignore(sys.platform, HAS_MLX, Path(__file__).parent)
```

Nothing is added after `collect_ignore`. BMX-02 appends its fixture at the end, so the file must end with a newline.

**Step 2. Change `air_llm/tests/test_mlx_input_types.py`.** The top of the file becomes:

```python
import importlib.util
import unittest


def _mlx_core_importable() -> bool:
    try:
        spec = importlib.util.find_spec("mlx.core")
    except ModuleNotFoundError:  # mlx itself is missing
        return False
    # The mock of test_mlx_rope_theta.py has a spec but no loader (C-g)
    return spec is not None and spec.loader is not None


@unittest.skipUnless(_mlx_core_importable(), "mlx.core is not installed")
class TestMlxInputTypes(unittest.TestCase):
```

The three test methods are unchanged. Line 1 `import sys` is deleted because nothing else uses `sys`.

**Step 3. Create `air_llm/tests/test_conftest_guards.py`.** It has no top-level `airllm` import, so it is never ignored by the rule it tests. Its content:

```python
import sys
from pathlib import Path

import pytest

from .conftest import HAS_MLX, modules_to_ignore

TEN_IGNORED = {  # the top-level airllm importers of this repo (C-f)
    "test_automodel.py", "test_check_space.py", "test_compression.py",
    "test_default_device.py", "test_expert_streaming_compression.py",
    "test_kimi_k3_split.py", "test_lora_data.py", "test_qwen38_flash_next_split.py",
    "test_qwen3_8_split.py", "test_streamed_lora.py",
}


def test_real_mlx_is_loaded_before_collection():
    if not HAS_MLX:
        pytest.skip("real mlx is not installed")
    assert hasattr(sys.modules["mlx.core"], "hadamard_transform")


def test_modules_to_ignore_on_darwin_without_mlx(tmp_path):
    (tmp_path / "test_a.py").write_text("from airllm.utils import x\n")
    (tmp_path / "test_b.py").write_text("def test_b():\n    from airllm.utils import x\n")
    (tmp_path / "test_mlx_rope_theta.py").write_text("from airllm.utils import x\n")
    assert modules_to_ignore("darwin", False, tmp_path) == ["test_a.py"]
    assert modules_to_ignore("darwin", True, tmp_path) == []
    assert modules_to_ignore("linux", False, tmp_path) == []


def test_ignore_list_matches_repo():
    ignored = modules_to_ignore("darwin", False, Path(__file__).parent)
    assert TEN_IGNORED <= set(ignored)  # a subset, not equality (see section 6, R-5)
    for name in ("test_mlx_rope_theta.py", "test_mlx_input_types.py", "test_streaming_gpu.py"):
        assert name not in ignored
```

**Step 4. Run the checks in section 5.** Fix any failure in the three files only. If the test for criterion 1 reports "skipped", the criterion is not met (section 6, R-3).

**Step 5. Check the tree.** `git status --short` must show exactly:

```
?? air_llm/tests/conftest.py
?? air_llm/tests/test_conftest_guards.py
 M air_llm/tests/test_mlx_input_types.py
```

**Step 6. Commit by path.** `git commit -m "feat(MXP-01): ..." -- air_llm/tests/conftest.py air_llm/tests/test_conftest_guards.py air_llm/tests/test_mlx_input_types.py` on `unit/MXP-01`. The implementer does not mark the checkboxes of the unit file and does not change the plan.

## 5. One test for each acceptance criterion

Each criterion has one test. The commands are the exact check T from `units/README.md`, run from `air_llm/`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>`.

| # | Tag | Test (T = the command above) | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_conftest_guards.py::test_real_mlx_is_loaded_before_collection -rs` | `1 passed`, no skip | new (step 3) |
| AC2 | `linux-local` | `T tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py -rs` | `6 passed`, no skip | the existing six tests |
| AC3 | `linux-local` | `T tests/test_mlx_rope_theta.py --noconftest` | `3 passed` | the existing three tests |
| AC4 | `linux-local` | `T tests/test_conftest_guards.py::test_modules_to_ignore_on_darwin_without_mlx` | `1 passed` | new (step 3) |
| AC5 | `linux-local` | `T tests/test_conftest_guards.py::test_ignore_list_matches_repo` | `1 passed` | new (step 3) |
| AC6 | `linux-local` | `T tests --deselect tests/test_automodel.py -rs`, then `\| grep -c "MLX is only available on macOS"` | `66 passed, 2 failed, 0 skipped, 1 deselected`; grep prints `0` | suite-level (see R-1 and R-2) |

Notes on the table:

- AC1 and AC6 use `-rs`, so a skip prints its reason. Without `-rs`, pytest `-q` shows no skip reason, and AC6 would pass for the wrong reason. The criterion text is unchanged.
- The two failures in AC6 are the CUDA tests in `test_compression.py`. They are the baseline (C-b) and MXP-02 fixes them. The unit does not ask for them to pass.

**Negative control (not a criterion).** `T tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py --noconftest -rs` is predicted to give `3 passed, 3 skipped` (A-6). The mock hides the real MLX and the skip predicate is then false. This shows that AC2 depends on the conftest and not on the order alone. The implementer records the result in the report, not in the plan.

## 6. Decisions the reviser should confirm

- **R-1.** AC6 expects 2 failures after MXP-01. The orchestrator's rule "continue only when all the checks pass" (`prompt.md`, Step 3, item 6) cannot be met by this unit alone. The planner reads the README baseline (V13, "fixed by MXP-02") as the expected state: MXP-01 adds no failure and removes the 3 skips. The orchestrator confirms this reading.
- **R-2.** AC6 adds `-rs` and a `grep` to the literal T command. The criterion text is unchanged. This is a check-command detail.
- **R-3.** AC1 uses `pytest.skip` when `HAS_MLX` is false, and does not fail. Reason: on macOS without mlx the file is collected, and a failure there would break the case that P7 is about. On the venv, AC1 must report `1 passed`, not `1 skipped`.
- **R-4.** The skip predicate in `test_mlx_input_types.py` adds `spec.loader is not None` to `find_spec`. Reason: C-g. Without it, a run that imports `test_mlx_rope_theta.py` first on a host without MLX would not skip, and the tests would then fail on the mock. The unit text names `find_spec`; this is the smallest addition that keeps that rule. The reviser confirms that it is within "depends only on whether `mlx.core` can be imported".
- **R-5.** AC5 checks that the ten files are a subset of the result, not that the result equals them. Reason: downstream test files with a top-level `airllm` import (BMX-01 and later) enter the list automatically. Equality would break them.
- **R-6.** The helper is typed with `list[str]` and `from __future__ import annotations`. The venv runs Python 3.12, and `lora_data.py` uses the same future import (C-m).

## 7. Review parts

One part. It holds steps 1 to 6 and criteria AC1 to AC6. The reviser confirms this.

## 8. Agreement with the downstream units

- **BMX-02** appends the `tiny_pack_dir` fixture to `conftest.py`. This plan leaves the file ending with the `collect_ignore` line, with nothing after it, so BMX-02's append lands at the end of the file as `units/README.md` orders it (MXP-01 first).
- **BMX-14** may change the seed of `tiny_pack_dir` in `conftest.py`. No overlap with this plan's content.
- **LMX-05** adds tests to `test_mlx_input_types.py` and changes the 1-D case. This plan changes only lines 1 to 5 and adds lines above the class. LMX-05 rebases onto that change. If LMX-05 needs `sys`, it re-adds the import. That is a rebase conflict to check at that time, not a change in this plan.
- **BMX-18** lists `tests/test_conftest_guards.py` in its closure by file name. The file name and the three tests are the ones in step 3.
- **LMX-01, LMX-02, LMX-03, LMX-04, LMX-05, LMX-06** rely on `tests/test_mlx_rope_theta.py --noconftest` (the mock path). This plan does not change that file, so their criteria are unaffected.
- **MXP-02** (CUDA skips in `test_compression.py`) and **MXP-03** (`test_automodel.py`) keep their top-level `airllm` imports. The ten-file list depends on that. If either moves such an import into a function, AC5 fails. The planners of MXP-02 and MXP-03 must know this.
- **MXP-06 and MXP-07** run `T tests` in CI. With `mlx[cpu]` on Linux, AC2 runs on the real MLX path. No CI file changes here.
- **BMX-19** and other units use `importorskip`, as D4 says. This plan uses `find_spec` in `test_mlx_input_types.py` only, as the unit says.
- **DAM units** do not depend on this plan.

## 9. Open points

- **OP-a.** The skip path for a host without MLX (the `_mlx_core_importable` returning False branch) is not covered by any criterion. The unit's criteria are fixed, so this plan adds no test for it. The Navigator decides if this is acceptable.
- **OP-b.** The darwin branch with the real files is tested only through the pure helper (AC4). Nothing in this container runs `T tests` on macOS without mlx. Only a deferred DAM run on a Mac does.
- **OP-c.** A-2 (explicit paths and `collect_ignore`) is assumed. It matters only for explicit runs on macOS without mlx.
- **OP-d.** Downstream: `MXP-02` and `MXP-03` must keep their top-level `airllm` imports (section 8). This is a constraint on them, not a change to this unit.
- **OP-e.** The M1 demo in `units/README.md` ("prints `0 failed` with no network access") needs MXP-02 and MXP-03 as well. MXP-01 alone does not meet it. This is consistent with R-1.
- **OP-f.** OP6 and OP1 stay open (D11, D12). MXP-01 does not depend on either.

## 10. Summary of checked and assumed

Checked by running (section 2.1): the venv and versions, the baseline (60 / 2 / 3 / 1), the three MLX test outcomes with and without the conftest, the ten-file regex, the mock-first behaviour of `find_spec`, the real-MLX run of the input-type tests (in memory), and the blocker lists.

Read, not run (section 2.2): the P7, P8 and review rows.

Assumed, not run (section 2.3): the macOS behaviour, explicit-path collection, the relative import of the conftest, the macOS `find_spec` result, the expected suite count after the change, and the `--noconftest` negative control.
