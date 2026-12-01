---
id: MXP-05
title: Raise a clear ImportError on a Mac that is not arm64
unit: units/MXP-05-arm64-import-guard.md
module: mlx-platform
phase: phase:packaging
milestone: M5
based_on: b2bab6c
status: planned
---

# MXP-05 — Plan: arm64 import guard

This plan implements `units/MXP-05-arm64-import-guard.md`. It changes three files: one new standard-library module, one edit to `air_llm/airllm/__init__.py` (five lines inserted after line 1), and one new test file. No other file changes. The plan was written on `b2bab6c`. The tree was clean when the planner checked it (C-1).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | `check_macos_arch(sys_platform: str, machine: str) -> None` in the new module `air_llm/airllm/_platform_guard.py`. It raises `ImportError` only when `sys_platform == "darwin"` and `machine != "arm64"`. The module imports nothing. | Unit MXP-05, Scope and Decisions (first bullet); `modules/mlx-platform.md`, "Testing principles" (a pure helper that takes the platform and the machine as arguments) |
| D2 | The message names Apple silicon, Intel and Rosetta, the machine value it saw, and the check command `python3 -c "import platform; print(platform.machine())"`. | Unit MXP-05, Scope; P4 (`docs/apple-silicon-limitations.md` line 250, "Name Intel and Rosetta"); F7 (line 50) |
| D3 | One condition covers Intel and Rosetta, because `platform.machine()` reports `x86_64` in both. | Unit MXP-05, Decisions (second bullet). ASSUMED for Rosetta, see A1 |
| D4 | The call sits above the darwin branch of `__init__.py`, outside it. It therefore runs on every platform and does nothing on Linux. | Unit MXP-05, Scope and Decisions (third bullet); `units/README.md`, "Files that more than one unit changes", row `air_llm/airllm/__init__.py` |
| D5 | Order for `__init__.py`: MXP-05, then BMX-16, then MTC-02. Each is a blocker of the next. | `units/README.md`, same table; `blocked_by` of BMX-16 and MTC-02; `plans/DECISIONS.md`, entry "Hard blocker and DAM ordering" (2026-12-01) |
| D6 | Tests are `linux-local`: command T from `air_llm/`, in the venv `$HOME/.venvs/airllm-bonsai`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. The real macOS run is not done in this container. It belongs to the host checks DAM-01 step 5 and DAM-05. | `units/README.md`, "Test environments" and "The Linux venv"; `units/DAM-01-apple-host-and-suite.md` line 41; `units/DAM-05-intel-install-error.md` |
| D7 | No new dependency. The standard library and pytest only. | `modules/mlx-platform.md`, "Cross-cutting decisions" ("No new test dependency") |
| D8 | Out of scope: the macOS version check (pip enforces 14.0), the `setup.py` marker (MXP-04), and the real Intel run (DAM-05). | Unit MXP-05, Out of scope; `units/README.md`, traceability rows P4 and F7 |
| D9 | `plans/DECISIONS.md` has no entry on MXP-05's design. The one entry that names it ("Hard blocker", D5) is obeyed. That file says its entries are provisional. | `plans/DECISIONS.md` (grep "MXP-05": line 57) |

## 2. Facts checked and assumed

### 2.1 Checked

Runs were made in `/tmp/mxp05-probe`, a copy of `air_llm/` taken with `git archive b2bab6c air_llm`, outside the repository. They used the venv `$HOME/.venvs/airllm-bonsai` (Python 3.12.3). The repository was not changed.

- **C-1** Base and tree. The plan was checked on `b2bab6c`. `git status --short` printed nothing at that point. HEAD then moved to `03b5ac4` (BMX-12 is now `done`: commits `eeb1926`, `8eda11f`, `03b5ac4`). `git diff --stat b2bab6c 03b5ac4` over `air_llm/airllm/__init__.py`, `air_llm/airllm/_platform_guard.py`, `air_llm/airllm/auto_model.py`, `air_llm/tests/conftest.py` and `air_llm/tests/test_platform_guard.py` is empty, so the facts of this plan hold at `03b5ac4`. Step 1 repeats this check. Revision (2026-12-01): at HEAD `0027f79`, `git diff --stat b2bab6c HEAD -- air_llm/` lists only `bonsai_mlx/sampling.py` and `tests/test_bonsai_sampling.py`. In a `git archive HEAD` copy with steps 2 to 4 applied, `T tests/test_platform_guard.py tests/test_conftest_guards.py` gave `7 passed`, `import airllm` succeeded, and `if is_on_mac_os:` was at line 13 and the MLX import at line 14.
- **C-2** `air_llm/airllm/__init__.py` at HEAD has 47 lines. Line 1, `from sys import platform`, binds the string `sys.platform` to the name `platform`. Line 5 uses that name (`if platform == "darwin":`). Line 8 is `if is_on_mac_os:`, line 9 the darwin MLX import, line 11 `else:`. Nothing in `air_llm/` uses `airllm.platform` as a module (grep). That is why R-1 uses an alias.
- **C-3** Host: `uname -m` prints `aarch64`. In the venv, `platform.machine()` prints `aarch64` and `sys.platform` prints `linux`.
- **C-4** The venv runs the tests. `tests/test_bonsai_config.py` in the copy gives `16 passed, 1 skipped`.
- **C-5** conftest from MXP-01 (done). `modules_to_ignore` runs only on darwin without mlx. It ignores each test file that has a line starting with `from airllm`, `from ..airllm` or `import airllm`. So the new file, whose top-level import is `from airllm._platform_guard import ...`, is ignored on a Mac without mlx. `tests/test_conftest_guards.py` passes with the new file present (3 passed).
- **C-6** Steps 2 to 4 of section 4 were written into the copy. `T tests/test_platform_guard.py` gives `4 passed`. Criterion 4 (`python -c "import airllm"` from `air_llm/`) succeeds. The full offline suite of the copy, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests`, gives `182 passed, 8 skipped, 5 subtests passed` with no failure. The probe ran the guard text with an `f` prefix on literals that have no placeholder. The plan's text drops those prefixes, which does not change the string.
- **C-7** Mutations in copies outside the repository (step 6):
  - A, the call removed: `test_init_calls_guard` and `test_intel_mac_import_raises_through_init` fail (`2 failed, 2 passed`).
  - B, the guard always passes: `test_intel_mac_raises` and the child test fail (`2 failed, 2 passed`).
  - C, the call moved into both branches: `test_init_calls_guard` fails with `assert (2 == 1)`. The child test also fails, but earlier, in the darwin-branch imports (C-8).
- **C-8** Patching `sys.platform` to `darwin` in a child process on Linux:
  - With machine `x86_64`, `import airllm` raises the guard's `ImportError` before any third-party import. The child test relies on this.
  - With machine `arm64`, the darwin branch does not import on Linux. `urllib.request`, reached through `huggingface_hub`, raises `ModuleNotFoundError: No module named '_scproxy'`. `psutil` fails on `_psutil_osx`. Importing `urllib.request`, `psutil`, `huggingface_hub`, `transformers`, `torch`, `safetensors` and `numpy` in the child before the patch does not help. The lazy `GenerationMixin` import in transformers then fails.
- **C-9** The diff of `__init__.py` against HEAD is a pure insertion of five lines after line 1 (`diff` prints `1a2,6`, with no deletion). After it, `if is_on_mac_os:` is at line 13, `from .airllm_llama_mlx import AirLLMLlamaMlx` at line 14 and `from .auto_model import AutoModel` at line 15.
- **C-10** The `blocked_by` lists that name MXP-05 (grep of `units/*.md`) are those of BMX-16, DAM-05 and MTC-02. This equals MXP-05's `unblocks`. MTC-05 is blocked by BMX-16, MTC-02 and MTC-03. It is not blocked by MXP-05 directly.
- **C-11** Other plans and units. At `b2bab6c`, only `plans/BMX-12.md` was `status: draft`; it is `done` at `03b5ac4`. At `0027f79` this plan is the only plan with status `draft` or `planned`; BMX-16 and MTC-02 have no plan. Its Files are `air_llm/airllm/bonsai_mlx/sampling.py` and `air_llm/tests/test_bonsai_sampling.py`, with no overlap. The Files lists that name `air_llm/airllm/__init__.py` are those of MXP-05, BMX-16 and MTC-02. The BMX-13 and BMX-23 plans say they do not change it. The MXP-05 unit file has no change notes. Its change record is the DECISIONS "Hard blocker" entry and the README text on BMX-16.
- **C-12** Line numbers in the downstream units refer to the file before this change. BMX-16 line 25 says "lines 8 to 10". MTC-02 line 16 says "lines 8 to 10" and "lines 11 to 47", and line 19 says "lines 14 to 47". After this change the blocks start at lines 13 to 15 (C-9).

### 2.2 Read from the docs, not run

- P4 (`docs/apple-silicon-limitations.md` line 250) and F7 (line 50).
- `docs/apple-silicon-review.md`, section 4: "Intel Macs have no `mlx` wheel". Section 7, row "Python": `platform.machine()` prints `arm64` on a native arm64 Python. Section 7 says nothing about the value under Rosetta. The unit's citation of that row supports only the arm64 value.
- The expectations of DAM-01 step 5 (the guard passes on arm64) and DAM-05 (the message contains `Intel` and `Rosetta`).

### 2.3 Assumed

- **A1** Under Rosetta and on Intel, `platform.machine()` reports `x86_64`. This cannot be checked on a Linux host. DAM-05 step 1 checks it on the host.
- **A2** The child test `test_intel_mac_import_raises_through_init` passes on the macOS job (MXP-07), where `sys.platform` is already `darwin`. Not run. The first GitHub run is DAM-08.
- **A3** On a real arm64 Mac the guard passes and the darwin branch runs as before. Not run here. DAM-01 checks it.

## 3. Files to change

Exactly three files:

1. `air_llm/airllm/_platform_guard.py` (new). Step 2.
2. `air_llm/airllm/__init__.py` (five lines inserted after line 1). Step 3.
3. `air_llm/tests/test_platform_guard.py` (new). Step 4.

Not changed: every other file. In particular `air_llm/airllm/auto_model.py` (BMX-16 and MTC-05), `air_llm/tests/conftest.py` (MXP-01), `setup.py` (MXP-04), `README.md` (MXP-08), and everything under `units/`, `modules/` and `docs/`. `plans/MXP-05.md` is this plan, which the orchestrator commits.

## 4. Procedure

**Step 1. Check the starting state.** Run `git diff --stat b2bab6c HEAD -- air_llm/airllm/__init__.py air_llm/airllm/_platform_guard.py air_llm/tests/test_platform_guard.py air_llm/tests/conftest.py`. It must print nothing (C-1; HEAD itself moves with other units' docs commits, so no fixed hash is required). If it prints anything, repeat the checks of C-5, C-9 and C-12 before writing. `grep -c check_macos_arch air_llm/airllm/__init__.py` must print `0`. `git status --short` must not list the three paths of section 3, because another unit's work in them would change this plan. Keep the whole `git status --short` output as the baseline for step 7.

**Step 2. Create `air_llm/airllm/_platform_guard.py`** with this content:

```python
"""Import-time check that a Mac runs arm64 Python. Standard library only."""


def check_macos_arch(sys_platform: str, machine: str) -> None:
    if sys_platform != "darwin" or machine == "arm64":
        return
    raise ImportError(
        "AirLLM on macOS needs Apple silicon (arm64), but this Python reports "
        f"machine {machine!r}. That means an Intel Mac, or a Python running under "
        "Rosetta on Apple silicon. Install a native arm64 Python in a virtual "
        "environment. Check with: python3 -c \"import platform; print(platform.machine())\" "
        "(it must print arm64)."
    )
```

**Step 3. Edit `air_llm/airllm/__init__.py`.** Insert five lines after line 1. The original blank line 2 stays and becomes the separator before `is_on_mac_os`. The top of the file becomes:

```python
from sys import platform
import platform as _host_platform

from ._platform_guard import check_macos_arch

check_macos_arch(platform, _host_platform.machine())

is_on_mac_os = False
```

Nothing else in the file changes. The `if is_on_mac_os:` / `else:` structure stays, because BMX-16's and MTC-02's tests depend on it. R-1 and R-2 give the reasons for the placement and the alias.

**Step 4. Create `air_llm/tests/test_platform_guard.py`** with this content:

```python
import pathlib
import subprocess
import sys

import pytest

from airllm._platform_guard import check_macos_arch

AIR_LLM = pathlib.Path(__file__).resolve().parents[1]


def test_intel_mac_raises():
    with pytest.raises(ImportError) as info:
        check_macos_arch("darwin", "x86_64")
    msg = str(info.value)
    for word in ("Intel", "Rosetta", "Apple silicon", "x86_64",
                 'import platform; print(platform.machine())'):
        assert word in msg


def test_supported_hosts_pass():
    for sys_platform, machine in [("darwin", "arm64"), ("linux", "x86_64"),
                                  ("linux", "aarch64"), ("win32", "AMD64")]:
        assert check_macos_arch(sys_platform, machine) is None


def test_init_calls_guard():
    lines = (AIR_LLM / "airllm" / "__init__.py").read_text(encoding="utf-8").splitlines()
    call = [i for i, line in enumerate(lines) if "check_macos_arch(" in line]
    mlx = [i for i, line in enumerate(lines) if "from .airllm_llama_mlx import" in line]
    assert len(call) == 1 and len(mlx) == 1
    assert call[0] < mlx[0]


def test_intel_mac_import_raises_through_init():
    # Behavioural check on Linux: the platform is patched in a child process, not in this one.
    code = (
        "import platform, sys\n"
        "sys.platform = 'darwin'\n"
        "platform.machine = lambda: 'x86_64'\n"
        "import airllm\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=AIR_LLM,
                          capture_output=True, text=True)
    assert proc.returncode != 0
    assert "ImportError" in proc.stderr
    assert "Intel" in proc.stderr and "Rosetta" in proc.stderr and "'x86_64'" in proc.stderr
```

**Step 5. Run the criteria** of section 5 with command T.

**Step 6. Mutation checks, outside the repository.** Each mutation runs in a fresh copy, which is then deleted. For each one, the expected result is in section 2.1, C-7.

```bash
VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"

# A: the call is removed
rm -rf /tmp/mxp05-mut && mkdir -p /tmp/mxp05-mut && cp -r air_llm /tmp/mxp05-mut/
cd /tmp/mxp05-mut/air_llm && sed -i 's/^check_macos_arch(platform, _host_platform.machine())$/pass/' airllm/__init__.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_platform_guard.py

# B: the guard always passes
rm -rf /tmp/mxp05-mut && mkdir -p /tmp/mxp05-mut && cp -r air_llm /tmp/mxp05-mut/
cd /tmp/mxp05-mut/air_llm && sed -i 's/if sys_platform != "darwin" or machine == "arm64":/if True:/' airllm/_platform_guard.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_platform_guard.py

# C: the call is removed from the top and placed in both branches
rm -rf /tmp/mxp05-mut && mkdir -p /tmp/mxp05-mut && cp -r air_llm /tmp/mxp05-mut/
cd /tmp/mxp05-mut/air_llm && sed -i -e '/^check_macos_arch(platform/d' -e 's/^    from .auto_model import AutoModel$/    from .auto_model import AutoModel\n    check_macos_arch(platform, _host_platform.machine())/' airllm/__init__.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_platform_guard.py

rm -rf /tmp/mxp05-mut
```

**Step 7. Check the tree.** `git status --short` must equal the baseline of step 1 plus exactly these three lines: ` M air_llm/airllm/__init__.py`, `?? air_llm/airllm/_platform_guard.py` and `?? air_llm/tests/test_platform_guard.py`. `git diff -- air_llm/airllm/__init__.py` must show five `+` lines and no `-` line (C-9). The env variables of D6 leave no bytecode or cache files.

**Step 8. Hand over.** The implementer does not commit or push. The orchestrator commits the three files.

**Step 9. Host checks, outside this unit.** On the Mac, the owner runs DAM-01 step 5 (the guard passes on arm64 and three classes print) and DAM-05 (the message on an Intel or Rosetta Python). This unit does not wait for them.

## 5. One test for each acceptance criterion

| # | Tag | Command | Expected | Test |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_platform_guard.py::test_intel_mac_raises` | `1 passed` | `test_intel_mac_raises`: `ImportError` for `("darwin", "x86_64")`. The message contains `Intel`, `Rosetta`, `Apple silicon` and `x86_64`. It also contains the check command, which Scope asks for. |
| AC2 | `linux-local` | `T tests/test_platform_guard.py::test_supported_hosts_pass` | `1 passed` | `test_supported_hosts_pass`: no error for the four pairs in the criterion |
| AC3 | `linux-local` | `T tests/test_platform_guard.py::test_init_calls_guard` | `1 passed` | `test_init_calls_guard`: exactly one line holds `check_macos_arch(`, and it comes before the line with `from .airllm_llama_mlx import` |
| AC4 | `linux-local` | From `air_llm/`: `"$VENV/bin/python" -c "import airllm"` | Exit status 0, no output | The command itself. The full-suite run (C-6) imports the package as well. |

Added beyond the criteria (R-3): `T tests/test_platform_guard.py::test_intel_mac_import_raises_through_init`, expected `1 passed`. The whole file, `T tests/test_platform_guard.py`, gives `4 passed`. As a regression check, not a criterion, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests` must print no `failed`. The copy gave `182 passed, 8 skipped` at `b2bab6c` with this change (C-6).

## 6. Decisions taken by the planner

The unit leaves these open. Each is settled here by the simplest option that meets it.

- **R-1. How `platform` is imported.** The unit writes `check_macos_arch(sys.platform, platform.machine())`. Line 1 of `__init__.py` already binds the name `platform` to the string `sys.platform`, and line 5 uses it. Writing `import platform` under that name would rebind it. The plan imports the module as `_host_platform` and passes the existing `platform` string, which is `sys.platform` as read at import. No `import sys` line is added (C-2).
- **R-2. Placement.** The guard goes at the top of the file, after line 1, not directly above `if is_on_mac_os:`. The unit asks for "above line 8", and both places satisfy it. The top placement leaves eight unchanged lines (original lines 2 to 9) between this insertion and BMX-16's insertion, so the two merge cleanly in either order (section 8).
- **R-3. One extra test.** Criteria AC1 and AC2 cover the helper, and AC3 covers the text of the call. Only an import runs the call. `test_intel_mac_import_raises_through_init` runs `import airllm` in a child process with `sys.platform` and `platform.machine` replaced before the import. It runs the real call on Linux with mocks and changes nothing in the test process. This matches `modules/mlx-platform.md`, which forbids a global patch in the test process. The child is a fresh process, and MTC-02 uses the same pattern.
- **R-4. The arm64 path is not run on Linux.** The child patch works for the Intel case only, because the guard raises before any third-party import (C-8). MXP-05 has no criterion for the arm64 darwin branch, and DAM-01 runs it on the host.
- **R-5. Message wording.** The words and the check command come from the unit. The sentence is the planner's. DAM-05 records the real text on the Mac.
- **R-6. Top-level import in the test file.** `from airllm._platform_guard import check_macos_arch` sits at column 0, as the unit writes it. That makes the MXP-01 rule (C-5) ignore the file on a Mac without mlx, where importing `airllm` would fail. That is the intended result.

## 7. Review parts

One part; the plan is small.

- **Part 1 — guard, call and tests.** Steps 1 to 9. Tests: AC1 `test_intel_mac_raises`, AC2 `test_supported_hosts_pass`, AC3 `test_init_calls_guard`, AC4 the `import airllm` command, and the extra test `test_intel_mac_import_raises_through_init` (R-3). The reviewer checks: the `__init__.py` diff is five added lines after line 1 and nothing else (C-9); `_platform_guard.py` has no import; the four test functions match section 5; the three mutations of step 6 fail as stated (C-7).

## 8. Agreement with the other units

The shared file is `air_llm/airllm/__init__.py`, in the order MXP-05, then BMX-16, then MTC-02.

- **BMX-16** (blocked by MXP-05). Its change is one import line, `from .bonsai_mlx.model import AirLLMBonsaiMlx`, inside the darwin branch (its Scope). Its "lines 8 to 10" are lines 13 to 15 now (C-12). Its test `test_darwin_branch_exports_class` checks that the line sits between `if is_on_mac_os:` and `else:`. In either merge order the hunks are separated by original lines 2 to 9, which are unchanged, so git merges them without a conflict. The final file is the same either way: the guard above the darwin `if`, and the Bonsai import inside it. `test_init_calls_guard` still holds. The BMX-16 line contains neither `check_macos_arch(` nor `from .airllm_llama_mlx import`, so both counts stay at one.
- **MTC-02** (blocked by BMX-16 and MXP-05). Its change is that both branches call `export_torch_classes(globals(), __name__)`, and the guard stays. Its test `test_both_branches_call_the_export` looks for that call, not for ours, and this plan's tests do not look for it. Its last criterion runs `tests/test_platform_guard.py`; after MTC-02 the file still has one `check_macos_arch(` line above one `from .airllm_llama_mlx import` line, and the child test still raises at the guard, before either branch runs, so all four tests keep passing. Its subprocess test `test_darwin_branch_imports_torch_classes` cannot pass on Linux as written (C-8). The cause is the darwin branch's third-party imports under a patched `sys.platform`, not the guard: with machine `arm64` the guard returns. See OP-2.
- **MTC-05** changes `auto_model.py` only. It is blocked by BMX-16, MTC-02 and MTC-03. No file is shared with this plan.

Other units:

- **DAM-01 step 5** needs the guard to pass on arm64. AC2 pins `("darwin", "arm64")`.
- **DAM-05** needs the `ImportError` text to contain `Intel` and `Rosetta`. AC1 pins both words.
- **BMX-18** (demo gate) runs `tests/test_platform_guard.py` offline as part of its closure. This plan's file passes offline (C-6).
- **MXP-01** (done). The conftest rule ignores the new file on a Mac without mlx (C-5). That is consistent with MXP-01.
- **Wave 0** (MXP-02, MXP-03, MXP-04, MXP-08, LMX-07, MTC-01, MTC-06, MTC-07). None of their Files lists contains one of the three paths (grep of `units/*.md`). `setup.py`, `README.md` and `conftest.py` are not touched here.
- **BMX-12** (done at `03b5ac4`). It changes `sampling.py` and its test only (C-11). No overlap.
- **Line numbers** in BMX-16 (line 25) and MTC-02 (lines 16 and 19) are stale by five lines after this change (C-12). This plan does not edit them (OP-1).

## 9. Open points

- **OP-1. Stale line numbers.** BMX-16 and MTC-02 cite line numbers of the file before this change. Their planners should anchor on content: `if is_on_mac_os:` and `else:`. The plan works either way. Revision (2026-12-01): no unit was changed. The cited numbers are in BMX-16 Scope (line 25, "lines 8 to 10") and MTC-02 Scope (line 19, "lines 14 to 47"; its line 16 is in Why). Loosening them fails the first YAGNI test: they are not in the way of this plan, whose steps, tests and merge with BMX-16 do not depend on them. BMX-16's and MTC-02's planners re-read the file and correct the numbers there (the post-change values are in C-9 and C-12).
- **OP-2. MTC-02's subprocess test on Linux.** `test_darwin_branch_imports_torch_classes` sets `sys.platform` to `darwin`, with machine `arm64`, and imports `airllm`. On Linux that fails in the imports of `urllib.request`, `psutil` and `transformers` (C-8), even with those modules preloaded. Its planner needs another mock design, or the arm64 darwin import moves to DAM-10. Revision (2026-12-01): no unit was changed. The failure exists with or without this plan (the guard returns for `arm64`), so it is not in the way of this plan (first YAGNI test fails), and the remedy changes an acceptance criterion of MTC-02, which a revision may not do. Left for MTC-02's planner. Nothing in this plan changes.
- **OP-3. Rosetta value.** A1 is assumed. DAM-05 step 1 is the check.
- **OP-4. Message wording.** The sentence is the planner's (R-5). If the owner wants other wording, the words in AC1 remain the criterion.
- **OP-5. macOS job.** A2 and A3 are not run here. The first real runs are DAM-01 and DAM-08.

## 10. Summary of checked and assumed

Checked by running, in `/tmp` copies at `b2bab6c`: the proposed tests pass (4 passed, C-6); `import airllm` works on Linux (C-6); the full offline suite passes with the change (182 passed, 8 skipped, 0 failed, C-6); three mutations make the tests fail (C-7); and the `sys.platform` patch fails in the darwin branch, not at the guard (C-8). Checked by reading and grep: the file (C-2), the host (C-3), the conftest rule (C-5), the diff shape (C-9), the `blocked_by` lists (C-10), the other plans and units (C-11), the line numbers (C-12), and the docs (2.2). Assumed, not run (2.3): the Rosetta and Intel value (A1), the macOS job (A2), and the darwin branch on a real Mac (A3).
