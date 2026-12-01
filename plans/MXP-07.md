---
id: MXP-07
title: "Add the macOS arm64 test workflow"
unit: units/MXP-07-ci-macos-workflow.md
module: mlx-platform
phase: phase:ci
milestone: M5
based_on: c223b10
status: planned
---

# MXP-07 — Plan: macOS arm64 test workflow

This plan implements `units/MXP-07-ci-macos-workflow.md`. It adds two new files: the workflow `.github/workflows/tests-macos.yml` and the test `air_llm/tests/test_ci_workflow_macos.py`. No other file changes. The plan was written on `d0aacda` and revised on `c223b10` (the tree was clean; MXP-06 and BMX-21 are being implemented in their own worktrees).

In this plan **T** is the command of `units/README.md` ("The check command"), with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Triggers `pull_request` and `push` to `main`. One job, `runs-on: macos-14`, Python `3.12`. | Unit, Scope |
| D2 | `permissions: contents: read`, set once at the top of the file. | Unit, Scope; the same choice as MXP-06 (its R-2) |
| D3 | The first step after checkout and setup-python prints `platform.machine()` and fails unless the value is `arm64`. | Unit, Scope; DAM-08 AC2 needs the printed `arm64`; A10 (`units/README.md` line 245) |
| D4 | The install list is the one of `units/README.md` "The Linux venv" (lines 89 to 92), with `"mlx[cpu]==0.32.5"`, without `--extra-index-url`. Torch comes from PyPI. | Unit, Scope; C4; C5 |
| D5 | The installer is `python -m pip`, not `uv`. | Planner's choice (R-1). Same as MXP-06 (its D4, planned) |
| D6 | The test step runs `cd air_llm && python -m pytest tests -q -p no:cacheprovider` with `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` set to `"1"` in its `env`. | Unit, Scope; command T |
| D7 | The test step prints the MLX default device on its first line, before the pytest command. It adds no step. | Planner's choice (R-2). Needed by DAM-08 AC3; see C8 |
| D8 | The last step is named exactly `declared-dependencies`: a non-editable `pip install ./air_llm` into `$RUNNER_TEMP/p1`, then `import mlx.core, psutil, numpy` in that venv. No install line of this step names `mlx`. | Unit, Scope and Decisions (second bullet); marker of MXP-04 (C2) |
| D9 | `pip install -e` appears nowhere in the file. | Unit, Decisions (first bullet); `units/README.md` "The Linux venv" |
| D10 | Actions `actions/checkout@v4` and `actions/setup-python@v5`. | `.github/workflows/release.yml` lines 29 and 31 (C3) |
| D11 | The workflow `name:` is `Tests (macOS arm64)`, not `Tests (Linux)`. | MXP-06 plan, R-10 and section 8 (planned); its worktree file `tests-linux.yml` has `name: Tests (Linux)` |
| D12 | The test reads `tests-macos.yml` by name, from its own location (`__file__`). It does not glob `.github/workflows/`. | MXP-06 plan, R-5 and R-6 (planned); its worktree test reads `tests-linux.yml` by name from `__file__` |
| D13 | The test imports only `pytest` and `yaml` (`importorskip`), never `airllm`. So the conftest guard does not ignore it. | Unit, Files; `modules/mlx-platform.md`, "Testing principles"; `air_llm/tests/conftest.py` lines 20 to 22 and 32 (C8) |
| D14 | No `${{ ... }}` expression and no secret in the workflow. | Read, as MXP-06 C-16 (C9) |
| D15 | Nothing is committed, pushed or installed. The orchestrator commits. | Task instructions; `units/README.md` |

## 2. Facts checked and assumed

### 2.1 Checked

- **C1** `.github/workflows/` holds `release.yml` and `star-history.yml` only (`ls -la`). Neither `tests-macos.yml` nor `test_ci_workflow_macos.py` exists. `tests-linux.yml` is absent at `c223b10` (MXP-06 is not merged; its worktree `unit/MXP-06` at `85c4a2e` has it, and its test `test_ci_workflow_linux.py` line 9 reads only `tests-linux.yml`, from `__file__`).
- **C2** `air_llm/setup.py` line 40 is `'mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"'`; lines 41 and 42 are `'psutil'` and `'numpy'` (`cat -n`). MXP-04 is merged: `air_llm/tests/test_setup_requirements.py` exists, and `plans/MXP-04.md` has `status: done`.
- **C3** `.github/workflows/release.yml`: line 27 `runs-on: ubuntu-latest`, line 29 `actions/checkout@v4`, line 31 `actions/setup-python@v5`.
- **C4** `units/README.md` lines 89 to 92 hold the install command. The package list is `"mlx[cpu]==0.32.5" numpy safetensors pytest "torch>=2.4" "transformers>=4.49,<6" "accelerate>=1.0" huggingface-hub scipy sentencepiece tqdm psutil tokenizers pyyaml`, and the index is `--extra-index-url https://download.pytorch.org/whl/cpu`.
- **C5** Metadata of `mlx` 0.32.5 in the venv, read from `mlx-0.32.5.dist-info/METADATA` (nothing installed): `Requires-Dist: mlx-metal==0.32.5; platform_system == "Darwin"` and `Requires-Dist: mlx-cpu==0.32.5; platform_system == "Linux" and extra == "cpu"`. So on macOS, `mlx[cpu]==0.32.5` gives `mlx` with `mlx-metal`, and the `cpu` extra adds nothing. This confirms the unit's CHECKED claim for the same version.
- **C6** The venv `$HOME/.venvs/airllm-bonsai` (Python 3.12): `"$VENV/bin/python" -I -c "import yaml, pytest"` works (PyYAML 6.0.4 from `pyyaml-6.0.4.dist-info`, pytest 9.2.0). So the new tests are not skipped here.
- **C7** Probe P-M, in `/tmp` copies, with the venv Python, on the candidate text of section 4, steps 2 and 3. The candidate gives `3 passed`. Six mutations were run on the candidate: M1, M3, M5, M6 and M7 each give `1 failed, 2 passed`, with the failing test in section 5. Reviser, at `c223b10`, with the text of steps 2 and 3 extracted from this plan into a `/tmp` copy (deleted afterwards): `3 passed`; AC1 and AC2 alone each `1 passed`; all seven mutations M1 to M7 each give `1 failed, 2 passed`, with the failing test named in step 6.
- **C8** `air_llm/tests/conftest.py` lines 20 to 22: `modules_to_ignore` returns `[]` when `platform != "darwin" or has_mlx`. Otherwise it lists every `test_*.py` that imports `airllm` (line 32 applies it). So a macOS run without MLX would skip those files and still exit 0 with fewer tests. The macOS job installs MLX, so this happens only when the install fails. D7 turns that case into a failed step.
- **C9** The candidate workflow has no `${{`, no `secrets`, and no input from a pull request in `run:`. Read by eye.
- **C10** `units/MXP-07-ci-macos-workflow.md` front matter: `blocked_by: [MXP-01, MXP-02, MXP-03, MXP-04]`, `unblocks: [DAM-01, DAM-08]`, `parallel_with` the wave-1 units and MXP-06. This matches `units/README.md` line 148 (wave 1). The unit file has no change note. Its last change is `a2a4339`, which rewrote `parallel_with` and added DAM-01 to `unblocks`. `plans/DECISIONS.md` has no entry for MXP-07.
- **C11** The grep for `tests-macos` and `test_ci_workflow_macos` over `units/`, `plans/`, `modules/`, `docs/` and `README.md` finds the MXP-07 unit, this plan, and the text of `plans/MXP-06.md` (its C-13 and section 8, which name this file). No unit lists either path in its Files, and no row of "Files that more than one unit changes" (`units/README.md` lines 163 to 185) names either path. The grep is repeated in step 0.
- **C12** `units/DAM-08-first-ci-runs.md`: `blocked_by: [MXP-06, MXP-07]` (line 8); its `ci-remote` criteria are on lines 33 to 35; A10 is on line 29. `units/DAM-01-apple-host-and-suite.md` line 8 is blocked by MXP-06 and MXP-07. Its step 1 (line 21) installs the list "without the `--extra-index-url` line" and proves P1 with `/tmp/p1/bin/pip install ./air_llm` and `import mlx.core, psutil, numpy`. That is the same check as D8.
- **C13** Doc rows: `docs/apple-silicon-limitations.md` line 256 (P10: "Add a CI job on an arm64 macOS runner. Run the tests from `air_llm/`."), line 247 (P1). `docs/apple-silicon-review.md` section 2: "Nothing was run on Apple silicon." Line 44: `mlx` 0.32.5 needs macOS 14.0 or later, which matches `macos-14`.
- **C14** `scripts/` is in the repository (`apple_silicon_check.py`, `bonsai_check.py`, ...). `tests/test_bonsai_check_script.py` needs `scripts/bonsai_check.py` (MXP-06 C-9). The runner checks out the whole repository, so the file is there.
- **C15** `HEAD` is `c223b10` (revision; the draft was written on `d0aacda`). The MXP-07 unit file has not changed since `a2a4339` (`git log`).

### 2.2 Read from the docs, not run

- P1 and P10 (C13). Nothing in this plan depends on the other doc rows.

### 2.3 Assumed

- **A10** `macos-14` is an arm64 runner (`units/README.md` line 245). The arm64 step fails first if it is not. Not run.
- **A-M1** On macOS 14 arm64 with CPython 3.12, `"mlx[cpu]==0.32.5"` installs `mlx` 0.32.5 and `mlx-metal` 0.32.5 (the markers are C5; the wheels are not checked). Not run.
- **A-M2** CPython 3.12 macOS arm64 wheels exist for `numpy`, `psutil`, `safetensors`, `sentencepiece`, `tokenizers`, `scipy`, `pyyaml`, `accelerate`, `transformers`, and PyPI `torch>=2.4`. Not run. A failed install is a DAM-08 finding.
- **A-M3** `actions/setup-python@v5` with `"3.12"` gives an arm64 Python on `macos-14` that accepts `pip install` (not an externally managed system Python). Not run.
- **A-M4** `pip install ./air_llm` builds from `setup.py` (no `pyproject.toml`, as in MXP-04 C2). It may leave `build/` and `*.egg-info` in the checkout. The step is last, so the test step is not affected. Not run.
- **A-M5** GitHub skips a step after a failed step (default `if: success()`). So `declared-dependencies` does not run in a red run. Not run.
- **A-M6** `mx.default_device()` on the runner prints `gpu` when Metal is exposed and `cpu` otherwise. DAM-08 AC3 records which. Not run.

## 3. Files to change

1. `.github/workflows/tests-macos.yml` (new). Step 2.
2. `air_llm/tests/test_ci_workflow_macos.py` (new). Step 3.

Not changed: every other file. In particular `.github/workflows/release.yml`, `.github/workflows/tests-linux.yml` (MXP-06), `air_llm/setup.py`, `air_llm/tests/conftest.py`, `units/*`, `modules/*`, `docs/*`, `plans/DECISIONS.md`, `plans/QUEUE.md`, and `README.md`.

## 4. Procedure

Run from the repository root `/Users/bbartolome/workspace/airllm`. Other agents work in the same tree; touch only the two files of section 3.

**Step 0. Preconditions.** Stop and report if one fails.

- `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`; `test -x "$VENV/bin/python"`; `"$VENV/bin/python" -I -c "import yaml, pytest"` exits 0.
- `git status --short > /tmp/mxp07-before.txt`. This is the baseline for step 7.
- `grep -c 'platform_machine == "arm64"' air_llm/setup.py` prints `1` (MXP-04 is merged, C2).
- `test ! -e .github/workflows/tests-macos.yml` and `test ! -e air_llm/tests/test_ci_workflow_macos.py` both succeed.
- `grep -rl "tests-macos\|test_ci_workflow_macos" units` lists only the MXP-07 unit (C11). Mentions in `plans/` (this plan, `plans/MXP-06.md`, the orchestrator's files) are not a stop condition.

**Step 1. Baseline in a copy.** The copy is HEAD without `.models/`, which is how CI sees the repository (MXP-06 OP-6).

```bash
VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"
D=$(mktemp -d /tmp/mxp07-base.XXXXXX)
cd /Users/bbartolome/workspace/airllm && git archive HEAD air_llm scripts .github | tar -x -C "$D"
cd "$D/air_llm" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests; echo "exit=$?"
```

Keep the last line (the counts) and `exit=`. Any failure belongs to another unit; record it. Do not delete `$D` yet, and keep its path (run step 5 in the same shell, or note the path): step 5 adds the two new files to this copy.

**Step 2. Create `.github/workflows/tests-macos.yml`** with exactly this content:

```yaml
name: Tests (macOS arm64)

# Runs the test suite on an arm64 macOS runner with the real MLX (Metal backend), offline.
# The install list is the Linux venv list of units/README.md without the extra index: on
# macOS mlx[cpu] resolves to mlx with mlx-metal. The first run on GitHub is DAM-08.

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  test:
    runs-on: macos-14
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Fail unless the runner is arm64
        run: |
          m=$(python -c "import platform; print(platform.machine())")
          echo "$m"
          test "$m" = arm64

      - name: Install the test dependencies
        run: |
          python -m pip install \
            "mlx[cpu]==0.32.5" numpy safetensors pytest \
            "torch>=2.4" "transformers>=4.49,<6" "accelerate>=1.0" huggingface-hub scipy \
            sentencepiece tqdm psutil tokenizers pyyaml

      - name: Run the test suite
        env:
          HF_HUB_OFFLINE: "1"
          TRANSFORMERS_OFFLINE: "1"
        run: |
          python -c "import mlx.core as mx; print('mlx default device:', mx.default_device())"
          cd air_llm && python -m pytest tests -q -p no:cacheprovider

      - name: declared-dependencies
        run: |
          python -m venv "$RUNNER_TEMP/p1"
          "$RUNNER_TEMP/p1/bin/pip" install ./air_llm
          "$RUNNER_TEMP/p1/bin/python" -c "import mlx.core, psutil, numpy"
```

The key `on:` stays unquoted (PyYAML reads it as `True`, as in MXP-06 C-6). `"1"` stays quoted, because the test compares strings.

**Step 3. Create `air_llm/tests/test_ci_workflow_macos.py`** with exactly this content:

```python
"""The macOS CI workflow is parsed here, not run. Its first run on GitHub is DAM-08 (MXP-07)."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "tests-macos.yml"


def _load():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps(data):
    (job,) = data["jobs"].values()
    return job["steps"]


def _run_texts(data):
    return [s.get("run", "") for s in _steps(data)]


def _test_step(data):
    steps = [s for s in _steps(data) if "python -m pytest tests" in s.get("run", "")]
    assert len(steps) == 1
    return steps[0]


def test_macos_workflow_parses():
    data = _load()
    assert len(data["jobs"]) == 1
    (job,) = data["jobs"].values()
    assert job["runs-on"].startswith("macos-")
    assert any("platform.machine()" in t and "arm64" in t for t in _run_texts(data))
    assert not any("pip install -e" in t for t in _run_texts(data))
    _test_step(data)


def test_declared_dependencies_step():
    data = _load()
    steps = [s for s in _steps(data) if "install ./air_llm" in s.get("run", "")]
    assert len(steps) == 1
    step, text = steps[0], steps[0]["run"]
    assert step["name"] == "declared-dependencies"
    assert 'pip" install ./air_llm' in text or "pip install ./air_llm" in text
    assert "RUNNER_TEMP" in text
    assert "import mlx.core" in text
    install_lines = [line for line in text.splitlines() if "install" in line]
    assert not any("mlx" in line for line in install_lines)


def test_macos_triggers_permissions_and_offline_variables():
    data = _load()
    triggers = data[True]  # PyYAML reads the key `on` as the boolean True (YAML 1.1)
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert data["permissions"] == {"contents": "read"}
    env = _test_step(data)["env"]
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
```

**Step 4. Run the new file with T.**

```bash
cd /Users/bbartolome/workspace/airllm/air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests/test_ci_workflow_macos.py
```

Expected: `3 passed`, and no `SKIPPED` line. A skip would mean that `yaml` is missing from the venv.

**Step 5. Full suite after the change, in a copy.** Repeat step 1 with the two new files copied into `$D`:

```bash
cp /Users/bbartolome/workspace/airllm/.github/workflows/tests-macos.yml "$D/.github/workflows/"
cp /Users/bbartolome/workspace/airllm/air_llm/tests/test_ci_workflow_macos.py "$D/air_llm/tests/"
cd "$D/air_llm" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests; echo "exit=$?"
rm -rf "$D"
```

Expected: `exit=0` or the same failures as step 1. The failed count equals step 1, and the passed count is 3 higher.

**Step 6. Mutation checks, outside the repository.** Each mutation runs in a fresh copy of the two new files, which is then deleted. The mutation lines are the ones of probe P-M (C7).

```bash
VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"
REPO=/Users/bbartolome/workspace/airllm
mut() {
  M=$(mktemp -d /tmp/mxp07-mut.XXXXXX)
  mkdir -p "$M/.github/workflows" "$M/air_llm/tests"
  cp "$REPO/.github/workflows/tests-macos.yml" "$M/.github/workflows/"
  cp "$REPO/air_llm/tests/test_ci_workflow_macos.py" "$M/air_llm/tests/"
  sed -i "$1" "$M/.github/workflows/tests-macos.yml"
  (cd "$M/air_llm" && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rf tests/test_ci_workflow_macos.py | grep -E "^FAILED|passed|failed")
  rm -rf "$M"
}
mut 's/runs-on: macos-14/runs-on: ubuntu-latest/'            # M1
mut 's/python -m pip install/python -m pip install -e air_llm/'  # M2
mut 's/platform.machine()/platform.processor()/'              # M3
mut 's|pip" install ./air_llm|pip" install ./air_llm mlx|'    # M4
mut 's/import mlx.core, psutil, numpy/import psutil, numpy/'  # M5
mut 's/HF_HUB_OFFLINE: "1"/HF_HUB_OFFLINE: 1/'                # M6
mut 's/name: declared-dependencies/name: deps/'               # M7
```

Expected: each line prints `1 failed, 2 passed`. The `FAILED` line names: M1, M2 and M3 `test_macos_workflow_parses`; M4, M5 and M7 `test_declared_dependencies_step`; M6 `test_macos_triggers_permissions_and_offline_variables`.

**Step 7. Check the tree.** `git status --short` must equal `/tmp/mxp07-before.txt` plus exactly two lines: `?? .github/workflows/tests-macos.yml` and `?? air_llm/tests/test_ci_workflow_macos.py`. No cache or bytecode file may appear (`PYTHONDONTWRITEBYTECODE=1`, `-p no:cacheprovider`).

**Step 8. Hand over.** The implementer does not commit or push. The orchestrator commits the two files. The first GitHub run is DAM-08.

**Step 9. Host checks, outside this unit.** On the Mac, DAM-01 step 1 runs the same non-editable install into `/tmp/p1` (C12). On GitHub, DAM-08 runs this workflow. This unit does not wait for either.

## 5. One test for each acceptance criterion

All commands use **T**.

| # | Tag | Command | Expected | Test | Probe P-M (C7) |
|---|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_ci_workflow_macos.py::test_macos_workflow_parses` | `1 passed` | `test_macos_workflow_parses`: one job; `runs-on` starts with `macos-`; a step whose `run` contains `platform.machine()` and `arm64`; no `run` contains `pip install -e`; exactly one step contains `python -m pytest tests` | Candidate: passed. M1 (`ubuntu-latest`): FAILED. M3 (`platform.processor()`): FAILED. M2 (`-e`): FAILED |
| AC2 | `linux-local` | `T tests/test_ci_workflow_macos.py::test_declared_dependencies_step` | `1 passed` | `test_declared_dependencies_step`: one step whose `run` contains `install ./air_llm`, named `declared-dependencies`; the text contains `pip install ./air_llm` (or `pip" install ./air_llm`), `RUNNER_TEMP` and `import mlx.core`; no line with `install` contains `mlx` | Candidate: passed. M4 (`mlx` named in the install): FAILED. M5 (no `import mlx.core`): FAILED. M7 (step renamed): FAILED |
| extra | `linux-local` | `T tests/test_ci_workflow_macos.py::test_macos_triggers_permissions_and_offline_variables` | `1 passed` | Triggers; top-level `permissions`; `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` both `"1"` in the test step's `env` (R-5, not a criterion) | M6 (unquoted `1`): FAILED |

The whole file, `T tests/test_ci_workflow_macos.py`, gives `3 passed` on the candidate (C7).

**ci-remote criteria (not run here).** MXP-07 has none. The checks in `units/DAM-08-first-ci-runs.md` that depend on this file are not run here: AC2 (the macOS run is green, the arm64 step printed `arm64`, the summary line is recorded) and AC3 (the device is recorded, from the `mlx default device:` line of D7). The Linux run is DAM-08 AC1, which belongs to MXP-06.

## 6. Decisions taken by the planner

- **R-1. pip, not uv (D5).** The runner has pip from `setup-python`. The package set is the one of `units/README.md`. MXP-06 makes the same choice (its D4, planned). If MXP-06 changes its installer, this file changes with it.
- **R-2. The device line (D7).** The unit's Scope lists the test command without it. The line is added to the same step, not as a new step. Two reasons. DAM-08 AC3 asks which device the tests ran on, and nothing in the unit records it. And on macOS a missing MLX makes conftest skip the `airllm` tests with exit 0 (C8); the line fails the step first. The owner may remove it; then DAM-08 AC3 needs another source (OP-1).
- **R-3. The arm64 step.** It is a separate step named "Fail unless the runner is arm64" and it prints the value, so the DAM-08 log shows `arm64`. It runs before the install, because MLX is not yet installed at that point.
- **R-4. The name `declared-dependencies`.** The unit gives the name, so the test asserts it (an extra assertion in AC2).
- **R-5. Extra test.** `test_macos_triggers_permissions_and_offline_variables` covers the triggers, permissions and the offline variables of the unit's Scope, which no criterion checks. It mirrors MXP-06 R-7.
- **R-6. The step lookup.** A helper asserts that exactly one step contains `python -m pytest tests`, so AC1 cannot pass on a file with two test steps.
- **R-7. The last step runs by default.** No `if: always()`. A red test run skips the P1 check (A-M5, OP-5). DAM-01 runs the same check on the Mac.
- **R-8. Nothing else.** No timeout, cache, matrix, coverage, pinned SHA or concurrency (unit, Out of scope; MXP-06 R-9).
- **R-9. Baseline and suite in a copy.** Steps 1 and 5 use `git archive HEAD` without `.models/`, which matches CI (MXP-06 OP-6). The copy does not include other agents' uncommitted changes, which is intended.

## 7. Review parts

One part. The change is two new files.

- **Part 1** (the whole plan). Steps 0 to 9; tests AC1 `test_macos_workflow_parses`, AC2 `test_declared_dependencies_step`, and the extra test `test_macos_triggers_permissions_and_offline_variables`. The reviewer checks: the two files match steps 2 and 3, character for character; `git status --short` matches step 7; AC1, AC2 and the extra test pass alone and together (step 4); the full suite in the copy has the same failed count and 3 more passed (step 5); M1 to M7 each fail as stated (step 6); D3, D7 and D8 are in the file as written.

## 8. Agreement with the other units

- **MXP-06** (planned plan `plans/MXP-06.md`, being implemented in worktree `unit/MXP-06`; its unit is blocked by MXP-01 to MXP-03). Its change: it adds `.github/workflows/tests-linux.yml` (`name: Tests (Linux)`, `runs-on: ubuntu-latest`, `python -m pip install` of the list with the CPU index, the same test command and offline variables) and `air_llm/tests/test_ci_workflow_linux.py`, which reads only `tests-linux.yml` by name (its R-5 and R-6). It changes no file of this plan (C1, C11). The two units do not block each other. Both are in wave 1 and list each other in `parallel_with`. Both correct in either merge order:
  - MXP-06 first: the macOS job checks out `tests-linux.yml`, so `test_ci_workflow_linux.py` runs there too. It reads a file and does not depend on the platform, so it passes. This plan's test reads only its own file.
  - MXP-07 first: the Linux job collects `test_ci_workflow_macos.py`. It reads a file and imports no `airllm`, so it passes there. MXP-06's test then reads only its own file.
  - Neither test globs `.github/workflows/`, and the workflow names differ (D11, D12).
  - The two install lists are the same except for the CPU index line, which only MXP-06 has. A change to the list must change `units/README.md` and both files (MXP-06 OP-5). No test compares them (OP-3).
- **DAM-08** (blocked by MXP-06 and MXP-07, `ci-remote`). AC2 needs the macOS run green, `arm64` printed by the arm64 step (D3), and the summary line. AC3 needs the device, from the line of D7. This plan produces both.
- **DAM-01** (blocked by MXP-06 and MXP-07). Its P1 check (C12) is the same command as the `declared-dependencies` step (D8). Agreement: yes.
- **MXP-04** (`plans/MXP-04.md`, done). Its section 8 and its A-P3 say that the macOS list resolves `mlx` 0.32.5 and that `declared-dependencies` imports `mlx.core`, `psutil` and `numpy`. D4 and D8 do that. Agreement: yes.
- **MXP-01 and MXP-03** (conftest guard; offline suite). The macOS job relies on the guard as it is (C8). Agreement: yes.

## 9. Open points

- **OP-1. The device line (R-2).** A planner's choice that the unit does not list. If the owner removes it, DAM-08 AC3 has no source in the workflow. Decision: keep it.
- **OP-2. A silent skip.** Without MLX, conftest skips the `airllm` tests and pytest still exits 0 (C8). D7 fails the step at the device line. DAM-08 should also compare the summary count with the Linux run's count. Decision: keep both checks.
- **OP-3. The install list is in three places.** `units/README.md`, `tests-linux.yml` and `tests-macos.yml`. No test compares them. A comparison test would read the Linux file, which exists only after MXP-06, so it would depend on merge order. Decision: no such test.
- **OP-4. Cost and residue.** The `declared-dependencies` step installs torch a second time into a throwaway venv, and it may leave build residue in the checkout (A-M4). The job has no timeout (R-8). The step is last. Decision: none.
- **OP-5. A red run.** `declared-dependencies` does not run after a failed test step (A-M5). P1 is then proven only by DAM-01 on the Mac. Decision: default `if`.
- **OP-6. The runner.** `macos-14` as an arm64 runner, and the macOS wheels of `mlx` 0.32.5 and `mlx-metal` (A10, A-M1, A-M2). The first run is DAM-08; the arm64 step fails first if the label is wrong.
- **OP-7. Stale queue.** `plans/QUEUE.md` line 45 says MXP-04 is not done, but `plans/MXP-04.md` has `status: done`. The file belongs to the orchestrator and is not changed here.

## 10. Summary of checked and assumed

- **Checked by reading**: `.github/workflows/` (C1), `air_llm/setup.py` lines 40 to 42 (C2), `release.yml` lines 27, 29, 31 (C3), `units/README.md` lines 89 to 92 (C4), `conftest.py` lines 20 to 22 and 32 (C8), the MXP-07 unit front matter and history (C10), the grep of other files (C11), DAM-01 and DAM-08 lines (C12), the doc rows and review lines (C13), `scripts/` (C14), `HEAD` and the unit file history (C15), and the MXP-06 plan (R-5, R-6, R-10, D4, section 8).
- **Checked by reading metadata and running**: the `mlx` 0.32.5 metadata in the venv, read from `dist-info` with nothing installed (C5); the venv import of `yaml` and `pytest` with `-I` (C6); probe P-M in `/tmp` (C7): candidate `3 passed`, six mutations as stated.
- **Assumed, not run**: A10 (`macos-14` is arm64), A-M1 (the macOS resolution of `mlx[cpu]==0.32.5`), A-M2 (macOS wheels), A-M3 (setup-python on macOS), A-M4 (the in-tree build), A-M5 (skipped steps), A-M6 (the device value on the runner).
- **Open**: OP-1 to OP-7.
