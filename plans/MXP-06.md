---
id: MXP-06
title: "Add the Linux test workflow with mlx[cpu]"
unit: units/MXP-06-ci-linux-workflow.md
module: mlx-platform
phase: phase:ci
milestone: M5
based_on: 0be01b8
status: planned
---

# MXP-06 — Plan: Linux test workflow

This plan implements `units/MXP-06-ci-linux-workflow.md`. It adds two new files: the workflow `.github/workflows/tests-linux.yml` and the test `air_llm/tests/test_ci_workflow_linux.py`. No other file changes. The plan was written on `899b7f8` and revised on `0be01b8` (reviser's checks are marked "at `0be01b8`"). When the reviser checked, the tree had one uncommitted change of another unit (`plans/MXP-08.md`); this plan does not touch it, nor `plans/BMX-21.md`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | A separate workflow file. `release.yml` is not changed. | Unit, Decisions, first bullet; `.github/workflows/release.yml` lines 11 to 13 (the publish job is environment-gated) |
| D2 | Triggers `pull_request` and `push` to `main`. One job on `ubuntu-latest`, Python `3.12`. | Unit, Scope |
| D3 | The install step lists exactly the Linux venv packages of `units/README.md`, `mlx[cpu]==0.32.5` included, and the PyTorch CPU index. | Unit, Scope and Decisions (second bullet); `units/README.md` "The Linux venv", lines 86 to 92; C-4 |
| D4 | The installer is `python -m pip`, not `uv`. The package set is the same; only the resolver differs. | This plan (R-1). The unit names the packages, not the tool |
| D5 | Action versions `actions/checkout@v4` and `actions/setup-python@v5`. | Unit, Decisions, third bullet; `release.yml` lines 29 and 31; C-2 |
| D6 | The test step runs `cd air_llm && python -m pytest tests -q -p no:cacheprovider` with `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` set to `"1"`. | Unit, Scope; command T in `units/README.md` lines 97 to 99 (`-p no:cacheprovider`) |
| D7 | `permissions: contents: read`, set once at the top of the file. | Unit, Scope; R-2 |
| D8 | No caching, matrix, coverage, timeout or concurrency. | Unit, Out of scope; R-9 |
| D9 | The test parses `tests-linux.yml` by name. It does not glob `.github/workflows/`. | R-6; needed for the merge order with MXP-07 (section 8) |
| D10 | The test file imports only `pytest` and `yaml`, not `airllm`. | Unit, Files; `modules/mlx-platform.md`, "Testing principles"; the ignore rule of `air_llm/tests/conftest.py` (MXP-01); C-18 |
| D11 | `yaml` is imported with `pytest.importorskip("yaml")`. PyYAML is in the install list. | Unit, Scope; `units/README.md` line 91 (`pyyaml`) |
| D12 | The workflow path is taken from the test file's own location, not from the working directory, because the suite runs from `air_llm/`. | R-5; C-17 |
| D13 | MXP-06 has no `ci-remote` criterion. Its first GitHub run is DAM-08. | Unit, Acceptance criteria (all `linux-local`); `plans/DECISIONS.md` OP9 (line 31); `units/DAM-08-first-ci-runs.md` |
| D14 | The workflow has no `${{ ... }}` expression and no secret. | C-16 |

## 2. Facts checked and assumed

The probe copies of section 2.1 were made under `/tmp`, outside the repository, and are removed after the planning run.

### 2.1 Checked

- **C-1** Starting state. HEAD was `899b7f8` for the planner and is `0be01b8` for the reviser; between them MXP-04 and BMX-19 were merged (`air_llm/setup.py`, `tests/test_setup_requirements.py`, `tests/test_bonsai_parity_mlx_vlm.py`), and no `.github/` file changed. MXP-01, MXP-02 and MXP-03 are committed and `status: done` in their plans. The tracked workflows are `release.yml` and `star-history.yml` only (`git ls-files .github`). At `0be01b8` one uncommitted change of another unit is in the tree (`plans/MXP-08.md`).
- **C-2** `release.yml`: `runs-on: ubuntu-latest` (line 27); `actions/checkout@v4` (line 29); `actions/setup-python@v5` (line 31); header comment on the environment gate (lines 11 to 13).
- **C-3** The venv `$HOME/.venvs/airllm-bonsai` exists on this host: Python 3.12.3, PyYAML 6.0.4, `mlx` 0.32.5, `platform.machine()` gives `aarch64`. The host is Linux on aarch64, not a Mac.
- **C-4** Install list. A script compared the package tokens and the index URL of the `uv pip install` command in `units/README.md` with the `pip install` step of the proposed workflow (section 4, step 2). Result: the same packages in the same order, and the same index (`same list and order: True`, `same index: True`).
- **C-5** Venv metadata: `pytest` requires `packaging>=24`, and `transformers` requires `packaging>=20.0`. So `packaging` comes with the Linux list, and the list needs no change for MXP-04 OP-1.
- **C-6** PyYAML (6.0.4) reads the top-level key `on:` as the boolean `True`. Probe: `yaml.safe_load` of an `on:` block gives the keys `[True, 'env']`. The test therefore reads `data[True]`.
- **C-7** Probe copy `/tmp/mxp06-probe.VKT4aG`, made with `git archive HEAD .github air_llm scripts` and the two proposed files (section 4, steps 2 and 3). The test file gives `3 passed`. Five mutations, each giving `1 failed, 2 passed`: (a) `HF_HUB_OFFLINE: 1` unquoted; (b) the `HF_HUB_OFFLINE` line removed; (c) `runs-on: macos-14`; (d) `mlx[cpu]==0.32.5` changed to `mlx==0.32.5`; (e) `branches: [dev]`. Restored: `3 passed`. Reviser, at `0be01b8`, with the AC1 assertion of step 3 as revised (it accepts `working-directory: air_llm` and reads the merged workflow, job and step `env`, as the criterion allows): (a) to (e) again each give `1 failed, 2 passed`; (f) `cd air_llm && ` removed from the test step gives `1 failed, 2 passed`; (g) the `cd` replaced by `working-directory: air_llm` gives `3 passed`; (h) `HF_HUB_OFFLINE` moved from the step `env` to a top-level `env` gives `3 passed`. PyYAML in the venv is 6.0.4.
- **C-8** Full suite in the same copy (planner, at `899b7f8`), offline, with the criterion-3 command and the venv Python: exit 0, last line `253 passed, 8 skipped, 5 subtests passed`, 140 s. The count includes the three new tests. The 8 skips are 6 real-pack tests (`BONSAI_PACK_DIR` absent) and 2 CUDA tests in `tests/test_compression.py` (MXP-02). Reviser, at `0be01b8`, same procedure (step 5): `exit=0`, last line `256 passed, 9 skipped, 5 subtests passed`, 146 s. The new skip is `tests/test_bonsai_parity_mlx_vlm.py` (`mlx_vlm` is not in the Linux list, so it skips in CI too); the new passes include `tests/test_setup_requirements.py` (MXP-04), whose top-level `packaging` import comes with pytest (C-5).
- **C-9** A first run of the copy without `scripts/` gave `9 failed, 244 passed`. Each failure names `scripts/bonsai_check.py` as missing (`tests/test_bonsai_check_script.py`). So `scripts/` belongs in the copy for criterion 3. CI checks out the whole repository, which includes `scripts/`.
- **C-10** The real pack is in the worktree (`.models/Ternary-Bonsai-2.5-27B-mlx-2bit`, git-ignored). A run in the worktree also runs the real-pack tests. CI has no pack. Criterion 3 is therefore run in a copy without `.models/`, to match CI (section 4, step 5).
- **C-11** Downstream blockers. `DAM-01` has `blocked_by` with MXP-06 and MXP-07. `DAM-08` has `blocked_by: [MXP-06, MXP-07]`, and its `ci-remote` criteria are on lines 33 to 35. MXP-06's `unblocks` (DAM-01, DAM-08) match these. Its `parallel_with` is wave 1 without itself (`units/README.md` line 148).
- **C-12** Unit history and decision log. The unit file has no change note. Its last edits are the `parallel_with` rewrite (`a2a4339`) and the addition of DAM-01 to `unblocks` (`0dc4a50`); both match `units/README.md`. No entry of `plans/DECISIONS.md` names MXP-06, except the usage-limit note on line 101.
- **C-13** MXP-07 unit: its Files are `.github/workflows/tests-macos.yml` and `air_llm/tests/test_ci_workflow_macos.py`. No file is shared with MXP-06. `plans/MXP-07.md` does not exist, so MXP-07 is not planned yet.
- **C-14** `plans/MXP-04.md` (status `planned`), Agreement, line 228: MXP-06 installs the Linux list, which already names `psutil` and `numpy`, and the new `mlx` entry is false on Linux, so the Linux list does not change. OP-1 of that plan (line 235) says the same for `packaging`. This agrees with C-5.
- **C-15** `plans/MXP-03.md` line 212 names MXP-06 as the last blocker of the offline suite check. That check is criterion 3 here (C-8).
- **C-16** The workflow text has no `${{ ... }}` expression, no secret and no untrusted input in `run:` or `env:`. The only inputs are the repository checkout and the public package index. Checked by reading the text against the workflow-edit warning of the security hook.
- **C-17** For `air_llm/tests/test_ci_workflow_linux.py`, `Path(__file__).resolve().parents[2]` is the repository root. The three tests pass in the probe copy (C-7), which has the same layout.
- **C-18** The new test does not import `airllm`. The ignore rule of `conftest.py` (`modules_to_ignore`) therefore does not list it on a Mac without mlx, and it runs on every OS. `tests/test_conftest_guards.py::test_ignore_list_matches_repo` checks a subset (line 33) and is unaffected.

### 2.2 Read from the docs, not run

- P10 and P11 (`docs/apple-silicon-limitations.md` lines 256 and 257).
- V1 (`units/README.md` line 209): `mlx` 0.32.5 has `manylinux_2_35` wheels for aarch64 and x86_64 (PyPI metadata, checked by an earlier planner). Not checked again here.
- A10 (`units/README.md` line 245): the label `ubuntu-latest` exists. Not run.

### 2.3 Assumed

- **A10** (existing). `ubuntu-latest` has glibc 2.35 or later, which the `manylinux_2_35` wheels need. The planning host has glibc 2.39 (`units/README.md` line 205), but the runner is another machine. Not run.
- **A-P1** (new). The runner is x86_64, and the probe ran on aarch64 (C-3). The `mlx[cpu]==0.32.5` x86_64 wheel exists (V1), but its import on x86_64 was not run here. DAM-08 is the first x86_64 run.
- **A-P2** (new). The PyTorch CPU index serves CPython 3.12 x86_64 wheels, and pip resolves the same packages that the local `uv` run used. Not run.
- **A-P3** (new). `actions/setup-python@v5` with `"3.12"` gives a Python on which `pip install` is allowed (not an externally managed system Python). Not run.
- **A-P4** (new). `pull_request:` with an empty value is valid GitHub syntax. Standard usage; DAM-08 checks it.

## 3. Files to change

1. `.github/workflows/tests-linux.yml` (new). Step 2.
2. `air_llm/tests/test_ci_workflow_linux.py` (new). Step 3.

Not changed: every other file. In particular `.github/workflows/release.yml`, `.github/workflows/star-history.yml`, `units/*`, `modules/*`, `docs/*`, `plans/DECISIONS.md`, `air_llm/setup.py`, `README.md` and `air_llm/tests/conftest.py`. `plans/MXP-06.md` is this plan, which the orchestrator commits. `plans/BMX-21.md` and `plans/MXP-08.md` (other units, revised by others) are not touched.

## 4. Procedure

Use `VENV=/Users/bbartolome/.venvs/airllm-bonsai` (or `$AIRLLM_VENV`).

**Step 1. Check the starting state.** `git ls-files .github/workflows` lists only `release.yml` and `star-history.yml`, and neither new path exists. If `units/README.md` changed, repeat C-4 and stop if the list differs from step 2. `git status --short` may show other units' files; it must not show the two paths of section 3 before step 2.

**Step 2. Create `.github/workflows/tests-linux.yml`** with exactly this content:

```yaml
name: Tests (Linux)

# Runs the test suite on Linux with the real MLX (CPU backend), offline.
# The install list is the Linux venv of units/README.md, so a green local run
# of the same command predicts this run. The first run on GitHub is DAM-08.

on:
  pull_request:
  push:
    branches: [main]

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"

      - name: Install the test dependencies
        run: |
          python -m pip install \
            "mlx[cpu]==0.32.5" numpy safetensors pytest \
            "torch>=2.4" "transformers>=4.49,<6" "accelerate>=1.0" huggingface-hub scipy \
            sentencepiece tqdm psutil tokenizers pyyaml \
            --extra-index-url https://download.pytorch.org/whl/cpu

      - name: Run the test suite
        env:
          HF_HUB_OFFLINE: "1"
          TRANSFORMERS_OFFLINE: "1"
        run: cd air_llm && python -m pytest tests -q -p no:cacheprovider
```

The key `on:` stays unquoted (C-6). `"1"` stays quoted, because the test compares strings (R-3).

**Step 3. Create `air_llm/tests/test_ci_workflow_linux.py`** with exactly this content:

```python
"""The Linux CI workflow is parsed here, not run. Its command is run by hand (MXP-06)."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "tests-linux.yml"


def _load():
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _test_step(data):
    (job,) = data["jobs"].values()
    steps = [s for s in job["steps"] if "python -m pytest tests" in s.get("run", "")]
    assert len(steps) == 1
    return steps[0]


def test_linux_workflow_parses():
    data = _load()
    assert len(data["jobs"]) == 1
    (job,) = data["jobs"].values()
    assert job["runs-on"] == "ubuntu-latest"
    step = _test_step(data)
    assert step.get("working-directory") == "air_llm" or "cd air_llm" in step["run"]
    env = {**data.get("env", {}), **job.get("env", {}), **step.get("env", {})}
    assert env.get("HF_HUB_OFFLINE") == "1"


def test_linux_install_list_has_mlx_cpu():
    data = _load()
    (job,) = data["jobs"].values()
    assert any("mlx[cpu]" in s.get("run", "") for s in job["steps"])


def test_linux_triggers_permissions_and_offline_variables():
    data = _load()
    triggers = data[True]  # PyYAML reads the key `on` as the boolean True (YAML 1.1)
    assert "pull_request" in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert data["permissions"] == {"contents": "read"}
    assert _test_step(data)["env"]["TRANSFORMERS_OFFLINE"] == "1"
```

**Step 4. Run the new test file in the worktree.**

```bash
cd /Users/bbartolome/workspace/airllm/air_llm && PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$VENV/bin/python" -m pytest tests/test_ci_workflow_linux.py -q -p no:cacheprovider -rs
```

Expected: `3 passed`, and no `SKIPPED` line. A skip would mean that `yaml` is missing from the venv.

**Step 5. Criterion 3: the workflow command in a copy.** The copy is HEAD plus the two new files, without `.models/` (C-10):

```bash
D=$(mktemp -d /tmp/mxp06-ci.XXXXXX)
cd /Users/bbartolome/workspace/airllm && git archive HEAD air_llm scripts .github | tar -x -C "$D" && cp .github/workflows/tests-linux.yml "$D/.github/workflows/" && cp air_llm/tests/test_ci_workflow_linux.py "$D/air_llm/tests/"
cd "$D/air_llm" && PATH="$VENV/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest tests -q -p no:cacheprovider -rs; echo "exit=$?"
rm -rf "$D"
```

Expected: `exit=0`, and no `failed` in the last line. At `0be01b8` with these files, the last line is `256 passed, 9 skipped, 5 subtests passed` (C-8). Later merges change the counts; the rule is exit 0 with no failure.

**Step 6. Check the worktree.** `git status --short` shows `?? .github/workflows/tests-linux.yml` and `?? air_llm/tests/test_ci_workflow_linux.py`. Changes of other units may also appear; none of them belongs to this unit.

**Step 7. Mutation check (optional, not a criterion).** Repeat the five mutations of C-7 on a copy. Each must give `1 failed, 2 passed`; (f) of C-7 also, and (g) and (h) give `3 passed`.

**Step 8. Hand-over.** The orchestrator commits. The first GitHub run is DAM-08.

## 5. One test for each acceptance criterion

| # | Tag | Command | Expected | Test |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_ci_workflow_linux.py::test_linux_workflow_parses` | `1 passed` | `test_linux_workflow_parses`: one job; `runs-on` is `ubuntu-latest`; the one step whose `run` contains `python -m pytest tests` has `working-directory: air_llm` or `cd air_llm` in `run`, and the merged workflow, job and step `env` has `HF_HUB_OFFLINE == "1"` |
| AC2 | `linux-local` | `T tests/test_ci_workflow_linux.py::test_linux_install_list_has_mlx_cpu` | `1 passed` | `test_linux_install_list_has_mlx_cpu`: some `run` contains `mlx[cpu]` |
| AC3 | `linux-local` | Step 5 of section 4 | `exit=0` | Not a pytest test: a pytest run inside a pytest test would be recursive. The command is the test, as MXP-05 AC4 does for its import check |

Extra test (R-7, not a criterion): `T tests/test_ci_workflow_linux.py::test_linux_triggers_permissions_and_offline_variables`, expected `1 passed`. It covers what the unit's Scope lists and no criterion checks: the triggers, the top-level `permissions`, and `TRANSFORMERS_OFFLINE`. The mutations of C-7 show that AC1 and AC2 and the extra test each catch a change.

ci-remote criteria (not run here): none in MXP-06. Its GitHub checks are in DAM-08: the Linux run is green and its summary line is recorded (`units/DAM-08-first-ci-runs.md` line 33). Not run here.

## 6. Decisions taken by the planner

The unit leaves these open. Each is settled here by the simplest option that meets it.

- **R-1. pip, not uv (D4).** The runner has pip from `setup-python`. `uv` would need an extra install step. The package set is identical (C-4).
- **R-2. Permissions at the top.** `permissions: contents: read` is set on the whole file, not on the job. The file has one job, and the top level covers a job added later.
- **R-3. The offline variables on the test step.** `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` are set in the `env` of the step that runs the command. The unit says "the env"; the AC1 test reads the merged workflow, job and step `env` (step wins), so it follows the criterion and not only this layout (C-7 (h)).
- **R-4. The key `on`.** The test reads `data[True]` (C-6).
- **R-5. The workflow path.** It is taken from `__file__` (C-17), because the suite runs from `air_llm/`.
- **R-6. One file by name.** The test does not glob `.github/workflows/`. A glob would make this test depend on MXP-07's file and on `release.yml`, which breaks the merge-order rule of section 8.
- **R-7. The extra test.** Section 5 explains it. It is one function that adds no criterion.
- **R-8. Triggers.** `pull_request` has no branch filter, and `push` is limited to `main`, as the unit says. The unit asks for no branch filter on pull requests.
- **R-9. Nothing else.** No timeout, concurrency, cache, matrix or SHA pinning (unit, Out of scope). Tags are used as in `release.yml`.
- **R-10. Names.** The workflow is `Tests (Linux)`. MXP-07 must use another name (section 8).
- **R-11. Where criterion 3 runs.** In a copy of HEAD without `.models/`, with `scripts/` (C-9, C-10).

## 7. Review parts

One part; the plan is small.

- **Part 1 (whole unit).** Steps 1 to 8 of section 4; tests AC1 (`test_linux_workflow_parses`), AC2 (`test_linux_install_list_has_mlx_cpu`), AC3 (step 5 command) and the extra test `test_linux_triggers_permissions_and_offline_variables`. The reviewer checks: the two files match section 4, steps 2 and 3, character for character; `git status --short` lists only this unit's two paths besides other units' files; the three tests pass (step 4); step 5 gives `exit=0`.

## 8. Agreement with the other units

The files are not shared with MXP-07. The shared surfaces are the directory `.github/workflows/` and the install list, which both units copy.

- **MXP-07** (blocked by MXP-01 to MXP-04, not planned yet). Its unit adds `.github/workflows/tests-macos.yml` and `air_llm/tests/test_ci_workflow_macos.py` (C-13). Its install list is this one without the `--extra-index-url` line (its Scope), which is its own change. Two requirements for its planner, which this plan does not depend on: its workflow `name:` must differ from `Tests (Linux)` (R-10), and its test must not glob `.github/workflows/` (R-6).
- **Either merge order.** With MXP-06 first, `.github/workflows/` holds `tests-linux.yml` and `release.yml`, and MXP-07's test reads only its own file. With MXP-07 first, the reverse holds. Neither test reads the other file, so both pass in either order. The macOS job runs the whole `tests/` folder, so `test_ci_workflow_linux.py` runs there too. It reads a file and does not depend on the platform, so it passes there.
- **DAM-08.** Its `ci-remote` criteria name the Linux run and its summary line. The expected summary at `0be01b8` with these files is in C-8 (the runner has no pack and no `mlx_vlm`, as the copy). The first GitHub push and PR are DAM-08's step 1, not this plan's.
- **DAM-01** (blocked by MXP-06 and MXP-07). This plan changes none of its host checks.
- **MXP-03** (`plans/MXP-03.md` line 212). Criterion 3 is the offline suite check it names (C-15). The counts in that plan (`69 passed, 2 skipped`) are from an earlier commit; the current count is C-8.
- **MXP-04** (done since `c20548b`). It changed `air_llm/setup.py` and added `tests/test_setup_requirements.py`, which passes in step 5 (C-8). The Linux list it relies on is unchanged (C-14).
- **MXP-01** (conftest). Unchanged. The new file does not import `airllm` (C-18).
- **units/README.md.** Unchanged. The list is written into two workflow files, so a later change to it must change both (OP-5).

## 9. Open points

- **OP-1. Architecture and resolver.** The unit says "a green local run predicts a green CI run". That holds for the package set and the test logic. It does not hold for the platform or the resolver: the local run is aarch64 with `uv`, and the runner is x86_64 with pip (A-P1, A-P2). The unit is not changed. The first x86_64 run is DAM-08. Decision: record the difference here.
- **OP-2. Runner label.** `ubuntu-latest` moves over time. If its glibc falls below 2.35, the fix is a label such as `ubuntu-24.04`. Decision: keep `ubuntu-latest`, as the unit says (A10).
- **OP-3. Timeout.** Without `timeout-minutes`, a hung run lasts until the platform limit. Decision: none added (R-9). The owner may add one.
- **OP-4. Pinned actions.** Tags, as in `release.yml`. Decision: tags (R-9).
- **OP-5. The install list is written three times.** `units/README.md`, `tests-linux.yml` and, later, `tests-macos.yml` carry it, and no test compares them. A change to the list must change all three. The packaging question of MXP-04 (OP-1 there) would be such a change, and it is not needed (C-5).
- **OP-6. Where criterion 3 runs.** In a copy without the pack (R-11). A run in the worktree also runs the real-pack tests, which need the pack and about 3 GB of memory (C-10). Decision: the copy. The owner may add a worktree run.
- **OP-7. Suite state.** The count in step 5 is for `0be01b8` with the two files. Other units that merge change it (BMX-21 and others are still open). The criterion is exit 0 with no failure.

## 10. Summary of checked and assumed

Checked by running, in `/tmp` copies of `899b7f8` and `0be01b8` outside the repository: the test file passes on the proposed workflow (`3 passed`, C-7); six mutations fail and two layout variants the criterion allows pass (C-7); the full offline suite with the criterion-3 command exits 0, at `0be01b8` with `256 passed, 9 skipped, 5 subtests passed` (C-8); without `scripts/` the suite gives `9 failed` (C-9); PyYAML reads `on` as `True` (C-6); the `packaging` requirement of pytest and transformers (C-5).

Checked by reading and by a script: the install list against `units/README.md` (C-4), the `release.yml` lines (C-2), the venv (C-3), the unit, module and README text, the `blocked_by` and `unblocks` lines of MXP-06, DAM-01 and DAM-08 (C-11), the unit history and the decision log (C-12), the MXP-07 unit (C-13), the MXP-04 and MXP-03 plans (C-14, C-15), the workflow text against the security warning (C-16).

Assumed, not run (2.3): the x86_64 runner and its `mlx[cpu]` import (A-P1), the PyTorch CPU index on x86_64 (A-P2), the pip rules of `setup-python` (A-P3), the GitHub syntax of an empty `pull_request:` (A-P4), and the glibc of `ubuntu-latest` (A10).
