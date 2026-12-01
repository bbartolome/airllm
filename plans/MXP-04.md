---
id: MXP-04
title: "Declare mlx for macOS arm64, psutil and numpy in setup.py"
unit: units/MXP-04-setup-dependencies.md
module: mlx-platform
phase: phase:packaging
milestone: M5
based_on: 1238f2a
status: planned
---

# MXP-04 — Plan: setup.py dependencies

This plan implements `units/MXP-04-setup-dependencies.md`. It changes two files: `air_llm/setup.py` (one comment line and three entries added to `install_requires`, nothing removed) and one new test file, `air_llm/tests/test_setup_requirements.py`. No other file changes. The plan was written on `1238f2a` and reviewed on `c44c1a3`. The commits after `73eb374` touch only `plans/BMX-19.md` and `plans/MXP-04.md` (CHECKED, `git diff --stat 73eb374..HEAD`), so no file under `air_llm/` changed and every line number below still holds.

In this plan **T** is the command of `units/README.md` ("The check command"): `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The marker is exactly `sys_platform == "darwin" and platform_machine == "arm64"`. | Unit MXP-04, Decisions (first bullet); `modules/mlx-platform.md` line 35; P1 (`docs/apple-silicon-limitations.md` line 247) |
| D2 | The `mlx` floor is `0.32.4`. | Unit, Decisions (second bullet). mlx-vlm `requirements.txt` line 1 reads `mlx>=0.32.4` (CHECKED, read). The floor's sufficiency is A11 (ASSUMED) |
| D3 | `psutil` and `numpy` are plain names with no version bound. | Unit, Decisions (third bullet); P2 (`docs/apple-silicon-limitations.md` line 248). The neighbouring entries are unbounded too (`safetensors`, `scipy`, `sentencepiece`) |
| D4 | The test reads `setup.py` with `ast` and never imports it. | Unit, Decisions (fourth bullet) and Scope. Importing `setup.py` would call `setuptools.setup`. `modules/mlx-platform.md`, "Testing principles" (no global patching, no re-import) |
| D5 | The marker is checked with `packaging.requirements.Requirement`, not by a hand-written string test. | Unit, AC1 ("asserts that `packaging.requirements.Requirement` parses it") |
| D6 | The new lines go after `'sentencepiece',` (line 38) and before the comment block about the optional `bitsandbytes` and `compressed-tensors` (lines 39 to 41). | Planner's choice, R-1 |
| D7 | `packaging` is not added to `install_requires` and not to any install list. It arrives with pytest and with transformers. | `modules/mlx-platform.md`, "Cross-cutting decisions": "No new test dependency beyond `pytest`, `pyyaml` (MXP-06, MXP-07) and what `setup.py` declares". Venv metadata (C10). Open point OP-1 |
| D8 | `psutil` and `numpy` are matched by parsed name (`Requirement(entry).name`). | Unit, AC2 ("asserts both names are in the list"). Planner's choice, R-2 |
| D9 | The new test file imports no `airllm` module. The MXP-01 conftest rule therefore keeps it on a Mac without `mlx`. | `air_llm/tests/conftest.py` lines 16 and 20 to 29 (CHECKED, read); `plans/MXP-05.md` C-5 (MXP-01 is done) |
| D10 | Nothing is committed, pushed or installed. The orchestrator commits. | Task instructions; `units/README.md`, "The Linux venv" (the venv is used, not changed) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C1** `air_llm/setup.py` lines 30 to 42 are the `install_requires` list (`cat -n`). Lines 31 to 38 hold the eight entries `tqdm`, `torch>=2.4`, `transformers>=4.49,<6`, `accelerate>=1.0`, `safetensors`, `huggingface-hub`, `scipy`, `sentencepiece`. Lines 39 to 41 are comments about `bitsandbytes` and `compressed-tensors`. There is no `mlx`, `psutil` or `numpy` entry. `ast.literal_eval` of that list gives the eight strings (probe P-A).
- **C2** No `pyproject.toml`, `setup.cfg` or other packaging metadata exists in `air_llm/` or at the repository root (`ls`). `setup.py` is the only declaration.
- **C3** In the `## Files` sections of all `units/*.md` (awk over those sections), only MXP-04 lists `air_llm/setup.py` and `air_llm/tests/test_setup_requirements.py`. No unit lists `requirements.txt` in its Files. Other units mention `setup.py` only in prose (LMX-06, line 32) and in `parallel_with` titles (LMX-07, MTC-01, MTC-06, MTC-07), and none changes it.
- **C4** The packages that `setup.py` must cover are imported as the unit says: `air_llm/airllm/airllm_llama_mlx.py` lines 11 and 12 (`mlx.core`, `mlx.nn`), line 15 (`import psutil`); `air_llm/airllm/persist/mlx_model_persister.py` line 5 (`mlx.core`), line 7 (`mlx.utils`), line 10 (`import psutil`), line 11 (`import numpy as np`) (grep).
- **C5** Front matter of the units that depend on this one. MXP-04: `blocked_by: []`; `unblocks` holds DAM-05, MXP-07 and MXP-08. MXP-08: `blocked_by: [MXP-04]`. MXP-07: `blocked_by` holds MXP-01 to MXP-04. DAM-05: `blocked_by: [MXP-04, MXP-05]`. The MXP-08 link is the change of commit 6d1f1c4 (`plans/DECISIONS.md`, entry "MXP-08 / MXP-04").
- **C6** MXP-07's `declared-dependencies` step (its Scope) runs a non-editable `pip install ./air_llm` into a venv under `$RUNNER_TEMP` and then imports `mlx.core`, `psutil` and `numpy`. So the three new entries are what that step needs.
- **C7** DAM-05 step 2 and its Decisions expect that on `x86_64` pip does not try to install `mlx`. DAM-01 (line 33) expects P1 to be proven by a non-editable install into `/tmp/p1`, where `mlx` arrives without being named.
- **C8** Host: `uname -m` prints `aarch64`. In the venv `sys.platform` is `linux` and `platform.machine()` is `aarch64`.
- **C9** The venv `$HOME/.venvs/airllm-bonsai` exists (`ls`). Its packages, read from metadata: `mlx` 0.32.5, `psutil` 7.2.2, `numpy` 2.5.5, `pytest` 9.2.0, `packaging` 26.4.
- **C10** Metadata of the venv: `pytest` requires `packaging>=24`; `transformers` requires `packaging>=20.0`. So `packaging` is present wherever pytest runs (D7).
- **C11** Docs: `docs/apple-silicon-review.md` line 44 says `mlx` 0.32.5 and `torch` 2.15.0 need macOS 14.0 or later. Lines 96 and 97 of section 7 list `psutil` and `numpy` among the host requirements. `docs/apple-silicon-limitations.md` line 49 is F6 ("a new install cannot import AirLLM until mlx is installed by hand"), line 50 is F7, line 247 is P1, line 248 is P2.
- **C12** No other unit changes `air_llm/setup.py` or the new test file (C3). The tree was clean at `1238f2a` (`git status --short` printed nothing). At review (`c44c1a3`) the only change in the tree is this plan.
- **C13** Probe P-B, in a copy outside the repository: `git archive 73eb374 air_llm` (the `air_llm` tree did not change at `1238f2a`, C12) into `/tmp/mxp04-probe`, the test file of section 4 step 3 written there, and the candidate of step 2 applied to the copy's `setup.py`. Results in section 5.
- **C14** Packaging evaluation (probe P-B): `Requirement('mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"')` parses; its name is `mlx`, its specifier `>=0.32.4`, and `marker.evaluate` with the dict of AC1 gives `True` for `darwin`/`arm64`, `False` for `darwin`/`x86_64` and `False` for `linux`/`aarch64`. A dict with only two keys is accepted.

### 2.2 Read from the docs, not run

- F7 (`docs/apple-silicon-limitations.md` line 50): `torch` 2.4.0 has no macOS x86_64 wheel. That failure is DAM-05's to record; this unit does not change `torch`.

### 2.3 Assumed

- **A11** `mlx>=0.32.4` is a sufficient floor (mlx-vlm's floor, `requirements.txt` line 1). Not checked against PyPI in this plan. Only 0.32.5 is installed here.
- **A-P1** pip evaluates the marker the way `packaging` does: false on Linux, so no `mlx` is requested there. Not run, because no install is allowed. DAM-01 and DAM-05 check it on the Mac.
- **A-P2** `psutil` and `numpy` have wheels for the macOS arm64 Python used by DAM-01. Not run.
- **A-P3** On the macOS runner, the package list of `units/README.md` pins `mlx[cpu]==0.32.5`, which resolves to `mlx` 0.32.5 (MXP-07, Scope). That satisfies `mlx>=0.32.4`. Not run; MXP-07's first run is DAM-08.

## 3. Files to change

1. `air_llm/setup.py`. Four lines are inserted after line 38 (`        'sentencepiece',`): one comment line and three entries (step 2). Nothing is removed or reordered.
2. `air_llm/tests/test_setup_requirements.py` (new). Step 3.

Not changed: every other file. In particular `requirements.txt` (P3, MXP-08), `README.md` (MXP-08), `air_llm/tests/conftest.py` (MXP-01), `air_llm/airllm/*` (MXP-05, BMX-16, MTC-02), `units/*`, `modules/*`, `docs/*`, and every plan except this one.

## 4. Procedure

Run from the repository root. Other agents work in the same tree; touch only the two files of section 3.

**Step 0. Preconditions.** Stop and report if one fails.

- `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, and `test -x "$VENV/bin/python"`.
- `git status --short > /tmp/mxp04-before.txt`. This is the baseline for step 7. Lines of other agents may be in it.
- `grep -c "platform_machine" air_llm/setup.py` prints `0` (MXP-04 is not merged yet).
- `test ! -e air_llm/tests/test_setup_requirements.py` succeeds.
- `"$VENV/bin/python" -I -c "import packaging"` exits 0. This only reads; nothing is installed.

**Step 1. Full-suite baseline.** `cd air_llm && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests`. Keep the last line (the passed and failed counts). Any failure here belongs to another unit; record it.

**Step 2. Edit `air_llm/setup.py`.** After the line `        'sentencepiece',` (line 38) and before the comment `# 'bitsandbytes' is optional ...` (line 39), insert these four lines, with eight spaces of indentation as the neighbours have:

```python
        # MLX is the Apple silicon backend. Linux users install mlx[cpu] themselves.
        'mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"',
        'psutil',
        'numpy',
```

Nothing else in the file changes. The eight existing entries keep their text and order.

**Step 3. Create `air_llm/tests/test_setup_requirements.py`** with exactly this content (the probe ran this text, C13):

```python
import ast
import pathlib

from packaging.requirements import Requirement

SETUP_PY = pathlib.Path(__file__).resolve().parents[1] / "setup.py"

EXISTING = [
    "tqdm",
    "torch>=2.4",
    "transformers>=4.49,<6",
    "accelerate>=1.0",
    "safetensors",
    "huggingface-hub",
    "scipy",
    "sentencepiece",
]


def _install_requires():
    tree = ast.parse(SETUP_PY.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "setup":
            for kw in node.keywords:
                if kw.arg == "install_requires":
                    return ast.literal_eval(kw.value)
    raise AssertionError("no install_requires in setup.py")


def test_mlx_marker():
    reqs = [r for r in _install_requires() if r.startswith("mlx")]
    assert len(reqs) == 1
    marker = Requirement(reqs[0]).marker
    assert marker is not None
    assert marker.evaluate({"sys_platform": "darwin", "platform_machine": "arm64"}) is True
    assert marker.evaluate({"sys_platform": "darwin", "platform_machine": "x86_64"}) is False
    assert marker.evaluate({"sys_platform": "linux", "platform_machine": "aarch64"}) is False


def test_psutil_and_numpy_declared():
    names = {Requirement(r).name for r in _install_requires()}
    assert "psutil" in names and "numpy" in names


def test_existing_requirements_kept():
    reqs = _install_requires()
    for entry in EXISTING:
        assert entry in reqs
```

**Step 4. Run the criteria.** From `air_llm/`, with **T**: `tests/test_setup_requirements.py` gives `3 passed`. Each criterion is also run alone (section 5).

**Step 5. Full suite after the change.** The command of step 1 again. The failed count must equal the baseline of step 1 (`0` expected), and the passed count must be 3 higher.

**Step 6. Mutation checks, outside the repository.** Each mutation runs in a fresh copy, which is then deleted. The copy is taken from the working tree, as MXP-05 does, so it is valid whatever other agents have changed.

```bash
VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"
REPO=/Users/bbartolome/workspace/airllm

# M1: the marker says x86_64
rm -rf /tmp/mxp04-mut && mkdir -p /tmp/mxp04-mut && cp -r "$REPO/air_llm" /tmp/mxp04-mut/
cd /tmp/mxp04-mut/air_llm && sed -i 's/platform_machine == "arm64"/platform_machine == "x86_64"/' setup.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_setup_requirements.py

# M2: psutil is not declared
rm -rf /tmp/mxp04-mut && mkdir -p /tmp/mxp04-mut && cp -r "$REPO/air_llm" /tmp/mxp04-mut/
cd /tmp/mxp04-mut/air_llm && sed -i "/^        'psutil',$/d" setup.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_setup_requirements.py

# M3: scipy is removed from the existing list
rm -rf /tmp/mxp04-mut && mkdir -p /tmp/mxp04-mut && cp -r "$REPO/air_llm" /tmp/mxp04-mut/
cd /tmp/mxp04-mut/air_llm && sed -i "/^        'scipy',$/d" setup.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_setup_requirements.py

rm -rf /tmp/mxp04-mut
```

Expected: M1 `1 failed, 2 passed`, with `test_mlx_marker` failing; M2 `1 failed, 2 passed`, with `test_psutil_and_numpy_declared` failing; M3 `1 failed, 2 passed`, with `test_existing_requirements_kept` failing. The probe gave these results (C13, section 5). All three run after step 2, so each copy carries the candidate text.

**Step 7. Check the tree.** `git status --short` must equal the step-0 baseline plus exactly two lines: ` M air_llm/setup.py` and `?? air_llm/tests/test_setup_requirements.py`. `git diff -- air_llm/setup.py` must show four `+` lines and no `-` line. The env variables of **T** leave no bytecode and no cache files.

**Step 8. Hand over.** The implementer does not commit or push. The orchestrator commits the two files.

**Step 9. Host checks, outside this unit.** On the Mac, DAM-01 installs the package non-editably into `/tmp/p1` and checks that `mlx` arrives through the marker. DAM-05 checks that an `x86_64` Python does not request `mlx`. MXP-07's `declared-dependencies` step does the first check on the runner (DAM-08). This unit does not wait for them.

## 5. One test for each acceptance criterion

All commands use **T**.

| # | Tag | Command | Expected | Test | Planner probe (C13) |
|---|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_setup_requirements.py::test_mlx_marker` | `1 passed` | `test_mlx_marker`: exactly one entry starts with `mlx`; `Requirement` parses it; its marker is `True` for `darwin`/`arm64` and `False` for `darwin`/`x86_64` and `linux`/`aarch64` | HEAD: FAILED (`assert 0 == 1`). Candidate: passed. M1: FAILED (`assert False is True`) |
| AC2 | `linux-local` | `T tests/test_setup_requirements.py::test_psutil_and_numpy_declared` | `1 passed` | `test_psutil_and_numpy_declared`: `psutil` and `numpy` are among the parsed names | HEAD: FAILED. Candidate: passed. M2 (`psutil` removed): FAILED |
| AC3 | `linux-local` | `T tests/test_setup_requirements.py::test_existing_requirements_kept` | `1 passed` | `test_existing_requirements_kept`: the eight strings of **Why** are in the list, unchanged | HEAD: passed. Candidate: passed. M3 (`scipy` removed): FAILED |

The whole file, `T tests/test_setup_requirements.py`, gives `3 passed` on the candidate (probe: `3 passed`).

Guard checks, not criteria:

| # | Command | Expected | Covers |
|---|---|---|---|
| G1 | `grep -c 'sys_platform == "darwin" and platform_machine == "arm64"' air_llm/setup.py` | `1` | The marker text of D1 is exact (P1) |
| G2 | `grep -c "^        'psutil',$" air_llm/setup.py`; the same with `'numpy'` | `1`; `1` | Both new names are on their own lines (P2) |
| G3 | Step 5 | failed count unchanged, passed count +3 | No other test changes (regression) |
| G4 | Step 6, M1 to M3 | each fails as stated | The tests are not vacuous |

## 6. Decisions taken by the planner

- **R-1. Position of the new lines.** After `'sentencepiece',` and before the comment block about the optional packages. The unit does not fix a position. This keeps the eight existing lines where they are, and the optional-package comments stay below the list they describe.
- **R-2. Name check for `psutil` and `numpy`.** The test compares parsed names, not strings. AC2 says "names". A later bound such as `numpy>=1.26` would otherwise break a test that has nothing to do with the bound.
- **R-3. One comment line above the marker.** The file explains each entry in comments (lines 28 and 29, 39 to 41). The marker is the one entry whose reason is not obvious from its name: Linux users install `mlx[cpu]` themselves (`modules/mlx-platform.md` line 35).
- **R-4. `packaging` undeclared.** See D7 and OP-1.
- **R-5. `test_existing_requirements_kept` checks membership, not order.** The unit asks that the eight entries are "still in the list, unchanged". Each string must be unchanged; the order is not part of the criterion.
- **R-6. No extra test.** AC1 to AC3 cover the change. Mutations M1 to M3 (step 6) show that each test can fail. No test is added for the `ast` lookup itself: the three tests fail if the lookup finds nothing (`raise AssertionError`).

## 7. Review parts

One part. The change is four lines in one file and one new test file.

- **Part 1: `setup.py` lines and the test file.** Steps 0 to 9; AC1, AC2, AC3; guards G1 to G4; mutations M1 to M3. The reviser checks: the `setup.py` diff is four added lines after line 38 and nothing else (step 7); the marker text matches D1 (G1); the test file matches step 3 exactly; AC1 to AC3 pass alone and together (step 4); the full suite has the same failed count and 3 more passed (step 5, G3); M1 to M3 fail as stated (step 6, G4).

## 8. Agreement with the other units

The files this plan changes are not changed by any other unit (C3, C12). So no merge order needs to be fixed for files. The units that use this unit's output:

- **MXP-07** (blocked by MXP-04). Its `declared-dependencies` step installs `./air_llm` without an editable install and imports `mlx.core`, `psutil` and `numpy` (C6). This plan adds `mlx` (on arm64 macOS only), `psutil` and `numpy`, so that step needs nothing more. Agreement: yes.
- **DAM-01** (P1 check). The non-editable install into `/tmp/p1` brings `mlx` through the marker (C7). It needs the marker text of D1 exactly. Agreement: yes.
- **DAM-05** (blocked by MXP-04 and MXP-05). On `x86_64` the marker is false, so pip does not request `mlx` (C7). The failure DAM-05 records is `torch` (F7), which this unit does not change. Agreement: yes.
- **MXP-08** (blocked by MXP-04, C5). Its sentence "`pip install airllm` installs `mlx` on Apple silicon" becomes true with this unit. Its draft plan `plans/MXP-08.md` changes only `README.md`, so the two plans share no file. Its gate G1 (`grep -c 'sys_platform == "darwin" and platform_machine == "arm64"' air_llm/setup.py` prints 1 or more) is met by step 2 of this plan, which gives exactly 1 (G1 here). Since MXP-08 is blocked by MXP-04, only the order MXP-04 then MXP-08 is possible. Its D7, R-6 and section 8 already record the blocker; only its OP-1 still says `blocked_by: []`, see OP-2. Agreement: yes.
- **MXP-06** (Linux CI). It installs the Linux list, which already names `psutil` and `numpy`. The new `mlx` entry is false on Linux (A-P1), so the Linux install does not change. Agreement: yes.
- **MXP-05** (done). It edits `air_llm/airllm/__init__.py` only. The guard raises before any third-party import on `x86_64` (`plans/MXP-05.md` C-8), so the new entries do not affect it.
- **LMX-06** (line 32 of its unit). It keeps `sentencepiece` in `setup.py`; this plan keeps that entry. Agreement: yes.
- **BMX-18** (demo gate). Its closure list does not include this unit's test file, and MXP-04 is not in its closure. No effect.

## 9. Open points

- **OP-1. `packaging` is not declared.** The test imports `packaging`, which is not in `setup.py`, `units/README.md` or the module's list. It is a dependency of pytest (`packaging>=24`) and transformers (`packaging>=20.0`) (C10). The module says "no new test dependency". The planner keeps it undeclared (D7). If the owner wants an explicit test dependency, add `packaging` to "The Linux venv" in `units/README.md` and to MXP-07's install list. Not done here.
- **OP-2. Stale planning text, not changed here.** A unit or module change belongs to its owner. (a) `plans/MXP-08.md` OP-1 says MXP-08 has `blocked_by: []`. Its unit file has `[MXP-04]` since commit 6d1f1c4 (C5), so MXP-08's reviser should drop OP-1. (b) `units/README.md` line 147 lists MXP-08 in wave 0. Because MXP-08 is blocked by MXP-04, it belongs in wave 1, so line 148 would list it too. (c) MXP-08's `parallel_with` still lists wave-0 units (MXP-01, MXP-02, MXP-03, MXP-05, LMX-07, MTC-01, MTC-06, MTC-07). (d) `modules/mlx-platform.md` line 7 ("MXP-01 … MXP-05 and MXP-08 have no blockers") and line 24 ("in parallel from the start") have the same problem. MXP-04's own `parallel_with` is correct: it lists the rest of wave 0 without MXP-08.
- **OP-3. Real pip and the real Mac are not run.** A-P1, A-P2 and A-P3 are checked by DAM-01, DAM-05 and, on CI, MXP-07 (DAM-08).
- **OP-4. The floor.** A11 is not checked against PyPI here; the planner has only mlx-vlm's floor and the venv's 0.32.5.
- **OP-5. No upper bounds.** `psutil` and `numpy` are unbounded, as decided (D3). A future incompatibility would be a new unit.

## 10. Summary of checked and assumed

- **Checked by reading**: `air_llm/setup.py` (lines 1 to 48), `requirements.txt`, `air_llm/tests/conftest.py` (lines 16 to 32), the imports of `airllm_llama_mlx.py` and `persist/mlx_model_persister.py`, the front matter and Files sections of all units (C3, C5), the scope of MXP-07, DAM-01 and DAM-05, the docs rows P1, P2, F6, F7, the review lines 44 and 96 to 97, mlx-vlm's `requirements.txt` line 1, the venv metadata, and git state (no cited file changed since `73eb374`; the commits after it touch only `plans/BMX-19.md` and `plans/MXP-04.md`).
- **Re-run at review** (`c44c1a3`, in a copy under `/tmp`, deleted afterwards): the step-3 text taken from this plan, against the current `setup.py` (2 failed, 1 passed) and with step 2 applied (each of AC1 to AC3 alone: `1 passed`); M1, M2 and M3 each `1 failed, 2 passed`, with the named test failing.
- **Checked by running**, in `/tmp/mxp04-probe` (a `git archive` copy, not the repository): the three tests against the current `setup.py` (2 failed, 1 passed); the three tests against the candidate of step 2 (3 passed); mutations M1 (1 failed), M2 (1 failed) and M3 (1 failed); the `ast` lookup of `install_requires` on the candidate; and `packaging`'s parse and evaluation of the marker (True, False, False).
- **Assumed, not run**: A11 (the floor), A-P1 (pip's use of the marker), A-P2 (arm64 wheels of `psutil` and `numpy`), A-P3 (the macOS resolution with `mlx[cpu]==0.32.5`).
- **Open**: OP-1 (`packaging`), OP-2 (stale planning text in `plans/MXP-08.md`, `units/README.md` and `modules/mlx-platform.md`), OP-3 to OP-5.
