---
id: BMX-23
title: "Package init with lazy exports: one owner of bonsai_mlx/__init__.py, 32 names, PEP 562 __getattr__"
unit: units/BMX-23-package-init-lazy-exports.md
module: bonsai-mlx
phase: phase:foundations
milestone: M2
based_on: c190e90fdd98b576ad1b49f98dafd0378456a819
status: draft
---

# BMX-23 — Plan: package init with lazy exports

This plan implements `units/BMX-23-package-init-lazy-exports.md`. It creates two files and changes no other file:

1. `air_llm/airllm/bonsai_mlx/__init__.py` (new; the directory is new too).
2. `air_llm/tests/test_bonsai_package_init.py` (new).

No code outside these two files changes. `air_llm/airllm/__init__.py` is not touched (BMX-16 and MTC-02 change it; a different file).

One finding comes first, because it changes the test of criterion 5. With the literal rule of the unit (a name is checked when its submodule file exists), criterion 5 fails on the branch where `hadamard.py` (BMX-05) is merged and `HadamardQuantizedEmbedding` (BMX-06) is not yet. This is a window that the unit order cannot close, so the plan uses the per-name skip described in section 8, OP-1. Criterion 5 is a NAVIGATOR point, because its wording changes.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | One owner. BMX-23 creates `bonsai_mlx/__init__.py`; no other unit changes it. | Unit Decisions, bullet 1; `plans/DECISIONS.md` line 55 (Navigator decisions, "Shared file"); `units/README.md` "Files that more than one unit changes" (paragraph after the table); `modules/bonsai-mlx.md` "Package layout" row `__init__.py` ("BMX-23, and no other unit") | CHECKED (grep, section 2.1 C-5) |
| D2 | Lazy. The package imports no submodule and no `mlx`. Names are resolved by a module `__getattr__` (PEP 562). | Unit Scope and Decisions, bullet 3; `modules/bonsai-mlx.md` paragraph after "Package layout" (line 73) | CHECKED by probe (C-11) |
| D3 | The table has 13 modules and 32 names, exactly those of the unit Scope and of `modules/bonsai-mlx.md` "Package layout". | Unit Scope; module file | CHECKED: the counts add to 32 (5, 3, 1, 4, 2, 1, 5, 2, 2, 2, 3, 1, 1); each downstream "New" line names the same names (section 6) |
| D4 | `__all__ = sorted(_EXPORTS)`. `__dir__()` returns `list(__all__)`. | Unit Scope | Unit text |
| D5 | Module-level statements are exactly: the docstring, `_EXPORTS`, `__all__`, `__getattr__`, `__dir__`. `importlib` is imported inside `__getattr__`. | Unit Scope, "No other statement" | Planner choice (simplest reading of "no other statement"); `importlib` imports no `mlx` either way |
| D6 | `__getattr__` does not store the value in the module namespace. | Planner choice. Reason: a fake submodule set by `monkeypatch` (criterion 3) must not stay cached after the test. The unit text ("return `getattr(module, name)`") says the same | Planner choice; tested by AC3 |
| D7 | A name not in `_EXPORTS` raises `AttributeError` with the text `module 'airllm.bonsai_mlx' has no attribute 'nope'`. | Unit Scope, last sentence of `__getattr__`; criterion 4 | Unit text |
| D8 | A missing submodule raises the `ModuleNotFoundError` of `importlib.import_module`. It is not caught. | Unit Out of scope, first bullet | CHECKED by probe (C-11) |
| D9 | Units and tests import from the submodules by full name. The lazy names are a convenience for users. | Unit Decisions, bullet 4 | Unit text |
| D10 | The tests need no submodule. Fake modules go into `sys.modules` with `monkeypatch.setitem`. | Unit Decisions, bullet 5 | Unit text |
| D11 | The test file has a top-level `import airllm.bonsai_mlx`, as the suite's other `airllm` tests do. MXP-01's rule then ignores it on macOS without `mlx`. | `air_llm/tests/conftest.py` line 16 (regex) and lines 20 to 32 (`modules_to_ignore`), CHECKED by grep; `plans/MXP-01.md` D2 | Planner choice (simplest; follows the existing convention) |
| D12 | `AirLLMBonsaiMlx` is reached on Linux as `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`, and the lazy name resolves to that same object. No export from `airllm` on Linux. | `plans/DECISIONS.md` line 29 (OP8); BMX-16 Scope | Consistent with OP8 |
| D13 | `auto_model.py` will import `airllm.bonsai_mlx.config` at top level (BMX-16). That works without `mlx` only because this `__init__` imports nothing eagerly. So nothing else may be added to the file. | `plans/DECISIONS.md` line 12 (S1); BMX-16 Decisions (grep: line 37); unit Why | Unit text and downstream text agree |
| D14 | Python 3.12 (venv). PEP 562 `__getattr__` exists from Python 3.7 on. | Unit Decisions, last bullet | CHECKED: venv Python 3.12.3 (C-11) |

Not affected by this plan: OP1 (the sampler default), OP5 (no split), OP10 (batch size), S2. No decision of `plans/DECISIONS.md` is changed by this plan.

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** `feat/bonsai-mlx` is at `c190e90`, and `git status --short` was empty at the time of the check. The only other branch is `unit/LMX-07`, with its worktree in `airllm-wt/LMX-07`. This plan does not touch it.
- **C-2** `plans/MXP-01.md`, `plans/MXP-02.md` and `plans/MXP-03.md` each have `status: done`. So `blocked_by: MXP-01` is satisfied, and BMX-23 is available (`plans/QUEUE.md`, row 1). No `plans/BMX-23.md` existed before this draft, and no `unit/BMX-23` branch exists.
- **C-3** `air_llm/airllm/bonsai_mlx/` does not exist. `air_llm/tests/test_bonsai_package_init.py` does not exist. `air_llm/airllm/__init__.py` exists, and its non-darwin branch imports `.airllm_base`, `.auto_model`, `.utils` and the family modules inside `try`. Its darwin branch imports `.airllm_llama_mlx` (read, lines 1 to 12 and 13 to 47).
- **C-4** `blocked_by` and `unblocks` agree. BMX-01, BMX-03, BMX-05, BMX-07, BMX-09 and BMX-12 list BMX-23 in `blocked_by`, and nothing else does. `parallel_with` of BMX-23 (BMX-02, LMX-01, LMX-02, LMX-08, MTC-03, MXP-06, MXP-07) lists BMX-23 back. The waves in `units/README.md` put BMX-23 in wave 1 with those units.
- **C-5** No unit or module file names `bonsai_mlx/__init__.py` as a file to change, except BMX-23. The other `__init__` mentions are `air_llm/airllm/__init__.py` (BMX-16, MTC-02, MXP-05), class constructors (`__init__(self, ...)`), and the row of the package-layout table in `modules/bonsai-mlx.md` that describes this same file. Grep of `units/` and `modules/` for `import \*`, `hasattr(` and `from airllm.bonsai_mlx import` gives no match.
- **C-6** The unit file has no revision note. Its only commit is `a2a4339` (it was created there), and `plans/DECISIONS.md` "Unit changes" says "None yet". So this unit has no change to apply.
- **C-7** The export names of the downstream units agree with the table (D3). Checked by reading the "New" line or the Scope of each unit: BMX-01 `config.py` (five names); BMX-03 `keymap.py` (three); BMX-04 `loader.py` (`BonsaiWeights`); BMX-05 `hadamard.py` (`hadamard_transform`, `HadamardQuantizedLinear`, `make_linear`); BMX-06 appends `HadamardQuantizedEmbedding` to `hadamard.py`; BMX-07 `rope.py` (two); BMX-08 `attention.py` (`BonsaiAttention`); BMX-09 `gated_delta.py` (five); BMX-10 `gdn.py` (two); BMX-11 `block.py` (two) and `cache.py` (two); BMX-12 `sampling.py` (three, interface I7); BMX-13 `source.py` (`resolve_pack_dir`) and `model.py` (`AirLLMBonsaiMlx`); BMX-17 adds no name to `source.py`; BMX-14 and BMX-15 add methods to `model.py` only.
- **C-8** BMX-05 creates `hadamard.py` with three names (BMX-05 line 19). BMX-06 appends the fourth (BMX-06 line 19). BMX-06 is blocked by BMX-05. So for one state on `feat/bonsai-mlx`, `hadamard.py` exists and `HadamardQuantizedEmbedding` is not defined. Every other submodule is created by its owning unit with all of its names. This is the only such window in the table.
- **C-9** `air_llm/tests/conftest.py` has `_TOP_LEVEL_AIRLLM = re.compile(r"^(from|import)\s+(\.\.)?airllm", re.MULTILINE)` (line 16), `modules_to_ignore` (line 20) and `collect_ignore = ...` (line 32). The regex matches `import airllm.bonsai_mlx as bonsai_mlx` at the start of a line.
- **C-10** `.gitignore` line 7 ignores `__pycache__`.
- **C-11 (probe).** A prototype of the `__init__.py` of section 4, step 1, and a test file with the same logic as section 4, step 2, were run in `/tmp` with the venv Python (3.12.3) and `python -m pytest -q -p no:cacheprovider`. The directory was removed afterwards. Results: 5 passed. The file-path load in a fresh interpreter imported no `mlx` key and no `airllm.bonsai_mlx.` key. `__all__` had 32 names and was sorted. A monkeypatched fake submodule resolved, and the name was not stored in the module afterwards. An unknown name raised `AttributeError`. `pkg.BonsaiKeyIndex` raised `ModuleNotFoundError` while `keymap.py` was absent, and so did `from airllm.bonsai_mlx import *`. `dir(pkg)` equalled `__all__`. The probe did not run the exact test file of section 4 and did not run criterion 5 against a real submodule. Those are for the implementer.
- **C-12 (read).** `docs/apple-silicon-review.md` lines 30 and 31, and `docs/apple-silicon-limitations.md` rows F1, F7, F9 (lines 44, 50, 52) and P4 (line 250), cite `air_llm/airllm/__init__.py`. They concern the existing darwin export and the MLX import guard, not `bonsai_mlx/__init__.py`. No row names BMX-23, and `units/README.md` "Traceability" has no row for it. So this unit implements no change ID.

### 2.2 Read from the documents, not run

- The text of criteria 1 to 6 and of the Scope list is taken from the unit file as committed. The count of 32 is the planner's count (C-7).

### 2.3 Assumed (not run)

- **A-1** `T tests` on the current `feat/bonsai-mlx` has no failure. MXP-02 and MXP-03 are done, so the 2 CUDA failures and the network-dependent test should be gone. Not run by the planner. The expected change is that the count rises by exactly 5 passed, because the file adds 5 tests.
- **A-2** Criterion 5 passes at the merge of BMX-23 with no submodule file present, because its loop does nothing. Reasoned from the code, not run.
- **A-3** Criterion 5 with the literal rule fails on the window of C-8. `getattr(hadamard, "HadamardQuantizedEmbedding")` raises `AttributeError`, and `__getattr__` lets that error reach the caller. Reasoned from the code, not run. The reviser may confirm it with a two-line probe.
- **A-4** The parent package `airllm` imports on the Linux venv with `mlx[cpu]` (the suite does this today; V13 in `units/README.md`). The three tests that import `airllm.bonsai_mlx` by name depend on it.

## 3. Files to change

Exactly two new files. The implementer changes no other file and does not change the unit file or the plan.

1. `air_llm/airllm/bonsai_mlx/__init__.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_package_init.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/__init__.py`, `air_llm/tests/conftest.py`, every other unit file, `plans/DECISIONS.md`, `plans/BMX-23.md` (the orchestrator commits it).

## 4. Procedure

The implementer works in the worktree of `unit/BMX-23`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Create `air_llm/airllm/bonsai_mlx/__init__.py`.** Its content is exactly this. The module-level statements are the docstring, `_EXPORTS`, `__all__`, `__getattr__` and `__dir__`. Nothing else.

```python
"""MLX runtime for the Ternary-Bonsai pack (model_type prism_hadamard_qwen35)."""

_EXPORTS = {
    # config.py (BMX-01)
    "BONSAI_MODEL_TYPE": "config",
    "BonsaiConfig": "config",
    "read_raw_config": "config",
    "is_bonsai_config": "config",
    "load_bonsai_config": "config",
    # keymap.py (BMX-03)
    "component_names": "keymap",
    "component_prefix": "keymap",
    "BonsaiKeyIndex": "keymap",
    # loader.py (BMX-04)
    "BonsaiWeights": "loader",
    # hadamard.py (BMX-05, BMX-06)
    "hadamard_transform": "hadamard",
    "HadamardQuantizedLinear": "hadamard",
    "make_linear": "hadamard",
    "HadamardQuantizedEmbedding": "hadamard",
    # rope.py (BMX-07)
    "rope_inv_freq": "rope",
    "apply_partial_rope": "rope",
    # attention.py (BMX-08)
    "BonsaiAttention": "attention",
    # gated_delta.py (BMX-09)
    "compute_g_beta": "gated_delta",
    "gated_delta_step": "gated_delta",
    "gated_delta_sequential": "gated_delta",
    "gated_delta_chunked": "gated_delta",
    "gated_delta_update": "gated_delta",
    # gdn.py (BMX-10)
    "BonsaiGatedRMSNorm": "gdn",
    "BonsaiGatedDeltaNet": "gdn",
    # block.py and cache.py (BMX-11)
    "BonsaiMLP": "block",
    "BonsaiDecoderLayer": "block",
    "BonsaiCache": "cache",
    "make_cache": "cache",
    # sampling.py (BMX-12)
    "GenerationDefaults": "sampling",
    "load_generation_defaults": "sampling",
    "sample_next": "sampling",
    # source.py (BMX-13, BMX-17)
    "resolve_pack_dir": "source",
    # model.py (BMX-13, BMX-14, BMX-15)
    "AirLLMBonsaiMlx": "model",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    module = importlib.import_module("." + _EXPORTS[name], __name__)
    return getattr(module, name)  # not stored in the module: D6


def __dir__():
    return list(__all__)
```

**Step 2. Create `air_llm/tests/test_bonsai_package_init.py`.** Its content:

```python
"""Tests of the lazy exports of airllm.bonsai_mlx (BMX-23)."""

import importlib
import pathlib
import subprocess
import sys
import types

import pytest

import airllm.bonsai_mlx as bonsai_mlx

PACKAGE_DIR = pathlib.Path(bonsai_mlx.__file__).parent

# The table "Package layout" of modules/bonsai-mlx.md, written out again. The tests do not read _EXPORTS for it.
EXPECTED = {
    "config": ["BONSAI_MODEL_TYPE", "BonsaiConfig", "read_raw_config", "is_bonsai_config", "load_bonsai_config"],
    "keymap": ["component_names", "component_prefix", "BonsaiKeyIndex"],
    "loader": ["BonsaiWeights"],
    "hadamard": ["hadamard_transform", "HadamardQuantizedLinear", "make_linear", "HadamardQuantizedEmbedding"],
    "rope": ["rope_inv_freq", "apply_partial_rope"],
    "attention": ["BonsaiAttention"],
    "gated_delta": ["compute_g_beta", "gated_delta_step", "gated_delta_sequential",
                    "gated_delta_chunked", "gated_delta_update"],
    "gdn": ["BonsaiGatedRMSNorm", "BonsaiGatedDeltaNet"],
    "block": ["BonsaiMLP", "BonsaiDecoderLayer"],
    "cache": ["BonsaiCache", "make_cache"],
    "sampling": ["GenerationDefaults", "load_generation_defaults", "sample_next"],
    "source": ["resolve_pack_dir"],
    "model": ["AirLLMBonsaiMlx"],
}


def test_import_is_lazy():
    # A fresh interpreter loads the file by path: no parent package, no submodule, no mlx.
    code = (
        "import importlib.util, sys\n"
        "spec = importlib.util.spec_from_file_location('airllm.bonsai_mlx', sys.argv[1],"
        " submodule_search_locations=[sys.argv[2]])\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(module)\n"
        "print(sorted(k for k in sys.modules if k.startswith('mlx') or k.startswith('airllm.bonsai_mlx.')))\n"
    )
    init = PACKAGE_DIR / "__init__.py"
    out = subprocess.run([sys.executable, "-c", code, str(init), str(PACKAGE_DIR)],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_export_table():
    names = sorted(name for group in EXPECTED.values() for name in group)
    assert len(names) == 32
    assert bonsai_mlx.__all__ == names
    assert bonsai_mlx._EXPORTS == {name: mod for mod, group in EXPECTED.items() for name in group}


def test_name_resolves_to_its_module(monkeypatch):
    config = types.ModuleType("airllm.bonsai_mlx.config")
    config.BonsaiConfig = object()
    sampling = types.ModuleType("airllm.bonsai_mlx.sampling")
    sampling.sample_next = object()
    monkeypatch.setitem(sys.modules, "airllm.bonsai_mlx.config", config)
    monkeypatch.setitem(sys.modules, "airllm.bonsai_mlx.sampling", sampling)
    assert bonsai_mlx.BonsaiConfig is config.BonsaiConfig
    assert bonsai_mlx.sample_next is sampling.sample_next
    assert "BonsaiConfig" not in vars(bonsai_mlx)  # not stored: D6


def test_unknown_name():
    with pytest.raises(AttributeError):
        bonsai_mlx.nope


def test_every_export_resolves_when_its_module_exists():
    for module_name, group in EXPECTED.items():
        if not (PACKAGE_DIR / f"{module_name}.py").exists():
            continue  # the owning unit has not merged yet
        submodule = importlib.import_module(f"airllm.bonsai_mlx.{module_name}")
        for name in group:
            if not hasattr(submodule, name):  # the name is not defined yet (OP-1, section 8)
                continue
            assert getattr(bonsai_mlx, name) is getattr(submodule, name)
```

**Step 3. Run the checks.** From `air_llm/` of the worktree, with `-rs` so that a skip prints its reason:

1. `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests/test_bonsai_package_init.py` gives `5 passed` and no skip line.
2. `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests` (the whole suite, with no deselect: MXP-02 and MXP-03 are done). It must show no failure. The count of passed tests is 5 higher than the same run on the commit before this unit. The implementer records that count before the change.
3. `git status --short` shows exactly `?? air_llm/airllm/bonsai_mlx/` and `?? air_llm/tests/test_bonsai_package_init.py`, and nothing else.

**Step 4. Commit to `unit/BMX-23`** with the message `feat(BMX-23): package init with lazy exports and its tests`, by path: `git commit -m "..." -- air_llm/airllm/bonsai_mlx/__init__.py air_llm/tests/test_bonsai_package_init.py`. The implementer does not mark the checkboxes of the unit file and does not change the plan. The orchestrator does those in Step 3, item 8.

**Negative control (not a criterion; the implementer records it in the report).** Add `import mlx` as the first line of `__init__.py` in memory or in a scratch copy, and run test 1: it must fail. Then restore the file. This shows that AC1 has teeth.

## 5. One test for each acceptance criterion

The check command is T from `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_package_init.py::test_import_is_lazy` | `1 passed`, no skip | new, Step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_package_init.py::test_export_table` | `1 passed` | new, Step 2 |
| AC3 | `linux-local` | `T tests/test_bonsai_package_init.py::test_name_resolves_to_its_module` | `1 passed` | new, Step 2 |
| AC4 | `linux-local` | `T tests/test_bonsai_package_init.py::test_unknown_name` | `1 passed` | new, Step 2 |
| AC5 | `linux-local` | `T tests/test_bonsai_package_init.py::test_every_export_resolves_when_its_module_exists` | `1 passed`. At the merge of BMX-23 it checks no name (no submodule file exists), so it passes without asserting anything; it tightens as units merge | new, Step 2 |
| AC6 | `linux-local` | `git status --short` before the commit (not a pytest test) | exactly the two entries of Step 3, item 3. After the commit, `git diff --name-only feat/bonsai-mlx...unit/BMX-23 -- . ':!plans' ':!units' ':!modules'` lists the same two paths | command, Step 3 |

Criterion 5 is the one that OP-1 (section 8) changes in its skip rule. The other five criteria are as written.

## 6. Agreement with the downstream units and the other units of the shared-file table

- **BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12** (blocked by BMX-23) each create their submodule with the names of D3 (C-7). None edits `__init__.py`, and none imports a name from the package: their tests import from the submodule (BMX-01's subprocess test loads `config.py` by path). So they agree with D1 and D9.
- **BMX-04, BMX-08, BMX-10, BMX-11, BMX-13** create their submodules with all the names of their table row (C-7). Nothing changes for them.
- **BMX-06** appends `HadamardQuantizedEmbedding` to `hadamard.py` after BMX-05. This is the window of C-8 and OP-1. Under the plan's rule (section 4, Step 2), criterion 5 skips that name until BMX-06 merges, and asserts it after. So BMX-05 passes the whole-suite check on its own branch. BMX-06 cannot merge before BMX-05 (it is blocked by it), so the window of C-8 is the only state of this pair to check.
- **BMX-14, BMX-15, BMX-17** add methods or a branch to `model.py` and `source.py` and add no export name. No change for this plan.
- **BMX-16** (blocked by BMX-13, MXP-05) imports `airllm.bonsai_mlx.config` at the top of `auto_model.py` and does so without `mlx` (D13). PEP 562 needs no eager import for `from .bonsai_mlx.config import ...`, so BMX-16 agrees. Its `airllm/__init__.py` edit is a different file.
- **BMX-02, LMX-01, LMX-02, LMX-08, MTC-03, MXP-06, MXP-07** list BMX-23 as `parallel_with`. None of their files is one of the two files of this plan, so they are in parallel as the unit says. MXP-06 and MXP-07 run the whole suite in CI on Linux with `mlx[cpu]`, so the new test runs there too.
- **LMX-07** (plan draft, other agent, `unit/LMX-07` in its own worktree) changes `utils.py` only. No overlap with this plan.
- The conftest rule of MXP-01 (D11) applies to the new test file because of its top-level import. The file is ignored on macOS without `mlx`. The DAM run (DAM-01) is the only real check there.

## 7. Review parts

Written by the reviser. The planner gives no split.

## 8. Open points

- **OP-1 (NAVIGATOR; criterion 5 wording).** The literal rule of the unit, "names whose file does not exist yet are skipped", cannot hold on the branch where BMX-05 is merged and BMX-06 is not (C-8, A-3). The unit order cannot close the window: BMX-06 is already after BMX-05, and moving `HadamardQuantizedEmbedding` out of `hadamard.py` would need a second owner of the name table, which D1 forbids. The plan's default (section 4, Step 2) skips a name whose module does not define it yet. Its effect: after all units have merged, the test asserts every name, as the literal rule does; while a unit is missing, the test does not report that a name is missing. Trade-off: a unit that forgets one of its names is not caught by this test. The reviser must not change criterion text itself. The Navigator decides whether this per-name skip is accepted (it changes the criterion's wording from "file" to "name"). If the Navigator keeps the literal rule, BMX-05 cannot pass its whole-suite check, and no unit order fixes that.
- **OP-2 (accepted by the unit).** At the merge of BMX-23, AC5 asserts no names, and the file is the only check of the table against the modules. That is what "tightens as units merge" means. Not a defect.
- **OP-3 (accepted by the unit).** Until the owning unit merges, `hasattr(airllm.bonsai_mlx, name)` and `from airllm.bonsai_mlx import *` raise `ModuleNotFoundError`, not `AttributeError` (D8, C-11). No unit uses either form (C-5), so the units do not depend on it.
- **OP-4 (settled by D11).** On macOS without `mlx`, the file is ignored by MXP-01's rule, since it imports `airllm` at top level. Not run here.

## 9. Summary of checked and assumed

Checked: the unit's blocker state and the status of MXP-01 to MXP-03 (C-2); the absence of `bonsai_mlx/` and of the test file (C-3); the symmetry of `blocked_by`, `unblocks` and `parallel_with` (C-4); the export names of the 13 modules against every downstream unit (C-7); the window in `hadamard.py` (C-8); the conftest rule (C-9); and, by a probe in `/tmp` on the venv Python 3.12.3, the lazy design of section 4 (C-11, 5 passed).

Assumed or reasoned, not run: the whole-suite count (A-1); criterion 5 at the merge of BMX-23 (A-2); the failure of criterion 5 on the BMX-05 branch (A-3), which the reviser may confirm; and the import of the parent package on the venv (A-4).
