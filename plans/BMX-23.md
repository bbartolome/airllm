---
id: BMX-23
title: "Package init with lazy exports: one owner of bonsai_mlx/__init__.py, 32 names, PEP 562 __getattr__"
unit: units/BMX-23-package-init-lazy-exports.md
module: bonsai-mlx
phase: phase:foundations
milestone: M2
based_on: cd47bf9
status: planned
---

# BMX-23 — Plan: package init with lazy exports

This plan implements `units/BMX-23-package-init-lazy-exports.md` as revised in commit `cd47bf9`. It creates two files and changes no other file:

1. `air_llm/airllm/bonsai_mlx/__init__.py` (new; the directory is new too).
2. `air_llm/tests/test_bonsai_package_init.py` (new).

No code outside these two files changes. `air_llm/airllm/__init__.py` is not touched (MXP-05, BMX-16 and MTC-02 change it; a different file).

Revision note. The draft found that the former criterion 5 (`test_every_export_resolves_when_its_module_exists`) fails on `feat/bonsai-mlx` between the merges of BMX-05 and BMX-06, because `hadamard.py` then exists without `HadamardQuantizedEmbedding` (C-8, A-3). The draft proposed a per-name skip, which changes the criterion's wording (draft OP-1). The reviser instead split that criterion, unchanged, into the new unit BMX-24, blocked by BMX-06 (commit `cd47bf9`; section 8, OP-1). BMX-23 now has five criteria, and this plan meets each as written.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | One owner. BMX-23 creates `bonsai_mlx/__init__.py`; no other unit changes it. | Unit Decisions, bullet 1; `plans/DECISIONS.md` line 55 (Navigator decisions, "Shared file"); `units/README.md` "Files that more than one unit changes" (paragraph after the table); `modules/bonsai-mlx.md` "Package layout" row `__init__.py` ("BMX-23, and no other unit") | CHECKED (grep, section 2.1 C-5) |
| D2 | Lazy. The package imports no submodule and no `mlx`. Names are resolved by a module `__getattr__` (PEP 562). | Unit Scope and Decisions, bullet 3; `modules/bonsai-mlx.md` line 73 | CHECKED by probe (C-11) |
| D3 | The table has 13 modules and 32 names, exactly those of the unit Scope and of `modules/bonsai-mlx.md` "Package layout". | Unit Scope; module file | CHECKED: the counts add to 32 (5, 3, 1, 4, 2, 1, 5, 2, 2, 2, 3, 1, 1); each downstream "New" line names the same names (C-7) |
| D4 | `__all__ = sorted(_EXPORTS)`. `__dir__()` returns `list(__all__)` (a copy of `__all__`). | Unit Scope | Unit text |
| D5 | Module-level statements are exactly: the docstring, `_EXPORTS`, `__all__`, `__getattr__`, `__dir__`. `importlib` is imported inside `__getattr__`. | Unit Scope, "No other statement" | Planner choice (simplest reading of "no other statement"); `importlib` imports no `mlx` either way |
| D6 | `__getattr__` does not store the value in the module namespace. | Planner choice. Reason: a fake submodule set by `monkeypatch` (criterion 3) must not stay cached after the test. The unit text ("return `getattr(module, name)`") says the same | Planner choice; tested in AC3's test |
| D7 | A name not in `_EXPORTS` raises `AttributeError` with the text `module 'airllm.bonsai_mlx' has no attribute 'nope'`. | Unit Scope, last sentence of `__getattr__`; criterion 4 | Unit text |
| D8 | A missing submodule raises the `ModuleNotFoundError` of `importlib.import_module`. It is not caught. | Unit Out of scope, first bullet | CHECKED by probe (C-11) |
| D9 | Units and tests import from the submodules by full name. The lazy names are a convenience for users. | Unit Decisions, bullet 4 | Unit text |
| D10 | The tests need no submodule. Fake modules go into `sys.modules` with `monkeypatch.setitem`. | Unit Decisions, bullet 5 | Unit text |
| D11 | The test file has a top-level `import airllm.bonsai_mlx`, as the suite's other `airllm` tests do. MXP-01's rule then ignores it on macOS without `mlx`. | `air_llm/tests/conftest.py` line 16 (regex) and lines 20 to 32 (`modules_to_ignore`, `collect_ignore`), CHECKED by reading; `plans/MXP-01.md` D2 | Planner choice (simplest; follows the existing convention) |
| D12 | `AirLLMBonsaiMlx` is reached on Linux as `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`, and the lazy name resolves to that same object. No export from `airllm` on Linux. | `plans/DECISIONS.md` line 29 (OP8); BMX-16 Out of scope (line 29) | Consistent with OP8 |
| D13 | `auto_model.py` will import `airllm.bonsai_mlx.config` at top level (BMX-16). That works without `mlx` only because this `__init__` imports nothing eagerly. So nothing else may be added to the file. | BMX-16 Decisions (line 37); `modules/bonsai-mlx.md` line 73; unit Why | Unit text and downstream text agree. (The draft also cited S1; S1 is about the `config.json` download and does not bear on this.) |
| D14 | Python 3.12 (venv). PEP 562 `__getattr__` exists from Python 3.7 on. | Unit Decisions, bullet 3 | CHECKED: venv Python 3.12.3 (C-11) |
| D15 | The test that each export is the object of its present submodule is not part of this unit. It belongs to BMX-24, which appends it to the same test file after BMX-06. This plan leaves `EXPECTED` and `PACKAGE_DIR` at module level of the test file, where BMX-24 reuses them. | Unit Out of scope, last bullet; `units/BMX-24-package-exports-resolve.md`; `units/README.md` shared-file row of `test_bonsai_package_init.py` | Revision `cd47bf9` |

Not affected by this plan: OP1 (the sampler default), OP5 (no split of other units), OP10 (batch size), S1, S2. No decision of `plans/DECISIONS.md` is changed by this plan.

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** `feat/bonsai-mlx` is at `cd47bf9` (the revision commit). The only local branches are `feat/bonsai-mlx` and `main`; no `unit/BMX-23` branch exists. LMX-07 is done and its branch is gone.
- **C-2** `plans/MXP-01.md`, `plans/MXP-02.md` and `plans/MXP-03.md` each have `status: done`. So `blocked_by: MXP-01` is satisfied, and BMX-23 is available (`plans/QUEUE.md`, row 1).
- **C-3** `air_llm/airllm/bonsai_mlx/` does not exist. `air_llm/tests/test_bonsai_package_init.py` does not exist. `air_llm/airllm/__init__.py` exists, and its non-darwin branch imports `.airllm_base`, `.auto_model`, `.utils` and the family modules inside `try`. Its darwin branch imports `.airllm_llama_mlx`.
- **C-4** `blocked_by` and `unblocks` agree. BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12 and BMX-24 list BMX-23 in `blocked_by`, and BMX-23's `unblocks` lists these seven. `parallel_with` of BMX-23 (BMX-02, LMX-01, LMX-02, LMX-08, MTC-03, MXP-06, MXP-07) lists BMX-23 back. The waves in `units/README.md` put BMX-23 in wave 1 with those units.
- **C-5** No unit or module file names `bonsai_mlx/__init__.py` as a file to change, except BMX-23. The other `__init__` mentions are `air_llm/airllm/__init__.py` (BMX-16, MTC-02, MXP-05), class constructors (`__init__(self, ...)`), and the row of the package-layout table in `modules/bonsai-mlx.md` that describes this same file. Grep of `units/` and `modules/` for `import \*`, `hasattr(` and `from airllm.bonsai_mlx import` gives no match.
- **C-6** The unit file was changed once, by the revision split `cd47bf9`: the former criterion 5 moved unchanged to BMX-24, and an Out-of-scope bullet names BMX-24. The other criteria are unchanged.
- **C-7** The export names of the downstream units agree with the table (D3). Checked by reading the "New" line or the Scope of each unit: BMX-01 `config.py` (five names); BMX-03 `keymap.py` (three); BMX-04 `loader.py` (`BonsaiWeights`); BMX-05 `hadamard.py` (`hadamard_transform`, `HadamardQuantizedLinear`, `make_linear`); BMX-06 appends `HadamardQuantizedEmbedding` to `hadamard.py`; BMX-07 `rope.py` (two); BMX-08 `attention.py` (`BonsaiAttention`); BMX-09 `gated_delta.py` (five); BMX-10 `gdn.py` (two); BMX-11 `block.py` (two) and `cache.py` (two); BMX-12 `sampling.py` (three, interface I7); BMX-13 `source.py` (`resolve_pack_dir`) and `model.py` (`AirLLMBonsaiMlx`); BMX-17 adds no name to `source.py`; BMX-14 and BMX-15 add methods to `model.py` only.
- **C-8** BMX-05 creates `hadamard.py` with three names (BMX-05 line 19). BMX-06 appends the fourth (BMX-06 line 19). BMX-06 is blocked by BMX-05. So for one state on `feat/bonsai-mlx`, `hadamard.py` exists and `HadamardQuantizedEmbedding` is not defined. Every other submodule is created by its owning unit with all of its names. This is the only such window in the table, and it is why the former criterion 5 moved to BMX-24 (blocked by BMX-06).
- **C-9** `air_llm/tests/conftest.py` has `_TOP_LEVEL_AIRLLM = re.compile(r"^(from|import)\s+(\.\.)?airllm", re.MULTILINE)` (line 16), `modules_to_ignore` (line 20) and `collect_ignore = ...` (line 32). The regex matches `import airllm.bonsai_mlx as bonsai_mlx` at the start of a line.
- **C-10** `.gitignore` line 7 ignores `__pycache__`.
- **C-11 (probe, by the planner).** A prototype of the `__init__.py` of section 4, step 1, and a test file with the same logic as the planner's draft tests were run in `/tmp` with the venv Python (3.12.3) and `python -m pytest -q -p no:cacheprovider`. The directory was removed afterwards. Results: the file-path load in a fresh interpreter imported no `mlx` key and no `airllm.bonsai_mlx.` key. `__all__` had 32 names and was sorted. A monkeypatched fake submodule resolved, and the name was not stored in the module afterwards. An unknown name raised `AttributeError`. `pkg.BonsaiKeyIndex` raised `ModuleNotFoundError` while `keymap.py` was absent, and so did `from airllm.bonsai_mlx import *`. `dir(pkg)` equalled `__all__`. The probe did not run the exact test file of section 4. That is for the implementer.
- **C-12 (read).** `docs/apple-silicon-review.md` lines 30 and 31, and `docs/apple-silicon-limitations.md` rows F1, F7, F9 (lines 44, 50, 52) and P4 (line 250), cite `air_llm/airllm/__init__.py`. They concern the existing darwin export and the MLX import guard, not `bonsai_mlx/__init__.py`. No row names BMX-23, and `units/README.md` "Traceability" has no row for it. So this unit implements no change ID.

### 2.2 Read from the documents, not run

- The text of criteria 1 to 5 and of the Scope list is taken from the unit file as of `cd47bf9`. The count of 32 is the planner's count (C-7).
- The whole suite must show 0 failed after every merge (`units/README.md` M1 row). This is the rule the former criterion 5 would have broken at the BMX-05 merge.

### 2.3 Assumed (not run)

- **A-1** `T tests` on the current `feat/bonsai-mlx` has no failure. MXP-02 and MXP-03 are done. Not run by the planner or the reviser. The expected change is that the count rises by exactly 4 passed, because the file adds 4 tests.
- **A-3** The former criterion 5, as worded, fails in the window of C-8: `getattr(hadamard, "HadamardQuantizedEmbedding")` raises `AttributeError`, and `__getattr__` lets that error reach the caller. Reasoned from the code, not run. It is the cause of the split, and no longer a property of this plan.
- **A-4** The parent package `airllm` imports on the Linux venv with `mlx[cpu]` (the suite does this today; V13 in `units/README.md`). The three tests that import `airllm.bonsai_mlx` by name depend on it.

## 3. Files to change

Exactly two new files. The implementer changes no other file and does not change the unit file or the plan.

1. `air_llm/airllm/bonsai_mlx/__init__.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_package_init.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/__init__.py`, `air_llm/tests/conftest.py`, every unit file, `plans/DECISIONS.md`, `plans/BMX-23.md` (the orchestrator commits it).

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

**Step 2. Create `air_llm/tests/test_bonsai_package_init.py`.** Its content is exactly this: four tests, one for each pytest criterion. `EXPECTED` and `PACKAGE_DIR` stay at module level, because BMX-24 appends its test to this file and reuses them (D15). Do not add the test of BMX-24 here.

```python
"""Tests of the lazy exports of airllm.bonsai_mlx (BMX-23)."""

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
```

**Step 3. Run the checks.** From `air_llm/` of the worktree, with `-rs` so that a skip prints its reason:

1. `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests/test_bonsai_package_init.py` gives `4 passed` and no skip line.
2. `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests` (the whole suite, with no deselect: MXP-02 and MXP-03 are done). It must show no failure. The count of passed tests is 4 higher than the same run on the commit before this unit. The implementer records that count before the change.
3. `git status --short` shows exactly `?? air_llm/airllm/bonsai_mlx/` and `?? air_llm/tests/test_bonsai_package_init.py`, and nothing else.

**Step 4. Commit to `unit/BMX-23`** with the message `feat(BMX-23): package init with lazy exports and its tests`, by path: `git add -- air_llm/airllm/bonsai_mlx/__init__.py air_llm/tests/test_bonsai_package_init.py`, then `git commit -m "..." -- air_llm/airllm/bonsai_mlx/__init__.py air_llm/tests/test_bonsai_package_init.py`. The implementer does not mark the checkboxes of the unit file and does not change the plan.

**Negative control (not a criterion; the implementer records it in the report).** Add `import mlx` as the first line of `__init__.py` in a scratch copy, and run test 1 against it: it must fail. Then restore the file. This shows that AC1 has teeth.

## 5. One test for each acceptance criterion

The check command is T from `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>` (this plan adds `-rs`).

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_package_init.py::test_import_is_lazy` | `1 passed`, no skip | new, Step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_package_init.py::test_export_table` | `1 passed` | new, Step 2 |
| AC3 | `linux-local` | `T tests/test_bonsai_package_init.py::test_name_resolves_to_its_module` | `1 passed` | new, Step 2 |
| AC4 | `linux-local` | `T tests/test_bonsai_package_init.py::test_unknown_name` | `1 passed` | new, Step 2 |
| AC5 | `linux-local` | `git status --short` before the commit (not a pytest test) | exactly the two entries of Step 3, item 3 | command, Step 3 |

All five criteria are met as written. The former criterion `test_every_export_resolves_when_its_module_exists` is BMX-24's (D15).

## 6. Agreement with the downstream units and the other units of the shared-file table

- **BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12** (blocked by BMX-23) each create their submodule with the names of D3 (C-7). None edits `__init__.py` or the test file, and none imports a name from the package: their tests import from the submodule (BMX-01's subprocess test loads `config.py` by path). So they agree with D1 and D9. None of the four tests of this plan imports a real submodule, so no merge order of these units can make them fail.
- **BMX-05 then BMX-06.** In the window between them (C-8) this plan's tests still pass: none of them asks for a `hadamard` name. The suite stays at 0 failed.
- **BMX-24** (blocked by BMX-23 and BMX-06) appends one test to `tests/test_bonsai_package_init.py` and reuses `EXPECTED` and `PACKAGE_DIR`, and adds `import importlib` (its Scope). This plan keeps both names at module level and does not use `importlib` itself, so the import list is BMX-24's to extend. The order is fixed by `blocked_by` (shared-file row in `units/README.md`).
- **BMX-04, BMX-08, BMX-10, BMX-11, BMX-13** create their submodules with all the names of their table row (C-7). Nothing changes for them.
- **BMX-14, BMX-15, BMX-17** add methods or a branch to `model.py` and `source.py` and add no export name. No change for this plan.
- **BMX-16** (blocked by BMX-13, MXP-05) imports `airllm.bonsai_mlx.config` at the top of `auto_model.py` and does so without `mlx` (D13). PEP 562 needs no eager import for `from .bonsai_mlx.config import ...`, so BMX-16 agrees. Its `airllm/__init__.py` edit is a different file.
- **BMX-18** lists `tests/test_bonsai_package_init.py` in its closure test run. With BMX-24 merged or not, the file passes at that point (all submodules of BMX-18's closure are complete), so BMX-18's verdict does not depend on it.
- **BMX-02, LMX-01, LMX-02, LMX-08, MTC-03, MXP-06, MXP-07** list BMX-23 as `parallel_with`. None of their files is one of the two files of this plan. MXP-06 and MXP-07 run the whole suite in CI on Linux with `mlx[cpu]`, so the new test runs there too.
- **Other plans.** `plans/` holds no other draft or planned plan; MXP-01, MXP-02, MXP-03 and LMX-07 are done and change neither file.
- The conftest rule of MXP-01 (D11) applies to the new test file because of its top-level import. The file is ignored on macOS without `mlx`. The DAM run (DAM-01) is the only real check there.

## 7. Review parts

One part (a small plan).

| Part | Steps | Tests of its acceptance criteria |
|---|---|---|
| P1 — package init and its tests | Step 1, Step 2, Step 3, Step 4, negative control | AC1 `test_import_is_lazy`, AC2 `test_export_table`, AC3 `test_name_resolves_to_its_module`, AC4 `test_unknown_name`, AC5 `git status --short` |

## 8. Open points

- **OP-1 (RESOLVED by revision `cd47bf9`).** The former criterion 5 could not hold, as worded, on the branch where BMX-05 is merged and BMX-06 is not (C-8, A-3), and the suite must show 0 failed after every merge. The reviser split that criterion, with its text unchanged, into BMX-24, blocked by BMX-23 and BMX-06 (phase `phase:hardening`, M5, wave 4; it blocks only DAM-01). After BMX-06 every present submodule has all its names, so the literal file-level skip is correct in every later merge order. No criterion text was changed, and no per-name skip is used.
- **OP-3 (accepted by the unit).** Until the owning unit merges, `hasattr(airllm.bonsai_mlx, name)` and `from airllm.bonsai_mlx import *` raise `ModuleNotFoundError`, not `AttributeError` (D8, C-11). No unit uses either form (C-5), so the units do not depend on it.
- **OP-4 (settled by D11).** On macOS without `mlx`, the file is ignored by MXP-01's rule, since it imports `airllm` at top level. Not run here.

## 9. Summary of checked and assumed

Checked: the unit's blocker state and the status of MXP-01 to MXP-03 (C-2); the absence of `bonsai_mlx/` and of the test file (C-3); the symmetry of `blocked_by`, `unblocks` and `parallel_with` (C-4); the export names of the 13 modules against every downstream unit (C-7); the window in `hadamard.py` (C-8); the conftest rule (C-9); and, by the planner's probe in `/tmp` on the venv Python 3.12.3, the lazy design of section 4 (C-11).

Assumed or reasoned, not run: the whole-suite count (A-1); the failure of the former criterion 5 in the window (A-3), the cause of the split; and the import of the parent package on the venv (A-4).
