---
id: MTC-01
title: "Persister kind and ModelPersister.require"
unit: units/MTC-01-persister-require.md
module: mac-torch-compat
phase: phase:torch-route
milestone: M7
based_on: 7af526a9da5a777a5ffa5677cb000970e885e374
status: planned
---

# MTC-01 — Plan: persister kind and require

This plan implements `units/MTC-01-persister-require.md`. It changes two files: `air_llm/airllm/persist/model_persister.py` (an edit) and `air_llm/tests/test_persister_require.py` (new). No other file changes. The plan was written on `7af526a`. The tree was clean when the planner checked it (no uncommitted change; `git status --short` empty).

Summary of the change: a pure function `persister_kind_for(platform)`, a classmethod `ModelPersister.require(kind)` that creates the persister of one kind or refuses the other kind, and `get_model_persister()` reads the platform through `persister_kind_for`. Nothing calls `require` yet; MTC-03 and MTC-09 add the calls.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | `persister_kind_for(platform: str) -> str` returns `"mlx"` for `"darwin"` and `"safetensors"` otherwise. It is a module-level function in `persist/model_persister.py`. | Unit MTC-01, Scope (first bullet); `modules/mac-torch-compat.md` K1 (lines 41 to 51) |
| D2 | `ModelPersister.require(kind)` accepts `"mlx"` and `"safetensors"`. Any other value raises `ValueError`. It is checked before the global is read, so a bad kind changes nothing. | Unit MTC-01, Scope (second bullet); plan decision D12 below |
| D3 | When the global is `None`, `require` creates the persister of the asked kind and stores it in the global. When the global holds a persister of the same kind, it returns that object. When it holds the other kind, it raises `RuntimeError`, names both kinds and the word `process`, and says to start a new process. The global is not changed on that path. | Unit MTC-01, Scope and Acceptance criteria 2 and 3; `plans/DECISIONS.md`, "Navigator decisions", MTC-OP1 ("Mixing is refused with a clear error whichever class comes first") |
| D4 | Refusal, not swapping: a second kind raises instead of replacing the global. | Unit MTC-01, Decisions (second bullet): an MLX model object that already exists "would otherwise load safetensors shards on its next token" |
| D5 | The kind of an existing persister comes from its class name: `MlxModelPersister` is `"mlx"`, `SafetensorModelPersister` is `"safetensors"`. Any other class raises `RuntimeError` naming the class. The same name test already exists at `air_llm/airllm/utils.py` (line 696) and `airllm_base.py` line 806, so the names are not changed. | Unit MTC-01, Scope (last bullet); CHECKED in 2.1 |
| D6 | `get_model_persister()` keeps its behaviour for code that does not ask for a kind: the platform's kind when none exists, the existing object otherwise. It does not call `require`. | Unit MTC-01, Decisions (third bullet); `modules/mac-torch-compat.md` "Cross-cutting decisions" (the macOS default stays MLX) |
| D7 | `get_model_persister()` calls `persister_kind_for` by its module-global name at call time. MTC-03's test patches `airllm.persist.model_persister.persister_kind_for`, so the patch must reach the call. | `units/MTC-03-base-class-requires-safetensors.md`, AC 3 (`test_constructor_does_not_use_the_platform_default`) |
| D8 | `get_model_persister()` reads `sys.platform` when it is called, through `import sys` at the top of the module. It does not use `from sys import platform`, which binds the value at import. | Unit MTC-01, Scope ("now written with `persister_kind_for(sys.platform)`"); `modules/mac-torch-compat.md` line 70 (one test sets `sys.platform` with `monkeypatch` for one call) |
| D9 | `"mlx"` imports `mlx_model_persister` lazily, inside the function, as today. | Unit MTC-01, Decisions (fourth bullet); CHECKED line 25 of the module |
| D10 | Tests are `linux-local`, run from `air_llm/` with the venv command T. No test re-imports the package under a patched platform. The platform change is one `monkeypatch.setattr(sys, "platform", ...)` around one call. | `units/README.md`, "Test environments" and "The Linux venv"; `modules/mlx-platform.md`, "Testing principles" (lines 38 to 41); `modules/mac-torch-compat.md` line 70 |
| D11 | The macOS-only branch (`get_model_persister()` on darwin) is tested on Linux by a mock of the platform: `monkeypatch.setattr(sys, "platform", "darwin")` for one call. The MLX class itself is the real `MlxModelPersister`, which imports and constructs on Linux with `mlx[cpu]` (the linux-local venv and both CI workflows install it; `tests/test_mlx_llama_generate.py` and LMX-01's `use_mlx_persister` already construct it on Linux). AC 4 and AC 6 start with `pytest.importorskip("mlx.core")`, as the unit says; in the linux-local venv they run, they do not skip. | Unit MTC-01, AC 4 and AC 6; orchestrator brief ("macOS-only branches must be testable on Linux by mocks"); see O1 |
| D12 | Plan decision: `require` validates `kind` first (D2), then reads the global. `_kind_of` is a module-level helper, not a method. The error texts are fixed in section 4. | Planner, this plan |
| D13 | Plan decision: the tests import the module through the tree that the LMX tests use, `..airllm.persist` (`air_llm.airllm`). | `plans/LMX-01.md`, D14 and C-6; `modules/mlx-platform.md` line 33 (both import styles work and are not converted) |
| D14 | Scope is closed: no change to `MlxModelPersister`, `SafetensorModelPersister`, `persist/__init__.py`, `utils.py`, `airllm_base.py` or any test other than the new file. | Unit MTC-01, Out of scope and Files; `units/README.md`, "Files that more than one unit changes" (`model_persister.py` is changed by MTC-01 only) |

## 2. Facts checked and assumed

### 2.1 Checked

Checked by reading the file, or by `find_spec` in a probe (no import, no test run).

- **C-1** `air_llm/airllm/persist/model_persister.py`: line 4 is `model_persister = None`; lines 11 to 30 are `get_model_persister`; lines 17 to 21 read the platform (`from sys import platform`, `if platform == "darwin"`); line 25 is the lazy MLX import; lines 28 and 29 are the safetensors branch. The file has no imports yet. The base methods are `model_persist_exist` (line 32), `persist_model` (line 35) and `load_model` (line 38), each `pass`. These match the unit's line numbers.
- **C-2** `air_llm/airllm/persist/__init__.py` is one line: `from .model_persister import ModelPersister`. `ModelPersister.require` is reached through that name, so no change there.
- **C-3** Call sites of `ModelPersister.get_model_persister()` in `air_llm/airllm/utils.py` are at lines 470, 678, 696, 754, 834 and 836 (six, as the unit says). The unit's line numbers (456, 664, 682, 739, 814, 816) are older: commit `534703b` (LMX-07) changed `utils.py`, and the unit text was not updated. Line 696 is the name test `type(...).__name__ == 'SafetensorModelPersister'`. The plan cites function names, not these lines. See O4.
- **C-4** `air_llm/airllm/airllm_base.py`: import of `ModelPersister` at line 21; `AirLLMBaseModel.__init__` at line 84; `find_or_create_local_splitted_path(` at line 150 (the call MTC-03 must precede); the name test `type(ModelPersister.get_model_persister()).__name__ != 'SafetensorModelPersister'` at line 806, inside `_setup_expert_streaming`, which is called at line 777.
- **C-5** `air_llm/airllm/airllm_llama_mlx.py` calls `get_model_persister()` at lines 275, 320, 347, 367, 416, 437 and 453 (seven places, as `plans/DECISIONS.md` says).
- **C-6** Tests that set the global: `tests/test_kimi_k3_split.py` lines 25 to 28 (a top-level `airllm` stub), lines 30 and 31 (import), line 35 (`_persister_mod.model_persister = SafetensorModelPersister()` at import time); `tests/test_qwen3_8_split.py` line 31 and `tests/test_qwen38_flash_next_split.py` line 31 do the same; `tests/test_split_single_file.py` line 31 uses `monkeypatch.setattr`; `tests/mlx_llama_fixtures.py` lines 85 to 89 (`use_mlx_persister`) and `tests/test_mlx_llama_generate.py` lines 76 to 80. Because collection runs the kimi import-time assignment, the global holds a safetensors persister before any test runs in a full session. Every test of this plan sets the global itself with `monkeypatch`, so it does not depend on that.
- **C-7** `tests/conftest.py` lines 9 to 14 import the real `mlx.core` and `mlx.nn` at collection and set `HAS_MLX`. Lines 20 to 32 add `collect_ignore` only on darwin without MLX.
- **C-8** `tests/test_mlx_rope_theta.py` lines 22 to 51 install a mock `mlx`, `mlx.core` and `mlx.nn` in `sys.modules` when a real `mlx.core` is not already loaded. The mock's `mlx.core` spec has `loader=None`. The mock has no `mlx.utils`.
- **C-9** Environments (probe with `find_spec`, nothing imported): `/usr/bin/python3` (3.12.3) has no `mlx` (`find_spec` gives `None`). The linux-local venv `$HOME/.venvs/airllm-bonsai` exists and its `mlx.core` is a Linux aarch64 extension module; `torch`, `safetensors` and `psutil` are present.
- **C-10** `units/MTC-03-base-class-requires-safetensors.md`: `blocked_by: [MTC-01]`; the call is `ModelPersister.require("safetensors")` before line 150; AC 2 and AC 3 use `pytest.importorskip("mlx.core")`; AC 3 patches `airllm.persist.model_persister.persister_kind_for`.
- **C-11** `units/MTC-09-mlx-llama-requires-mlx-persister.md`: `blocked_by` includes LMX-06 and MTC-01; the call is `require("mlx")` in the constructor before line 247; AC 1 asserts that the error text contains `mlx`, `safetensors` and `process`.
- **C-12** `units/DAM-09-torch-mps-route.md` line 39: "Step 4 (a) raises the `RuntimeError` of MTC-01 before any shard download of the second model."
- **C-13** `docs/apple-silicon-limitations.md` row F1 (line 44) cites `persist/model_persister.py` lines 17 to 26 for the platform choice. Those lines are still the platform check (C-1).
- **C-14** `modules/mac-torch-compat.md`: K1 at lines 41 to 51; "Cross-cutting decisions" at lines 66 to 71 (default stays MLX; one backend per process checked both ways; tests through arguments or `monkeypatch`; one MTC-01 test sets `sys.platform` for one call). `modules/mlx-platform.md` "Testing principles" at lines 38 to 41.
- **C-15** `plans/DECISIONS.md`: MTC-OP1 in "2026-12-01: Navigator decisions, delegated by the owner" (one persister per process, both directions); OP6 is RESOLVED (line 41 and line 87), so the MTC units are in scope. "Unit changes" records none for MTC-01. The unit file has no change note.
- **C-16** `units/README.md` line 183: `persist/model_persister.py` (MTC-01) is changed by one unit only. No row of the shared-files table (lines 161 to 176) names MTC-01 or `model_persister.py`. Line 76: `linux-local` runs in the venv with `mlx[cpu]`. Lines 82 to 101: the venv and command T.
- **C-17** Plans and units that name the files of this plan: `plans/MXP-02.md` line 48 lists MTC-01 as changing `persist/model_persister.py` and a new test. No other unit or plan changes either file. `plans/LMX-02.md` (the only plan changed since the session start) has no persister reference.
- **C-18** Git: HEAD `7af526a`; the tree was clean. Since the session started (`827a022`), `git diff --name-only 827a022 HEAD` lists only `plans/LMX-02.md`.
- **C-19** `air_llm/__init__.py` and `air_llm/tests/__init__.py` both exist, so `..airllm` from `air_llm/tests/` resolves to `air_llm.airllm`, as the LMX tests use it.

### 2.2 Read from the docs, not run

- **R-1** Unit MTC-01 and module `mac-torch-compat` as in section 1.
- **R-2** `units/README.md` test environments and the venv command. The planner did not run T.

### 2.3 Assumed (not run)

- **A-1** `import mlx.core` and `from ..airllm.persist.mlx_model_persister import MlxModelPersister` work in the linux-local venv (C-9 shows the module file is there; the done LMX-01 tests `tests/test_mlx_llama_generate.py` lines 13 to 19 and `tests/mlx_llama_fixtures.py` lines 86 to 89 do the same import and construction in that venv). AC 4 and AC 6 depend on it (D11); step 3 checks that they pass and do not skip.
- **A-2** `import air_llm.airllm.persist.model_persister` runs `air_llm/airllm/__init__.py` on Linux and succeeds, as the existing LMX tests do (they are the baseline; not run by the planner).
- **A-3** `safetensors.torch` imports in the venv (`safetensors` and `torch` are present, C-9).
- **A-4** Line 777 of `airllm_base.py` (C-4) is inside `__init__`, so the expert-streaming name test runs after `require("safetensors")` and sees the safetensors persister on a Mac. MTC-03 owns this claim.
- **A-5** No code path calls `get_model_persister()` before a torch class's constructor reaches `require`. Checked only for `airllm_base.py` and `utils.py` (C-3, C-4); MTC-03 confirms it.
- **A-6** With `sys.platform` patched to `"darwin"` for one call, nothing else in `get_model_persister()` or in the import and constructor of `MlxModelPersister` reads the platform (checked by reading: `mlx_model_persister.py` lines 1 to 11 are plain imports, its `__init__` at lines 60 to 63 only calls `super().__init__`). The darwin test is `linux-local` only.

## 3. Files to change

- `air_llm/airllm/persist/model_persister.py` (edit): add `import sys`; add `_KIND_OF_CLASS`, `persister_kind_for`, `_kind_of`, `_new_persister`; rewrite the body of `get_model_persister`; add the classmethod `require`. The three base methods and `__init__` stay.
- `air_llm/tests/test_persister_require.py` (new): eight tests, one per acceptance criterion (section 5).

No other file is read for writing and none is changed. In particular `persist/__init__.py`, `utils.py`, `airllm_base.py`, `airllm_llama_mlx.py` and `airllm_lora.py` are not touched.

## 4. Procedure

Work from `air_llm/`. `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Every run uses `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider`.

**Step 0. Baseline.** Run the three existing files that section 5 names (`tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_check_space.py`) and record the counts. The count may only grow in step 4.

**Step 1. Edit `model_persister.py`.** Final content of the changed part (the three base methods and `__init__` are unchanged):

```python
import sys

model_persister = None

_KIND_OF_CLASS = {"MlxModelPersister": "mlx", "SafetensorModelPersister": "safetensors"}


def persister_kind_for(platform: str) -> str:
    return "mlx" if platform == "darwin" else "safetensors"


def _kind_of(persister) -> str:
    name = type(persister).__name__
    if name not in _KIND_OF_CLASS:
        raise RuntimeError(
            f"The active persister is of class {name}, which is not a known persister kind "
            "(MlxModelPersister or SafetensorModelPersister)."
        )
    return _KIND_OF_CLASS[name]


def _new_persister(kind: str):
    global model_persister
    if kind == "mlx":
        from .mlx_model_persister import MlxModelPersister
        model_persister = MlxModelPersister()
    else:
        from .safetensor_model_persister import SafetensorModelPersister
        model_persister = SafetensorModelPersister()
    return model_persister


class ModelPersister:
    def __init__(self):
        pass

    @classmethod
    def get_model_persister(cls):
        if model_persister is not None:
            return model_persister
        return _new_persister(persister_kind_for(sys.platform))

    @classmethod
    def require(cls, kind: str):
        if kind not in ("mlx", "safetensors"):
            raise ValueError(f"unknown persister kind {kind!r}; use 'mlx' or 'safetensors'")
        if model_persister is None:
            return _new_persister(kind)
        active = _kind_of(model_persister)
        if active != kind:
            raise RuntimeError(
                f"This process already uses the {active} persister, and one process can use "
                f"one backend only, so the {kind} persister cannot be used here. Start a new "
                f"process to use the {kind} backend."
            )
        return model_persister

    # model_persist_exist, persist_model, load_model: unchanged
```

Points the implementer must keep:

- `get_model_persister` calls `persister_kind_for` by name at call time (D7). Do not bind it as a default argument or an alias.
- `_new_persister` declares `global`. `get_model_persister` and `require` only read the global, so they need no `global` statement.
- The conflict message contains `mlx`, `safetensors` and `process` whichever kind is active (MTC-01 AC 3, MTC-09 AC 1).
- An unknown class raises from `_kind_of`, so `require` raises for it even when the asked kind is valid (AC 7).
- On Linux without MLX, `require("mlx")` on an empty global raises the `ImportError` of the lazy import. Not wrapped (O3).

**Step 2. Write `tests/test_persister_require.py`.** Header: a docstring; `import sys`, `import pytest`; then

```python
from ..airllm.persist import model_persister as persist_module
from ..airllm.persist.model_persister import ModelPersister, persister_kind_for
from ..airllm.persist.safetensor_model_persister import SafetensorModelPersister
```

No `import types` and no stand-in module. The two MLX tests (AC 4 and AC 6) begin with `pytest.importorskip("mlx.core")` inside the test function (not at module level, so the other six tests run without MLX), then `from ..airllm.persist.mlx_model_persister import MlxModelPersister` inside the test, and assert `isinstance(..., MlxModelPersister)`. The class comes from the same `air_llm.airllm` tree as `persist_module`, so it is the class that the lazy import in `_new_persister` creates (D11, D13).

Each test sets the global with `monkeypatch.setattr(persist_module, "model_persister", value)` before it calls anything. `monkeypatch` restores it, so no test leaks into the kimi, qwen3_8 or split tests.

**Step 3. Run.** One command, to meet the "same run" criterion:

`T tests/test_persister_require.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_check_space.py`

All eight new tests pass; none is skipped (in the linux-local venv `mlx.core` imports, so AC 4 and AC 6 run). The three existing files give the step 0 counts, plus nothing failing.

**Step 4. Check the tree.** `git status --short` must show exactly `air_llm/airllm/persist/model_persister.py` and `air_llm/tests/test_persister_require.py`. No commit (the orchestrator commits). No install.

Error texts (fixed by this plan, referred to by the downstream units):

- `ValueError`: `unknown persister kind 'torch'; use 'mlx' or 'safetensors'`.
- `RuntimeError` on conflict: `This process already uses the {active} persister, and one process can use one backend only, so the {kind} persister cannot be used here. Start a new process to use the {kind} backend.`
- `RuntimeError` on an unknown class: `The active persister is of class {name}, which is not a known persister kind (MlxModelPersister or SafetensorModelPersister).`

## 5. One test for each acceptance criterion

All in `air_llm/tests/test_persister_require.py`, tag `linux-local`, run with T.

| AC | Test | What it asserts | Platform or MLX dependence |
|---|---|---|---|
| 1 | `test_kind_for_platform` | `persister_kind_for("darwin") == "mlx"`; `"linux"` and `"win32"` give `"safetensors"` | None (pure function) |
| 2 | `test_require_creates` | global set to `None`; `require("safetensors")` is a `SafetensorModelPersister`; a second call returns the same object | `safetensors` only |
| 3 | `test_require_conflict_raises` | global set to a `SafetensorModelPersister`; `require("mlx")` raises `RuntimeError`; the message contains `mlx`, `safetensors` and `process`; the global is the same object afterwards | None |
| 4 | `test_require_mlx` | `pytest.importorskip("mlx.core")`; global `None`; `require("mlx")` returns an `MlxModelPersister` (the real class, imported in the test) | Real `mlx.core` (linux-local venv has it, so it runs) |
| 5 | `test_require_invalid_kind` | `require("torch")` raises `ValueError`; the global is still `None` afterwards (D12) | None |
| 6 | `test_darwin_branch_of_get_model_persister` | `pytest.importorskip("mlx.core")`; global `None`; `monkeypatch.setattr(sys, "platform", "darwin")` (no module re-imported); `ModelPersister.get_model_persister()` returns an `MlxModelPersister` | Real `mlx.core`; the darwin branch is reached on Linux by the patched `sys.platform` for one call (D11, D8) |
| 7 | `test_unknown_persister_class` | global set to an instance of a local class `Other`; `require("safetensors")` raises `RuntimeError` whose text contains `Other`; the global is unchanged | None |
| 8 | `test_get_model_persister_unchanged` | global `None`; `get_model_persister()` returns a `SafetensorModelPersister` on the Linux host (linux-local only: on a Mac the answer is MLX, by design) | Host platform; this is the one test that reads the real `sys.platform` |

The run criterion (the unit's last AC, "still pass in the same run as this file") is step 3 of section 4.

## 6. Agreement with downstream and parallel units

**Downstream, blocked by MTC-01 (they start only after it):**

- **MTC-03** (`airllm_base.py`, `blocked_by: [MTC-01]`). Its constructor calls `ModelPersister.require("safetensors")` before line 150. It relies on: (a) the `require` signature and the `RuntimeError` of section 4; (b) `get_model_persister` reading `persister_kind_for` by module-global name, for its AC 3 patch (D7). With this plan, AC 3 passes because `require("safetensors")` does not call `persister_kind_for`. Its AC 2 and AC 3 use `importorskip("mlx.core")` and the real `MlxModelPersister`, as AC 4 and AC 6 here do (O1). MTC-03 must not change `model_persister.py`; it only calls `require`.
- **MTC-09** (`airllm_llama_mlx.py`, `blocked_by` includes LMX-06 and MTC-01). Its constructor calls `require("mlx")`. It relies on: (a) the conflict text (`mlx`, `safetensors`, `process`); (b) the class-name rule, so an `MlxModelPersister` set by LMX-01's `use_mlx_persister` is accepted (`plans/LMX-01.md`, D14 and the note at line 186). Its AC 3 creates a real `MlxModelPersister` on Linux, so it needs `mlx` (the linux-local venv has it; a plain Python does not, see O3). It also sets the global itself, as its unit says.
- **DAM-09**, step 4 (a): expects the `RuntimeError` of MTC-01 before any shard download of the second model. That holds when MTC-03's `require` runs before line 150, which is what MTC-03 does. The text is the one in section 4.
- **MTC-05** (after MTC-02 and MTC-03): uses the classes that MTC-03 made ask for the safetensors persister. It has no direct `require` call, so nothing here changes it.
- **MTC-04** (after MTC-03, `airllm_base.py`): no persister reference; not affected.

**Parallel with MTC-01 (`parallel_with` in the unit) and other units:**

- **MTC-06** (`airllm_lora.py`) and **MTC-07** (`inference_example.py`): no shared file, and neither file references a persister (grep, C-3 and C-16). No conflict in either merge order.
- **MXP-01 to MXP-08**: MXP-01 changes `tests/conftest.py` (done; C-7). No overlap with the two files.
- **LMX-02** (`airllm_llama_mlx.py`, planned): no persister reference in its plan; no overlap.
- **LMX-08** (`utils.py`, not planned): no overlap. Because MTC-01 cites no `utils.py` line, a line shift there does not affect this plan.
- **BMX units**: BMX-03 and BMX-04 exclude the persister (OP5). No BMX unit changes `model_persister.py`.
- **Existing split tests** (kimi, qwen3_8, qwen38_flash_next, split_single_file): none calls `require`; they set the global themselves. Run together with the new file in step 3 (C-6).

**Either merge order.** Neither file is changed by any other unit, so MTC-01 merges in either order with every unit. The two units that depend on it (MTC-03 and MTC-09) are blocked by it, so they cannot merge first. Both depend on the names and texts in section 4 only, so the merge order of MTC-03 and MTC-09 against each other is free.

**Test trees.** MTC-01's tests import `..airllm` (`air_llm.airllm`). The unit's ACs for MTC-03 and MTC-09 name `airllm.…` (top-level). Two trees hold two module objects, each with its own global (C-6; `plans/LMX-01.md` C-6). Each downstream test sets the global with `monkeypatch`, so this does not break them. The downstream planners choose one tree for their tests (O5).

## 7. Open points (decided by the planner, recorded here)

- **O1. AC 4 and AC 6 use `pytest.importorskip("mlx.core")` and the real `MlxModelPersister`, as the unit says (reviser; the draft replaced them with a stand-in module, which changed what the criteria test).** The tests are `linux-local`: the venv installs `mlx[cpu]` (`units/README.md`, "The Linux venv"), and so do both CI workflows (`.github/workflows/tests-linux.yml` line 28, `tests-macos.yml` line 34). There `conftest.py` loads the real MLX first (C-7), so `test_mlx_rope_theta.py` installs no mock (C-8) and the two tests run. Known limit outside linux-local: in a full run on a Python without MLX, the mock of `test_mlx_rope_theta.py` (collected earlier) is in `sys.modules`, so `importorskip` returns it and the lazy import fails on `mlx.utils`. No supported environment runs that way; the done MLX tests (`test_mlx_llama_generate.py`) also need the real MLX. The macOS-only branch is still tested on Linux by a mock, the patched `sys.platform` (D11).
- **O2. Test tree.** Decided: `..airllm` (D13), as the LMX tests do and as `plans/LMX-01.md` D14 requires for the MLX fixtures.
- **O3. `require("mlx")` without MLX.** Decided: no wrapping. On an empty global, the lazy import raises the `ImportError` of the MLX module. Consistent with `get_model_persister()` on darwin without MLX today. MTC-09's AC 3 needs the linux-local venv (it has MLX).
- **O4. Stale line numbers in the unit.** The unit's `utils.py` numbers (456, 664, 682, 739, 814, 816) predate LMX-07 (C-3). The plan uses function names and the current numbers. The unit text is not changed by the planner; the orchestrator may correct it. The other numbers in the unit (`model_persister.py` 4, 11 to 30, 17 to 21, 25; `airllm_base.py` 150, 806; `airllm_llama_mlx.py` 275 to 453) are current (C-1, C-4, C-5).
- **O5. Downstream test trees.** Left to MTC-03 and MTC-09 (section 6, "Test trees").
- **O6. Class-name rule is exact.** A subclass of `MlxModelPersister` is refused with `RuntimeError` (D5). Decided per the unit; no current subclass exists (C-1, C-6).
- **O7. Error wording.** Fixed in section 4 (the three texts). Chosen so that the words that MTC-09 and DAM-09 require are present.
- **O8. macOS run of the new test file.** Not in scope. AC 8 reads the real platform and is `linux-local` only. The macOS checks belong to DAM-09 and DAM-10.

## 8. Summary of checked and assumed

- Checked: the persister file, `persist/__init__.py`, the three call-site files (`utils.py`, `airllm_base.py`, `airllm_llama_mlx.py`), the existing tests that set the global, conftest and the mock file, the venv and system Python by `find_spec`, the unit and its downstream units (MTC-03, MTC-09, DAM-09), the module and README rules, DECISIONS, and git state (C-1 to C-19).
- Assumed: A-1 to A-6 in section 2.3. None of them was run. The planner ran no test and installed nothing.

## Review parts

The plan is small, so it has one part.

- **Part 1 (all of it).** Steps 0 to 4 of section 4 (baseline, edit `model_persister.py`, write `tests/test_persister_require.py`, the one run of step 3, the tree check) and the eight tests of section 5: `test_kind_for_platform`, `test_require_creates`, `test_require_conflict_raises`, `test_require_mlx`, `test_require_invalid_kind`, `test_darwin_branch_of_get_model_persister`, `test_unknown_persister_class`, `test_get_model_persister_unchanged`, plus the same-run criterion (AC 9) met by step 3.
