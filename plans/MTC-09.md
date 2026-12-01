---
id: MTC-09
title: "MLX Llama requires the MLX persister"
unit: units/MTC-09-mlx-llama-requires-mlx-persister.md
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
based_on: b1e299e
status: planned
---

# MTC-09 — Plan: MLX Llama requires the MLX persister

This plan implements `units/MTC-09-mlx-llama-requires-mlx-persister.md`. It changes two files: `air_llm/airllm/airllm_llama_mlx.py` (one three-line insertion in `AirLLMLlamaMlx.__init__`) and `air_llm/tests/test_mlx_llama_requires_mlx_persister.py` (new, three tests). No other file changes. The plan was written on `b1e299e` with a clean tree (`git status --short` empty when checked). The blockers are done: LMX-06 (`plans/LMX-06.md`, status done, code at `2fc810d`), MTC-01 (`plans/MTC-01.md`, status done) and MTC-03 (`plans/MTC-03.md`, status done). The planner ran no test and no probe; every check was a read, a grep or an `ls`. The reviser ran one read-only probe (R-1, section 2.1); it changed no file.

Summary: `ModelPersister.require("mlx")` goes after the argument checks and the attribute block, directly before the split. With no persister yet, it creates the MLX persister on every system. With a safetensors persister active, the constructor raises MTC-01's `RuntimeError` before any split and before any download.

Main findings:

1. The unit's line numbers are stale. The unit's Why (lines 275, 320, 347, 367, 416, 437, 453) and Scope ("line 247 today") predate LMX-06. At `b1e299e` the constructor spans lines 331 to 374, the compression check is at 335 to 338, the warnings at 339 to 345, the attributes at 347 to 352, and the split call at 356 to 361. The insertion goes after the blank lines 353 to 355. The anchor is the text of the split call.
2. The seven `get_model_persister()` calls are at lines 384, 432, 461, 481, 530, 551 and 567. None is inside `__init__`. Line 384 is in `load_lm_head_weights` (377 to 390). The other six are in `model_generate` (417 onward). All run after the constructor, so one check in the constructor covers them (MTC-OP1).
3. The test tree matters. The unit's AC 1 names the top-level `airllm` tree. The fixtures the generate tests use (`tiny_dir`, `use_mlx_persister`) patch the other tree, `air_llm.airllm`. The new file uses the top-level tree throughout, so the class, the split patch and the base class share one global.
4. The three tests build the class from the path `"x"` with the split patched. None reads a checkpoint, so none needs `tiny_dir`. This corrects the prior worker's fact (section 2.3).
5. The prior worker's constructor order is correct (section 2.3).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | `ModelPersister.require("mlx")` is added once, in `AirLLMLlamaMlx.__init__`, after the attribute block and directly before the `find_or_create_local_splitted_path` call. The order in the constructor becomes: compression check, warnings, attributes, `require("mlx")`, split. | Unit MTC-09, Scope bullet 1; `plans/DECISIONS.md` line 49 (MTC-OP1, one persister per process, checked both ways); CHECKED order (C-9) |
| D2 | The split must follow the check, because the split persists through the global. The persister calls of `utils.py` are at lines 470, 678, 696, 754, 834 and 836 (grep, C-13). | Unit MTC-09, Decisions bullet 2 (its line range "664 to 816" is stale) |
| D3 | No other line of the constructor changes. The compression check (LMX-06) and the warnings (LMX-06) stay as they are. No `get_model_persister()` is added to the constructor. | Unit MTC-09, Decisions bullet 1 and Scope; `plans/LMX-06.md` section 1, D1 to D3 |
| D4 | The error text is the one `ModelPersister.require` already raises. No message is written in `airllm_llama_mlx.py`. With the safetensors persister active, the text names `safetensors`, `mlx` and `process` (AC 1). | Unit MTC-09, AC 1; `persist/model_persister.py` lines 44 to 56 (CHECKED, C-8); `plans/MTC-01.md` D3 |
| D5 | The three new tests and their patches use the top-level package: `from airllm import airllm_llama_mlx`, `from airllm import airllm_base`, `from airllm.persist import model_persister`. One tree throughout the file, so the patched globals are the ones the classes under test read (C-18, R-1). | Unit MTC-09, AC 1 (names `airllm.airllm_llama_mlx`); `plans/MTC-03.md` D8 and section 6.2 (asks the MTC-09 planner to follow the top-level tree); `plans/MTC-01.md` line 225 ("Test trees": two trees, two globals) |
| D6 | Each test sets the global with `monkeypatch.setattr(..., None)` before anything else, and patches the split on the module that uses the name. | Unit MTC-09, Decisions bullet 3; `air_llm/tests/test_kimi_k3_split.py` line 35 (sets the top-level global to a safetensors persister at import time, so a test that does not reset it inherits that persister; CHECKED) |
| D7 | No `tiny_dir`, no `use_mlx_persister`, no real checkpoint. Each test builds the class from `"x"` with the split patched. | Unit MTC-09, ACs 1 to 3; `air_llm/tests/test_mlx_llama_generate.py` lines 28 to 31 (`tiny_dir` is local to that module and patches the `air_llm.airllm` tree, D5); `air_llm/tests/mlx_llama_fixtures.py` lines 84 to 89 |
| D8 | The split stand-ins are `_raise_marker` (raises a marker exception, which the test expects) and `_fail_split` (calls `pytest.fail`, which the test must not reach). | Unit MTC-09, AC 1 ("fail the test when called") and AC 2 ("before its own split is called"); pattern of `plans/MTC-03.md` section 3.2 |
| D9 | The file starts with `pytest.importorskip("mlx.core")`, before any import of the package. | Unit MTC-09, Scope bullet 2; `air_llm/tests/test_mlx_llama_generate.py` line 13 (same pattern) |
| D10 | The comment and statement follow the wording of `airllm_base.py` lines 162 and 163 (MTC-03). The change is a pure insertion of three lines. | `air_llm/airllm/airllm_base.py` lines 162 to 163 (CHECKED, C-10); `plans/LMX-06.md` D8 (no edit beyond what the unit asks) |
| D11 | Scope is closed: `airllm_llama_mlx.py` and the new test file only. Not changed: `persist/`, `utils.py`, `airllm_base.py`, `auto_model.py`, `conftest.py`, `mlx_llama_fixtures.py`, `test_mlx_llama_generate.py`, the docs, the README and every Bonsai file. | Unit MTC-09, Out of scope and Files; `units/README.md` lines 176 and 183 (no other unit shares the new file); C-16 (no Bonsai file uses the persister) |
| D12 | Behaviour on Linux: the MLX class now asks for the MLX kind, where it used the platform default before (safetensors on Linux). Only direct construction is affected. `auto_model.py` sends Llama to the MLX class only on macOS (line 115 gate, line 134). | Unit MTC-09, Decisions bullet 2; `air_llm/airllm/auto_model.py` lines 115 and 134 (CHECKED, C-12); `plans/DECISIONS.md` line 49 |

## 2. Facts checked and assumed

### 2.1 Checked

Each item was read or grepped at `b1e299e`. Nothing was run.

- **C-1** Unit `units/MTC-09-mlx-llama-requires-mlx-persister.md`, read in full. Front matter: `blocked_by` LMX-06, MTC-01 and MTC-03; `unblocks` DAM-09 and MTC-08.
- **C-2** `modules/mac-torch-compat.md` and `modules/llama-mlx.md`, read in full. Module graph (line 31) lists MTC-09 "needs 01; after LMX-06" and omits MTC-03 (see OP-6). "Cross-cutting decisions" line 67 states the two-way check.
- **C-3** `plans/LMX-06.md`, read in full (status done, review approved, code `2fc810d`). `plans/MTC-03.md`, read in full (status done). `plans/MTC-01.md`, lines 1 to 150 read; line 225 (the "Test trees" paragraph) and open point O5 read by grep.
- **C-4** `plans/DECISIONS.md`: grep for MTC-09, MTC-OP1 and LMX-06; lines 40 to 60 read. MTC-OP1 is line 49; its reason (line 50) quotes the pre-LMX-06 line numbers.
- **C-5** `units/README.md`: lines 70 to 101 (test environments and command T), lines 161 to 183 (shared-file table: `airllm_llama_mlx.py` row at line 176, `test_mlx_import_regression.py` at 179, `test_mlx_llama_generate.py` at 180; lines 183 to 185 on persister and BMX files).
- **C-6** Downstream units: `units/MTC-08-readme-torch-backend.md`, read in full (blocked by MTC-09; scope line 21 names the "new process" error). `units/DAM-09-torch-mps-route.md` lines 1 to 12, 23 and 30 to 40 (step 4 (b) and its acceptance line 40). `units/MTC-03-base-class-requires-safetensors.md` by grep: line 10 (`unblocks` MTC-09) and line 30 (the other order is refused by MTC-09).
- **C-7** `docs/apple-silicon-limitations.md`: grep for persister, process, backend and MLX Llama rows. Row F1 (line 44) and row P14 (line 260) read. No row describes the mixing refusal, so no doc row needs MTC-09.
- **C-8** `air_llm/airllm/persist/model_persister.py`, read in full (65 lines). `_kind_of` lines 12 to 19; `get_model_persister` lines 37 to 41; `require` lines 43 to 56, with the kind check at line 45, the mismatch check at lines 49 and 50, and the message at lines 51 to 55.
- **C-9** `air_llm/airllm/airllm_llama_mlx.py`: imports (grep: line 17 `from .persist import ModelPersister`, lines 20 and 21 import `find_or_create_local_splitted_path`); lines 266 to 374 read (helpers, `_layer_weights` at 288 to 303, the class header at 306, `__init__` at 331 to 374); lines 417 to 470 and 520 to 570 read (the loops of `model_generate`). The persister calls are at lines 384, 432, 461, 481, 530, 551 and 567 (grep, all after line 374).
- **C-10** `air_llm/airllm/airllm_base.py`: lines 41 to 53 (`restore_relocated_transformers_symbols`, imports transformers modules only), lines 94 to 170 read. Order: `LayeredProfiler()` (141), `check_compression_supported` (148), `restore_relocated_transformers_symbols()` (158), `set_layer_names_dict()` (160), `require("safetensors")` (163), split (165). Nothing before line 163 reads the disk or the network. `require` is already in place from MTC-03.
- **C-11** Tests: `air_llm/tests/test_mlx_llama_generate.py` lines 1 to 100 and 128 to 141 (imports, `tiny_dir`, the generate tests, `test_tiny_model_with_llama3_scaling_generates`, which calls `use_mlx_persister` first). `air_llm/tests/mlx_llama_fixtures.py` lines 1 to 20 and 64 to 95 (`build_tiny_llama`, `use_mlx_persister`). `air_llm/tests/test_kimi_k3_split.py` lines 18 to 40 (line 35 assigns the top-level global at import). `air_llm/tests/test_bonsai_model_init.py` lines 98 to 118 (`test_signature_matches_llama_class` at line 103). `air_llm/tests/conftest.py` lines 1 to 20 (the real `mlx.core` is imported before collection, lines 9 to 14). Grep over `air_llm/tests`: the only tests that construct `AirLLMLlamaMlx` are in `test_mlx_llama_generate.py`, and each sets the global first.
- **C-12** `air_llm/airllm/auto_model.py` lines 113 to 134: the Mac gate (`if is_on_mac_os and backend != "torch":`, line 115) calls `AutoModel.get_architecture` before the MLX class is built (a config request, not a shard); `return AirLLMLlamaMlx(...)` at line 134, with user keyword arguments passed unchanged.
- **C-13** Persister calls in `air_llm/airllm/utils.py` (grep): lines 470, 678, 696, 754, 834 and 836.
- **C-14** Git: `HEAD` is `b1e299e`; `git status --short` prints nothing. `plans/MTC-09.md` does not exist before this write. `air_llm/tests/test_mlx_llama_requires_mlx_persister.py` does not exist (`ls` of `air_llm/tests` finds only `test_base_requires_safetensors.py` and `test_persister_require.py` among the related names).
- **C-15** Plans that mention `airllm_llama_mlx.py` (grep): every unit plan is `status: done` (`plans/DECISIONS.md` and `plans/QUEUE.md` have no status line and are not unit plans). No draft or planned plan changes that file, so the MTC-09 hunk has no competing edit.
- **C-16** Bonsai: grep for `persist` under `air_llm/airllm/bonsai_mlx` finds nothing. The Bonsai class uses no persister (unit, MTC-08 scope line 21).
- **C-17** `air_llm/airllm/__init__.py` line 17 imports `AirLLMLlamaMlx` inside `if is_on_mac_os:` (lines 16 to 19, read by the reviser). On Linux the package `__init__` does not import the MLX class; `from airllm import airllm_llama_mlx` imports the submodule directly.
- **C-18 (reviser) Two trees, and why the top-level tree is right here.** `air_llm/__init__.py` and `air_llm/tests/__init__.py` exist, so pytest (rootdir insertion) imports test modules as `air_llm.tests.<name>`, and `..airllm` in a test means `air_llm.airllm`. Command T runs `python -m pytest` from `air_llm/`, which puts `air_llm/` on `sys.path`, so `from airllm import ...` loads the same files a second time as the top-level `airllm` tree, with its own `model_persister` global. The MTC-03 tests (`tests/test_base_requires_safetensors.py` lines 3 to 5) and `tests/test_kimi_k3_split.py` (line 35) use the top-level tree; `test_mlx_llama_generate.py` and `mlx_llama_fixtures.py` use `air_llm.airllm`. Inside the new file every name comes from the top-level tree, so `airllm.airllm_llama_mlx.ModelPersister`, `airllm.airllm_base.ModelPersister` and `persist_module.ModelPersister` are one class reading one global, and the patched `find_or_create_local_splitted_path` is the module global each constructor calls (both modules import the name with `from .utils import ...`, so patching `utils` would not work). Note: `test_kimi_k3_split.py` installs a stub `airllm` package (no `__init__` run) when `airllm` is not yet imported; submodule imports such as `from airllm import airllm_llama_mlx` still resolve through its `__path__`, so the new file works in either collection order.
- **R-1 (reviser probe, read-only, `PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1`, linux-local venv, from `air_llm/`).** `from airllm import airllm_llama_mlx, airllm_base` and `from airllm.persist import model_persister` import; `ModelPersister` is the same object in all three. With the split of the MLX module patched to raise a marker and the global `None`, `AirLLMLlamaMlx("x")` reaches the split (compression, device and dtype checks pass with the defaults; the attribute block only calls `set_layer_names_dict` and `psutil.virtual_memory`), so the inserted line will run on `"x"`. After `ModelPersister.require("mlx")`, `AirLLMBaseModel("x")` with its split patched raises `RuntimeError` before the split, text: "This process already uses the mlx persister, and one process can use one backend only, so the safetensors persister cannot be used here. Start a new process to use the safetensors backend." This contains the `match` string of test 2 (`already uses the mlx persister`). The base constructor reaches `require` on `"x"` because nothing before line 163 reads the path (C-10). `git status --short` stayed empty.

### 2.2 Assumed (not run)

- **A-1** (now checked, R-1) The top-level package `airllm` imports on the linux-local venv, so `from airllm import airllm_llama_mlx` works.
- **A-2** (now checked, R-1: `airllm_llama_mlx` imports `mlx.core` at its top) `mlx.core` imports in the linux-local venv (`mlx[cpu]`, `units/README.md` lines 82 to 92).
- **A-3** Module-level fixtures and `pytest.fail` behave in the standard way: `pytest.fail` raises a `BaseException` subclass that `pytest.raises(RuntimeError)` does not catch, so a reached split makes the test fail rather than pass. Standard pytest behaviour; not run.
- **A-4** Full-suite counts. The planner did not measure the baseline. `plans/LMX-06.md` (review result) records, at `2fc810d`, generate 25 passed, import 2 passed, input types 4 passed, rope `--noconftest` 14 passed, and a whole-suite run with `--deselect tests/test_automodel.py` at 327 passed, 10 skipped. Those are recorded, not re-run, and they use a different deselect set from AC 5.
- **A-5** On macOS the AutoModel gate's config request (C-12) is the only network access before the MLX class refuses. Not run on a Mac (DAM-09 is the check).
- **A-6** (now checked, C-17) `air_llm/airllm/__init__.py` line 17 sits in the macOS branch.

### 2.3 Prior worker's facts: verdicts

| Fact (as given) | Verdict | Evidence |
|---|---|---|
| Constructor order after this unit: compression check, warnings, attributes, `require("mlx")`, then split | Confirmed | Compression 335 to 338, warnings 339 to 345, attributes 347 to 352, blank 353 to 355, split 356 to 361 (C-9) |
| The `{il}` log lines "at about 516/534" are stale and stay untouched | Confirmed, with new numbers | In the decode loop (`for i` at 543) the `record_memory` lines 544 (`before layer {il}`) and 562 (`after layer {il}`) use the prefill loop's `il`. The prefill lines 458 and 476 are correct. This unit touches none of them |
| The `test_bonsai_model_init` signature test must stay green | Confirmed | `air_llm/tests/test_bonsai_model_init.py` line 103 compares parameter names. This unit changes no signature |
| New tests that build the class use `tiny_dir` (MTC-09 relies on it) | Not confirmed; wrong for this unit | The unit's ACs build from `"x"` with the split patched (C-1). `tiny_dir` is local to `test_mlx_llama_generate.py` and patches the `air_llm.airllm` tree (D5, D7) |
| New tests set the global with `monkeypatch` first | Confirmed, and required | `test_kimi_k3_split.py` line 35 leaves a safetensors persister in the top-level global (C-11) |
| Seven persister call sites | Confirmed, with new numbers | 384, 432, 461, 481, 530, 551, 567; none in `__init__` (C-9). The numbers in the unit and in `plans/DECISIONS.md` line 50 predate LMX-06 |
| Unit's "line 247 today" for the split call | Stale | The split call is at line 356 (C-9) |

## 3. Files to change

Exactly two files. The implementer changes no other file and does not commit.

1. `air_llm/airllm/airllm_llama_mlx.py` (edit, three inserted lines). Anchor: the text `self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(model_local_path_or_repo_id,` (line 356 at `b1e299e`). Insert directly above it, after the three blank lines 353 to 355:

   ```python
           # One backend per process (MTC-OP1): this class splits and loads through the MLX persister.
           ModelPersister.require("mlx")

   ```

   The import `from .persist import ModelPersister` (line 17) already exists. Nothing else in the file changes.

2. `air_llm/tests/test_mlx_llama_requires_mlx_persister.py` (new, three test functions; section 5 gives the code).

## 4. Procedure

The check command T is `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"` (`units/README.md` lines 82 to 101). Do not install anything.

**Step 0. Start state and baseline.** `git status --short` prints nothing. `git diff b1e299e -- air_llm` prints nothing; if it does, re-anchor on the texts of section 3. Run, before any edit, and record the counts:
- `T tests/test_mlx_llama_generate.py tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py`;
- `T tests/test_mlx_rope_theta.py --noconftest`;
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` (the AC 5 baseline; the planner does not know it, see A-4).

**Step 1. Tests first.** Write `air_llm/tests/test_mlx_llama_requires_mlx_persister.py` as in section 5. Run `T tests/test_mlx_llama_requires_mlx_persister.py` before the code change. Expected red, with the observed text recorded:
- `test_torch_first_then_mlx_llama_raises`: `AirLLMLlamaMlx("x")` raises nothing; the patched split runs and `pytest.fail` reports "the split ran before the persister was checked".
- `test_mlx_first_then_torch_raises`: the marker is raised as expected; the assertion that the global is an `MlxModelPersister` fails, because the global is still `None`.
- `test_constructor_creates_mlx_persister`: the same assertion fails.

**Step 2. Code.** Insert the three lines of section 3, item 1. Nothing else in `airllm_llama_mlx.py` changes.

**Step 3. Green.**
- `T tests/test_mlx_llama_requires_mlx_persister.py` gives 3 passed. In test 1 the message is "This process already uses the safetensors persister, and one process can use one backend only, so the mlx persister cannot be used here. Start a new process to use the mlx backend." (C-8).
- `T tests/test_mlx_llama_generate.py tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py` gives the Step 0 counts, with no failure.
- `T tests/test_mlx_rope_theta.py --noconftest` gives the Step 0 count, with no failure.

**Step 4. Regression (AC 5).** `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` gives 0 failed. The passed count is the Step 0 count plus 3. `tests/test_bonsai_model_init.py::test_signature_matches_llama_class` must still pass (D3 and section 2.3).

**Step 5. Mutation (recommended, as LMX-03 to LMX-06 did).** Apply one mutant at a time, run the new file, then revert. Each must fail all three tests:
- replace the statement by `ModelPersister.get_model_persister()`: on Linux that gives the safetensors kind, so test 2 and test 3 see the wrong kind and test 1 reaches the split;
- move the statement below the split call: the split runs first in every test;
- change `"mlx"` to `"safetensors"`: test 1 reaches the split, and tests 2 and 3 end with a safetensors persister.

**Step 6. Tree.** `git status --short` lists exactly:

```
 M air_llm/airllm/airllm_llama_mlx.py
?? air_llm/tests/test_mlx_llama_requires_mlx_persister.py
```

No `__pycache__` and no `.pytest_cache` may appear. The implementer does not commit.

## 5. One test for each acceptance criterion

The three new tests are the ones the unit names. ACs 4 and 5 are regression commands, with no new test. The file is `air_llm/tests/test_mlx_llama_requires_mlx_persister.py`:

```python
import pytest

pytest.importorskip("mlx.core")

from airllm import airllm_base as base_module  # noqa: E402
from airllm import airllm_llama_mlx as mlx_module  # noqa: E402
from airllm.persist import model_persister as persist_module  # noqa: E402
from airllm.persist.mlx_model_persister import MlxModelPersister  # noqa: E402
from airllm.persist.model_persister import ModelPersister  # noqa: E402


class _Marker(Exception):
    """Raised by a patched split, so the constructor stops right after the persister check."""


def _raise_marker(*args, **kwargs):
    raise _Marker()


def _fail_split(*args, **kwargs):
    pytest.fail("the split ran before the persister was checked")


def test_torch_first_then_mlx_llama_raises(monkeypatch):
    # AC 1: a torch class has created the safetensors persister; the MLX class must refuse
    monkeypatch.setattr(persist_module, "model_persister", None)
    ModelPersister.require("safetensors")
    monkeypatch.setattr(mlx_module, "find_or_create_local_splitted_path", _fail_split)
    with pytest.raises(RuntimeError) as info:
        mlx_module.AirLLMLlamaMlx("x")
    text = str(info.value)
    assert "mlx" in text and "safetensors" in text and "process" in text


def test_mlx_first_then_torch_raises(monkeypatch):
    # AC 2: the MLX class creates the MLX persister first; the torch base class must refuse before its split
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(mlx_module, "find_or_create_local_splitted_path", _raise_marker)
    with pytest.raises(_Marker):
        mlx_module.AirLLMLlamaMlx("x")
    assert isinstance(persist_module.model_persister, MlxModelPersister)
    monkeypatch.setattr(base_module, "find_or_create_local_splitted_path", _fail_split)
    with pytest.raises(RuntimeError, match="already uses the mlx persister"):
        base_module.AirLLMBaseModel("x")


def test_constructor_creates_mlx_persister(monkeypatch):
    # AC 3: with no persister, the constructor creates the MLX one before the split
    monkeypatch.setattr(persist_module, "model_persister", None)
    monkeypatch.setattr(mlx_module, "find_or_create_local_splitted_path", _raise_marker)
    with pytest.raises(_Marker):
        mlx_module.AirLLMLlamaMlx("x")
    assert isinstance(persist_module.model_persister, MlxModelPersister)
```

| AC | Check | Test | Before Step 2 | After Step 2 |
|---|---|---|---|---|
| 1 | `T tests/test_mlx_llama_requires_mlx_persister.py::test_torch_first_then_mlx_llama_raises` | this test | fails: the split runs (`pytest.fail`) | passes: `RuntimeError` from `require`, text has `mlx`, `safetensors` and `process` |
| 2 | `T tests/test_mlx_llama_requires_mlx_persister.py::test_mlx_first_then_torch_raises` | this test | fails at the `isinstance` assertion (global is `None`) | passes: the MLX persister exists, then `AirLLMBaseModel("x")` raises before its split |
| 3 | `T tests/test_mlx_llama_requires_mlx_persister.py::test_constructor_creates_mlx_persister` | this test | fails at the `isinstance` assertion | passes |
| 4 | `T tests/test_mlx_llama_generate.py tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py` and `T tests/test_mlx_rope_theta.py --noconftest` | existing files | Step 0 counts | Step 0 counts, no failure |
| 5 | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py` | the suite | Step 0 counts | 0 failed; passed = Step 0 + 3 |

Notes on the tests:
- The unit asks only for the `RuntimeError` type in AC 2. The `match` in test 2 is a planner addition (OP-3); it pins the refusal to the right direction.
- The tests use `"x"` and never reach a download, because the split is patched and the check comes before it.

## 6. Agreement with other units

**`air_llm/airllm/airllm_llama_mlx.py`: the chain is LMX-02 to LMX-06 (done), then MTC-09 (this plan).** LMX-06 left the constructor as section 2.1 C-9 describes. MTC-09 adds three lines between the attribute block and the split call. The LMX-06 hunks (line 17 import, `_layer_weights`, the checks, the two layer sites) do not overlap with the insertion. No draft plan touches the file (C-15).

**`air_llm/airllm/airllm_base.py` (MTC-03, done).** MTC-03 gives the torch side of the refusal: `require("safetensors")` at line 163, before the split at 165 (C-10). MTC-09 is the other side. Its test 2 is the only test that exercises both classes together. MTC-03's own tests do not construct the MLX class (`units/MTC-03-*.md` line 30 says the other order is refused by MTC-09).

**MTC-08 (README, blocked by MTC-09).** Its scope (unit line 21) says that creating a torch model after an MLX Llama model, or the reverse, "raises an error that says so: use a new process". The text MTC-09 gets from `require` says "Start a new process to use the mlx backend" (C-8), so the README can quote it. MTC-08 changes no code and no file of this plan. Its ACs grep `README.md` only.

**DAM-09 (deferred, blocked by MTC-09).** Step 4 (b) (unit `units/DAM-09-torch-mps-route.md` line 23 and acceptance line 40) expects a `RuntimeError` before any shard download of the second model. The check is before `find_or_create_local_splitted_path`, which downloads (C-9, D1). One thing DAM-09 must record: on macOS the AutoModel gate first makes a config request (C-12, OP-4). That is not a shard download, so the acceptance line holds.

**MTC-04, MTC-05, MTC-06, MTC-07, MTC-02 (done or not touching the MLX class).** None changes `airllm_llama_mlx.py`. MTC-05's `auto_model.py` passes user keyword arguments to the MLX class unchanged (C-12), so MTC-09 needs no change there.

**`test_mlx_rope_theta.py` (mock path).** The file never constructs `AirLLMLlamaMlx` (C-11), so the insertion does not reach its mock. The new file calls `importorskip("mlx.core")`; in the venv the real `mlx.core` is imported by `conftest.py` before collection (C-11), so the new file does not run against the mock.

**Bonsai (`bonsai_mlx/`).** No persister use (C-16). The Bonsai class stays out of this unit (MTC-08 line 21 says the same).

**DAM-01.** Closure only (`units/DAM-01-apple-host-and-suite.md`). Nothing to change.

## 7. Open points

- **OP-1 Test tree (settled by the reviser).** The plan uses the top-level `airllm` tree (D5), as the unit's AC 1 names and as MTC-03's tests do; R-1 confirms the class, the base class and the persister global are one set of objects in that tree. Mixing trees in one file would break the tests (the MLX class would read a different global from the one the test sets), so the implementer must not import anything from `..airllm` or `.mlx_llama_fixtures` in the new file.
- **OP-2 Stale numbers in the unit.** The unit's Why, Scope and Decisions cite pre-LMX-06 line numbers (275 to 453, 247, 664 to 816). The implementer anchors on text (section 3). The planner did not edit the unit; the orchestrator may correct it, as it did for LMX-05.
- **OP-3 `match` in test 2 (planner addition).** `match="already uses the mlx persister"` guards against an unrelated `RuntimeError`. The reviser checked it against the real message (`persist/model_persister.py` lines 51 to 55, R-1): it matches, and contains no regex metacharacter. Keep it; the unit asks for the type only.
- **OP-4 Config request on macOS.** The AutoModel gate fetches the config before the MLX class refuses (C-12). DAM-09 should record this as expected, so that its "before any shard download" check is not read as "before any network request".
- **OP-5 Linux behaviour.** Direct construction of `AirLLMLlamaMlx` on Linux now uses the MLX kind. Only the MLX tests construct it on Linux, and each sets the global first (C-11). The implementer's report should say this (D12).
- **OP-6 Module graph.** `modules/mac-torch-compat.md` line 31 omits the MTC-03 edge that commit `00f07eb` added (already noted in `plans/MTC-03.md` O1). The planner does not edit modules; the orchestrator may.
- **OP-7 Baseline.** The AC 5 baseline is unknown (A-4). Step 0 records it, and Step 4 checks that the count grows by exactly 3 with no new failure.
- **OP-8 Top-level import on Linux.** Checked by the reviser (R-1). If it fails in a later venv, the MTC-03 tests fail the same way and the orchestrator should stop before this unit.

## Review parts

The plan is small: one part.

**Part 1 — MLX constructor requires the MLX persister.** Steps 0, 1, 2, 3, 4, 5 and 6 (section 4); the code insertion of section 3 item 1; the new file of section 3 item 2 with its three tests `test_torch_first_then_mlx_llama_raises` (AC 1), `test_mlx_first_then_torch_raises` (AC 2) and `test_constructor_creates_mlx_persister` (AC 3); the regression commands of AC 4 and AC 5 (section 5 table). The reviewer checks: the insertion is exactly three lines directly above the split call and nothing else in `airllm_llama_mlx.py` changed; the new file imports only from the top-level `airllm` tree (C-18); the red results of Step 1 and the green results of Steps 3 and 4 are recorded with counts; the mutants of Step 5 each fail all three tests; `git status --short` matches Step 6.
