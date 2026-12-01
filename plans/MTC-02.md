---
id: MTC-02
title: "Torch and LoRA class exports on macOS through one export function"
unit: units/MTC-02-export-torch-classes-on-macos.md
module: mac-torch-compat
phase: phase:torch-route
milestone: M7
based_on: 7e8ee0d
status: planned
---

# MTC-02 — Plan: torch class exports on macOS

This plan implements `units/MTC-02-export-torch-classes-on-macos.md`. It creates two files (`air_llm/airllm/_exports.py` and `air_llm/tests/test_package_exports.py`), changes `air_llm/airllm/__init__.py`, and changes one line in each of two existing tests (`air_llm/tests/test_qwen3_8_split.py` and `air_llm/tests/test_qwen38_flash_next_split.py`). Without that change they fail (C-9). The unit's Files list names all five files: the two tests were added by the Navigator decision of 2026-12-01 (`plans/DECISIONS.md`, MTC-02; O-2, settled). Nothing else changes.

The unit's line numbers are stale. Its Why and Scope cite lines of the file before MXP-05 and BMX-16 (`lines 8 to 10`, `lines 11 to 47`, `lines 14 to 47`, and `auto_model.py` lines 77 and 78). This plan anchors on content: `if is_on_mac_os:`, `else:`, and the `getattr(importlib.import_module("airllm"), ...)` lines, which are now `auto_model.py` lines 128 and 129.

The one open problem of the unit, the subprocess test `test_darwin_branch_imports_torch_classes` that cannot pass on Linux as written (`plans/MXP-05.md` OP-2), is solved here without changing the criterion text (section 6, R-1). The solution was run, not only read.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | `export_torch_classes(namespace: dict, package: str) -> None` in the new module `air_llm/airllm/_exports.py`. It holds the logic of the old `else` branch with the three substitutions: the four core names are imported in the function and bound with `namespace[...] = ...`; the loop imports with `__import__(package + _module, fromlist=[_name])`; the loop stores with `namespace[_name] = ...`. The warning text and the tuple of 13 optional names are unchanged. | Unit, Scope, first bullet; `modules/mac-torch-compat.md`, "Shared interfaces", K2 |
| D2 | Both branches of `airllm/__init__.py` make one call, `export_torch_classes(globals(), __name__)`. The `if is_on_mac_os:` / `else:` structure stays. | Unit, Scope (second bullet) and Decisions (fourth bullet); BMX-16 test `test_darwin_branch_exports_class` in `air_llm/tests/test_bonsai_automodel.py` (lines 268 to 273) |
| D3 | Chosen option for the export part of F9 and F10: fix. The torch and LoRA classes become importable by name on darwin. | Unit, Decisions (first bullet); `modules/mac-torch-compat.md`, "Chosen behaviour" (F9, F10) and "Cross-cutting decisions" ("Importable by name, default unchanged"); `plans/DECISIONS.md`, entry "Torch import and default decoding" (Navigator decision, owner-approved) |
| D4 | The `AutoModel` default on macOS stays MLX. The torch classes are chosen only by `backend="torch"` (MTC-05) or by constructing a class by name. `auto_model.py` is not changed. | Unit, Decisions (second bullet); `modules/mac-torch-compat.md`, "The macOS default stays MLX"; `plans/DECISIONS.md`, "Torch import and default decoding" |
| D5 | The names exported on Linux do not change. | Unit, Decisions (third bullet); criterion 1 of the unit |
| D6 | Order for `__init__.py`: MXP-05 (done), then BMX-16 (done), then MTC-02. | Unit, Decisions (fifth bullet); `units/README.md`, "Files that more than one unit changes", row `air_llm/airllm/__init__.py`; `plans/DECISIONS.md`, "Hard blocker and DAM ordering"; `plans/MXP-05.md` D5 |
| D7 | MXP-05's guard (lines 4 to 6 of the current file) stays above the darwin branch and unchanged. BMX-16's import `from .bonsai_mlx.model import AirLLMBonsaiMlx` stays the first statement of the darwin block. | `plans/MXP-05.md`, sections 3 and 8; `plans/BMX-16.md`, R-1 and section 8 |
| D8 | Tests are `linux-local`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>` in the venv `$HOME/.venvs/airllm-bonsai`. Only the five files of the unit's Files list may change. | `units/README.md`, "Test environments" (line 98), `linux-local` tag (line 76), and the rule on `git status` (line 102) |
| D9 | No test re-imports the package in the test process under a patched platform. The darwin check runs in one fresh child process. | `modules/mac-torch-compat.md`, "Cross-cutting decisions" (platform-dependent code); `plans/MXP-05.md` R-3 |
| D10 | No change to `utils.py`, to `bonsai_mlx/`, to `persist/`, or to `auto_model.py`. Nothing here is verified on a Mac; DAM-10 is the deferred check. | `modules/mac-torch-compat.md`, "Cross-cutting decisions" (bullets on `utils.py` and on nothing verified on a Mac); unit, Out of scope |
| D11 | An optional family that fails to import warns once and does not raise. | Unit, Scope (the defensive loop) and Decisions (last sentence); DAM-10 step 1 records "any warning of the export loop" |
| D12 | The two split tests change by one line each (the read text also includes `_exports.py`); their assertions stay unchanged. Option A. | `plans/DECISIONS.md`, "MTC-02 (Navigator decision, 2026-12-01)"; unit, Files (the two added lines and the note after the list) |

## 2. Facts checked and assumed

### 2.1 Checked

The checks ran in two copies outside the repository. `/tmp/mtc02-probe/tree` is `git archive HEAD air_llm` with the planned changes applied. `/tmp/mtc02-probe/merge` holds the three versions of `__init__.py` for the merge check. HEAD moved from `46db0f3` to `7e8ee0d` during planning. `git diff --stat 46db0f3 7e8ee0d` over every file this plan names is empty, so the facts hold at `7e8ee0d`. The repository was not changed: `git status --short` printed nothing at the start and at the end. Every Python run used the venv `$HOME/.venvs/airllm-bonsai` (Python 3.12.3, torch 2.15.0+cpu, transformers 5.24.1, psutil 7.2.2, `mlx` importable). Nothing was installed.

- **C-1** Start state. `git status --short` is empty. HEAD is `7e8ee0d`. `git diff --stat 46db0f3 7e8ee0d` over the files of this plan is empty.
- **C-2** Current `air_llm/airllm/__init__.py`, as merged: MXP-05 guard at lines 4 to 6; `is_on_mac_os = False` at line 8; `if platform == "darwin":` at line 10; `if is_on_mac_os:` at line 13; the darwin imports at lines 14 (`from .bonsai_mlx.model import AirLLMBonsaiMlx`, BMX-16), 15 (`AirLLMLlamaMlx`) and 16 (`AutoModel`); `else:` at line 17; the old loop body at lines 18 to 53.
- **C-3** The known problem reproduces on HEAD. A child with `sys.platform = "darwin"` and `platform.machine` returning `"arm64"`, then `import airllm`, fails in the darwin branch with `ModuleNotFoundError: No module named '_scproxy'`. The import chain is `huggingface_hub` → `httpx2` → `urllib.request` (`urllib/request.py` line 2673, which runs `from _scproxy import ...` when `sys.platform == 'darwin'` at import time).
- **C-4** With only `_scproxy` stubbed, the next failure is `psutil` (`airllm_llama_mlx.py` line 15 → `psutil/_psosx.py` → `_psutil_osx`).
- **C-5** With `urllib.request`, `psutil`, `ctypes.util` and `huggingface_hub` imported before the patch, the child passes, and so do the transformers names (`AutoConfig`, `AutoModelForCausalLM`, `AutoTokenizer`, `AutoModel`, `GenerationMixin`, `GenerationConfig`) when resolved before the patch. Without `ctypes.util`, transformers' lazy `GenerationMixin` fails: `ctypes/util.py` imports `ctypes.macholib.dyld` under darwin, and `ctypes.macholib` is missing from this host's `/usr/lib/python3.12`. This option (called P in R-1) was run, not chosen.
- **C-6** The option chosen in R-1 (called L): the child sets the platform first, then installs four stub modules, then imports `airllm`. It passes on the candidate: exit status 0; prints the five names; `airllm.persist.model_persister.model_persister is None`; `airllm.auto_model.is_on_mac_os is True`. The stubs need `__file__` and `__spec__`: without them the run fails in torch's `inspect` call (`TypeError: ... is a built-in module`) and in `importlib.util.find_spec` (`psutil.__spec__ is None`). Each stub is needed; the full child is in section 4, step 5.
- **C-7** Candidate `_exports.py` and `__init__.py` (text in section 4) on Linux. `import airllm` works. All 17 names of criterion 1 are present. `export_torch_classes({}, "airllm")` with warnings as errors fills 17 names, and `airllm._exports` has none of the 13 optional names. `from airllm import AutoModel, AirLLMBaseModel, split_and_save_layers, NotEnoughSpaceException` exits 0.
- **C-8** The six tests of section 5 (text in section 4, step 5) on the candidate: 6 passed. Mutation A, the loop also writes `globals()[_name]` inside `_exports.py`: `test_export_function_fills_a_namespace` fails. Mutation B, the darwin-branch call removed: `test_darwin_branch_imports_torch_classes` and `test_both_branches_call_the_export` fail.
- **C-9** The existing tests on the candidate. `tests/test_bonsai_automodel.py tests/test_platform_guard.py`: 18 passed. Full offline suite (`tests/` of the copy): 17 failed. Fifteen fail because the copy lacks the repository-root directories `scripts/` and `.github/` (`FileNotFoundError` for `scripts/bonsai_check.py` and `.github/workflows/tests-*.yml`); the repository has both (`ls -d` checked). Two fail because of MTC-02: `tests/test_qwen3_8_split.py::TestQwen38Split::test_architecture_maps_to_the_qwen3_5_subclass` and `tests/test_qwen38_flash_next_split.py::TestQwen38FlashNextSplit::test_architecture_maps_to_the_qwen4_exp_subclass` assert that `'AirLLMQwen3_5'` / `'AirLLMQwen4Exp'` occurs in the text of `airllm/__init__.py` (text read at lines 111 and 183, asserted at lines 112 and 184). Step 4 fixes both; after the fix, the six test files of one run (the two split tests, `test_kimi_k3_split.py`, `test_bonsai_automodel.py`, `test_platform_guard.py` and the new file) pass together: 54 passed.
- **C-10** The in-process check `hasattr(airllm, name)` is order-dependent. With any one of `tests/test_kimi_k3_split.py`, `tests/test_qwen3_8_split.py` or `tests/test_qwen38_flash_next_split.py` collected before the new file, `hasattr(airllm, "AirLLMBaseModel")` is False in the test process (observed for each of the three). `test_kimi_k3_split.py` says in a comment (line 23) that it binds the package without running `airllm/__init__.py`; the mechanism of the other two was not read. A subprocess check is not affected (R-3).
- **C-11** The merge check. Three versions of `__init__.py` were merged with `git merge-file` (no conflict markers, exit 0), in both orders. (a) Base = HEAD without the Bonsai line; BMX-16 then MTC-02, and MTC-02 then BMX-16: the same text. (b) Base = HEAD without the guard block and without the Bonsai line; MXP-05 then MTC-02, and MTC-02 then MXP-05: the same text. In both cases the result equals the candidate file.
- **C-12** Size of the change to `__init__.py` against HEAD, in three hunks. After line 12 (the blank line after `is_on_mac_os = True`): 2 lines added (the import line and a blank line). After line 16 (the `AutoModel` import of the darwin block): 1 line added (the call). The `else` body (37 lines) is replaced by one added call line. Total: 4 lines added, 37 removed. The guard block (lines 1 to 7) and the Bonsai line are untouched.
- **C-13** `air_llm/airllm/persist/model_persister.py` line 3 is `model_persister = None` at module level. The child in C-6 shows the import leaves it `None`.
- **C-14** Readers of the text of `airllm/__init__.py` in `air_llm/tests/`: `test_bonsai_automodel.py` (lines 268 to 273, BMX-16), `test_platform_guard.py` (MXP-05), `test_qwen3_8_split.py` (line 111), `test_qwen38_flash_next_split.py` (line 183). `test_bonsai_package_init.py` reads `bonsai_mlx/__init__.py`, not this file. Only the last two need a change (C-9).
- **C-15** Other units that name the files of this plan (grep of the `Files` sections of `units/*.md`). `air_llm/airllm/__init__.py` is named by MXP-05, BMX-16 and MTC-02 only. `air_llm/airllm/_exports.py` and `air_llm/tests/test_package_exports.py` are named by MTC-02 only (`units/README.md` line 183). At planning time the two split tests were named by no `Files` list; they appeared only in criteria runs and notes (LMX-01, LMX-07, LMX-08, MTC-01, MXP-01). Since the Navigator decision (D12) MTC-02's `Files` list names them, and no other unit's does.
- **C-16** `scripts/apple_silicon_check.py` lines 225 to 236: on darwin the export check prints PASS only when `AirLLMBaseModel` is False, and otherwise WARN with the text "the base class is exported on macOS. The doc needs an update." DAM-01 (`units/DAM-01-apple-host-and-suite.md` line 34) says INFO and WARN do not change the exit status.
- **C-18** Reviser re-run (copy `/tmp/mtc02-rev`, `git archive HEAD air_llm scripts .github` at `f39beea`, deleted afterwards; code blocks taken verbatim from this plan). (a) New test file against HEAD's `__init__.py`: 2 failed, 4 passed; `test_darwin_branch_imports_torch_classes` fails with `AttributeError: module 'airllm' has no attribute 'AirLLMBaseModel'` in the child (the stubbed darwin branch runs, so the failure is the missing export, not `_scproxy`/`psutil`), and `test_both_branches_call_the_export` fails. (b) With step 3: `tests/test_package_exports.py tests/test_bonsai_automodel.py tests/test_platform_guard.py` gives 24 passed (6 + 14 + 4); `diff` against HEAD shows 37 removed and 4 added lines. (c) Full offline suite with `scripts/` and `.github/` present, before step 4: 2 failed (exactly the two split tests of C-9), 279 passed, 10 skipped. (d) After step 4: `tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py tests/test_kimi_k3_split.py tests/test_package_exports.py` gives 36 passed in one run (the C-10 order case).
- **C-17** The F rows of `docs/apple-silicon-limitations.md`: F1 (line 44; `__init__.py` lines 8 to 10 and `auto_model.py` lines 65 to 74 are cited), F9 (line 52; LoRA classes not exported on macOS; default `cuda:0`), F10 (line 53; `inference_example.py` line 1). The docs do not mention `AirLLMBaseModel` (grep).

### 2.2 Read from the units and docs, not run

- MTC-05 (`units/MTC-05-automodel-torch-backend.md`, lines 8, 16 and 39): blocked by BMX-16, MTC-02, MTC-03; MTC-02 is a blocker because the generic path reads the class from the package.
- MTC-07 (lines 16 and 31): after MTC-02 `from airllm import AirLLMLlama2` works on macOS; the script does not depend on MTC-02 for anything else.
- MTC-08 (lines 16, 20, 24): the README says the torch classes can be imported by name on a Mac, and that `AutoModel`'s default is unchanged.
- DAM-10 (lines 8, 16, 20, 34, 41): blocked by DAM-01, MTC-02, MTC-04, MTC-06, MTC-07; step 1 imports five classes and records warnings of the export loop.
- BMX-18 (`plans/BMX-18.md` lines 52, 155, 59): MTC-02 must keep the Linux export names. BMX-19 (`plans/BMX-19.md` line 203): a note for MTC-02's reviewer on `import airllm.bonsai_mlx.model` on Linux (section 8).
- MXP-03 (`plans/MXP-03.md` line 208, A-2): the test imports `airllm.auto_model`, which runs `airllm/__init__.py`; it is correct in either order if `import airllm` keeps working on Linux.

### 2.3 Assumed

- **A1** On a real Mac the four stub modules of R-1 are not needed, and they are harmless there: the child replaces the real modules (`_scproxy`, `psutil`, `ctypes.macholib`) only inside its own process. Not run on macOS.
- **A2** On a real Mac the darwin branch imports the torch and LoRA classes (the unit's own assumption; DAM-10 step 1 proves it).
- **A3** The stubs of R-1 are pinned to the versions in the venv (transformers 5.24.1, torch 2.15.0+cpu, psutil 7.2.2). Another version may need one more stub. The fix would be in the test file (O-1).
- **A4** (now checked by C-18 (c)) The fifteen copy-only failures of C-9 disappear when `scripts/` and `.github/` are present: the reviser's copy with both directories had only the two split-test failures before step 4.

## 3. Files to change

1. `air_llm/airllm/_exports.py` (new). Step 2.
2. `air_llm/airllm/__init__.py` (edit to the full final text). Step 3.
3. `air_llm/tests/test_package_exports.py` (new, six tests). Step 5.
4. `air_llm/tests/test_qwen3_8_split.py` (one line, line 111). Step 4. In the unit's Files list by the Navigator decision of 2026-12-01 (D12; O-2, settled).
5. `air_llm/tests/test_qwen38_flash_next_split.py` (one line, line 183). Step 4. In the unit's Files list by the same decision.

Not changed: `air_llm/airllm/auto_model.py` (MTC-05), `airllm_base.py` (MTC-03, MTC-04), `utils.py`, every file under `bonsai_mlx/` and `persist/`, `air_llm/tests/conftest.py`, `README.md`, `air_llm/inference_example.py` (MTC-07), `scripts/`, `units/`, `modules/`, `docs/`. The plan itself is `plans/MTC-02.md`; the orchestrator commits it.

## 4. Procedure

**Step 1. Check the starting state.** `git status --short` must print nothing. `grep -c export_torch_classes air_llm/airllm/__init__.py` must print `0`. `test -e air_llm/airllm/_exports.py` must fail. Keep the output as the baseline for step 8.

**Step 2. Create `air_llm/airllm/_exports.py`.** Its content:

```python
import warnings as _warnings


def export_torch_classes(namespace: dict, package: str) -> None:
    # Core entry points. These have no model-specific optional dependencies, so a plain
    # `import airllm` always works as long as torch/transformers are installed.
    from .airllm_base import AirLLMBaseModel
    from .auto_model import AutoModel
    from .utils import split_and_save_layers
    from .utils import NotEnoughSpaceException

    namespace["AirLLMBaseModel"] = AirLLMBaseModel
    namespace["AutoModel"] = AutoModel
    namespace["split_and_save_layers"] = split_and_save_layers
    namespace["NotEnoughSpaceException"] = NotEnoughSpaceException

    # Dedicated subclasses for a handful of custom-architecture models. Import them defensively
    # so a missing optional dependency for one niche family never breaks the whole package.
    for _name, _module in (
        ("AirLLMLlama2", ".airllm"),
        ("AirLLMChatGLM", ".airllm_chatglm"),
        ("AirLLMQWen", ".airllm_qwen"),
        ("AirLLMQWen2", ".airllm_qwen2"),
        ("AirLLMBaichuan", ".airllm_baichuan"),
        ("AirLLMInternLM", ".airllm_internlm"),
        ("AirLLMMistral", ".airllm_mistral"),
        ("AirLLMMixtral", ".airllm_mixtral"),
        ("AirLLMKimiK3", ".airllm_kimi_k3"),
        ("AirLLMQwen3_5", ".airllm_qwen3_5"),
        ("AirLLMQwen4Exp", ".airllm_qwen4_exp"),
        ("AirLLMLoRA", ".airllm_lora"),
        ("AirLLMLoRAQwen4Exp", ".airllm_lora"),
    ):
        try:
            _mod = __import__(package + _module, fromlist=[_name])
            namespace[_name] = getattr(_mod, _name)
        except Exception as _e:  # noqa: BLE001 - optional family, keep package importable
            _warnings.warn(
                f"airllm: optional model class {_name} is unavailable ({_e}). "
                f"This only affects that specific model family; the generic streaming path still works."
            )
```

The two comment blocks are the ones of the old `else` branch (HEAD lines 18 to 19 and 25 to 28), shortened to these lines; they are text only. The warning text and the 13 tuples are copied exactly from HEAD lines 31 to 53.

**Step 3. Make `air_llm/airllm/__init__.py` read exactly as below.** The first seven lines (MXP-05) and the darwin Bonsai line (BMX-16) are kept as they are; the rest is MTC-02's change. The whole file:

```python
from sys import platform
import platform as _host_platform

from ._platform_guard import check_macos_arch

check_macos_arch(platform, _host_platform.machine())

is_on_mac_os = False

if platform == "darwin":
    is_on_mac_os = True

from ._exports import export_torch_classes

if is_on_mac_os:
    from .bonsai_mlx.model import AirLLMBonsaiMlx
    from .airllm_llama_mlx import AirLLMLlamaMlx
    from .auto_model import AutoModel
    export_torch_classes(globals(), __name__)
else:
    export_torch_classes(globals(), __name__)
```

The `from ._exports import` line sits directly above `if is_on_mac_os:`, with one blank line on each side (R-4).

**Step 4. Two one-line edits in existing tests (unit Files list; Navigator decision, D12).** In `air_llm/tests/test_qwen3_8_split.py` (line 111) and in `air_llm/tests/test_qwen38_flash_next_split.py` (line 183), replace the line

```python
        init_src = (_AIRLLM_DIR / '__init__.py').read_text()
```

with

```python
        init_src = (_AIRLLM_DIR / '__init__.py').read_text() + (_AIRLLM_DIR / '_exports.py').read_text()
```

The assertions (lines 112 and 184) are unchanged: the class name must occur in the package's export text, which now lives in `__init__.py` and `_exports.py` (R-2). Nothing else in those two files changes; the decision limits the edit to one line each.

**Step 5. Create `air_llm/tests/test_package_exports.py`.** Its content (run in the copy, 6 passed, C-8; the child is the one of R-1):

```python
import builtins
import pathlib
import subprocess
import sys
import warnings

import pytest

import airllm
import airllm._exports as exports

AIR_LLM = pathlib.Path(__file__).resolve().parents[1]
CORE = ("AirLLMBaseModel", "AutoModel", "split_and_save_layers", "NotEnoughSpaceException")
OPTIONAL = ("AirLLMLlama2", "AirLLMChatGLM", "AirLLMQWen", "AirLLMQWen2", "AirLLMBaichuan",
            "AirLLMInternLM", "AirLLMMistral", "AirLLMMixtral", "AirLLMKimiK3", "AirLLMQwen3_5",
            "AirLLMQwen4Exp", "AirLLMLoRA", "AirLLMLoRAQwen4Exp")
CHILD = """
import platform
import sys

sys.platform = "darwin"
platform.machine = lambda: "arm64"

import importlib.machinery
import types


def stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    module.__file__ = "/nonexistent/" + name + ".py"
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    sys.modules[name] = module
    return module


stub("_scproxy", _get_proxy_settings=lambda: {}, _get_proxies=lambda: {})
stub("ctypes.macholib")
stub("ctypes.macholib.dyld", dyld_find=lambda name: name)
stub("psutil").__getattr__ = lambda name: (lambda *args, **kwargs: 0)
import airllm
assert airllm.persist.model_persister.model_persister is None
assert airllm.auto_model.is_on_mac_os is True
print(airllm.AirLLMBaseModel.__name__, airllm.AirLLMLlama2.__name__, airllm.AirLLMLoRA.__name__,
      airllm.AirLLMLlamaMlx.__name__, airllm.AutoModel.__name__)
"""


def test_darwin_branch_imports_torch_classes():
    pytest.importorskip("mlx.core")
    proc = subprocess.run([sys.executable, "-c", CHILD], cwd=AIR_LLM, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    names = proc.stdout.split()
    assert names == ["AirLLMBaseModel", "AirLLMLlama2", "AirLLMLoRA", "AirLLMLlamaMlx", "AutoModel"]


def test_linux_exports_unchanged():
    code = "import airllm\nfor n in %r:\n    assert hasattr(airllm, n), n\n" % (CORE + OPTIONAL,)
    proc = subprocess.run([sys.executable, "-c", code], cwd=AIR_LLM, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-1500:]


def test_both_branches_call_the_export():
    lines = (AIR_LLM / "airllm" / "__init__.py").read_text(encoding="utf-8").splitlines()
    call = "export_torch_classes(globals(), __name__)"
    i_if, i_else = lines.index("if is_on_mac_os:"), lines.index("else:")
    inside = [i for i, l in enumerate(lines) if call in l and i_if < i < i_else]
    after = [i for i, l in enumerate(lines) if call in l and i > i_else]
    assert len(inside) == 1 and len(after) == 1
    assert sum(call in l for l in lines) == 2
    llama = [i for i, l in enumerate(lines) if l == "    from .airllm_llama_mlx import AirLLMLlamaMlx"]
    assert len(llama) == 1 and i_if < llama[0] < i_else


def test_from_import_works():
    proc = subprocess.run([sys.executable, "-c",
                           "from airllm import AutoModel, AirLLMBaseModel, split_and_save_layers, NotEnoughSpaceException"],
                          cwd=AIR_LLM, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_export_function_fills_a_namespace():
    ns = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exports.export_torch_classes(ns, "airllm")
    for name in CORE + OPTIONAL:
        assert name in ns, name
    for name in OPTIONAL:
        assert not hasattr(exports, name), name


def test_failing_optional_class_warns():
    real = builtins.__import__

    def fake(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "airllm.airllm_chatglm":
            raise ImportError("blocked for the test")
        return real(name, globals, locals, fromlist, level)

    ns = {}
    builtins.__import__ = fake
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            exports.export_torch_classes(ns, "airllm")
    finally:
        builtins.__import__ = real
    msgs = [str(w.message) for w in caught]
    assert len(msgs) == 1 and "AirLLMChatGLM" in msgs[0]
    assert "AirLLMBaseModel" in ns
```

The module-level `import airllm` is what the conftest rule of MXP-01 reads (a top-level `import airllm` line makes the file ignored on a Mac without mlx, which is intended: the import would fail there). `test_export_function_fills_a_namespace` and `test_failing_optional_class_warns` run in the test process; that is the unit's own design and passed in the copy, together with the order-dependent files of C-10.

**Step 6. Run the criteria** of section 5 with the command of D8. `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 7. Mutation checks, outside the repository.** Copy `air_llm/` with `git archive` or `cp` into `/tmp/mtc02-mut`, apply one mutation, run `tests/test_package_exports.py`, delete the copy. Mutation A: in `_exports.py`, the loop also writes `globals()[_name] = getattr(_mod, _name)`; expected: `test_export_function_fills_a_namespace` fails (C-8). Mutation B: the `export_torch_classes(globals(), __name__)` line of the darwin branch is removed; expected: `test_darwin_branch_imports_torch_classes` and `test_both_branches_call_the_export` fail (C-8).

**Step 8. Check the tree.** `git status --short` must equal the baseline of step 1 plus exactly these five lines, one for each file of the unit's Files list: ` M air_llm/airllm/__init__.py`, `?? air_llm/airllm/_exports.py`, `?? air_llm/tests/test_package_exports.py`, ` M air_llm/tests/test_qwen3_8_split.py`, ` M air_llm/tests/test_qwen38_flash_next_split.py`. `git diff -- air_llm/airllm/__init__.py` must show 4 added lines and 37 removed lines in three hunks (C-12); the guard block and the Bonsai line are unchanged. `git diff --numstat` of each split test must print `1\t1` (one line added, one removed; D12). No `__pycache__` or cache file may appear (the env variables of D8).

**Step 9. Hand over.** The implementer does not commit or push. The orchestrator commits the five files.

**Step 10. Host checks, outside this unit.** DAM-10 step 1 (`python -X importtime -c "import airllm"` and the print of five classes on a Mac) and DAM-01 step 5. This unit does not wait for them.

## 5. One test for each acceptance criterion

| # | Tag | Command | Expected | Test |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_package_exports.py::test_linux_exports_unchanged` | `1 passed` | Subprocess from `air_llm/`: `import airllm`, then `hasattr` for the 17 names of criterion 1 (`CORE + OPTIONAL`). Subprocess so that C-10 cannot affect it. |
| AC2 | `linux-local` | `T tests/test_package_exports.py::test_export_function_fills_a_namespace` | `1 passed` | `export_torch_classes({}, "airllm")` with warnings as errors; the four core names and the 13 optional names are in `ns`; none of the 13 optional names is an attribute of `airllm._exports` (mutation A fails it). |
| AC3 | `linux-local` | `T tests/test_package_exports.py::test_from_import_works` | `1 passed` | Subprocess from `air_llm/`: `from airllm import AutoModel, AirLLMBaseModel, split_and_save_layers, NotEnoughSpaceException`; exit status 0. |
| AC4 | `linux-local` | `T tests/test_package_exports.py::test_failing_optional_class_warns` | `1 passed` | `builtins.__import__` patched to raise `ImportError` for `airllm.airllm_chatglm` and to delegate every other name; exactly one warning, naming `AirLLMChatGLM`; no exception; `AirLLMBaseModel` in `ns`. |
| AC5 | `linux-local` | `T tests/test_package_exports.py::test_darwin_branch_imports_torch_classes` | `1 passed` | `pytest.importorskip("mlx.core")`; the child of step 5 (R-1): platform patched first, then four stubs, then `import airllm`; exit status 0; five names; `persist.model_persister.model_persister is None`; `auto_model.is_on_mac_os is True`. Fails on HEAD without MTC-02 (the names). |
| AC6 | `linux-local` | `T tests/test_package_exports.py::test_both_branches_call_the_export` | `1 passed` | Text check of `airllm/__init__.py`: the call occurs once between `if is_on_mac_os:` and `else:`, once after `else:`, and the `from .airllm_llama_mlx import AirLLMLlamaMlx` line stays in the darwin block (mutation B fails it). |
| AC7 | `linux-local` | `T tests/test_bonsai_automodel.py tests/test_platform_guard.py` | `18 passed` | The existing files; C-9. |

Regression, not a criterion: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests` must print no `failed` in the repository. In the copy it printed 17 failures for the reasons of C-9; the two MTC-02 ones are fixed by step 4.

## 6. Decisions taken by the planner

- **R-1. The darwin child (the OP-2 problem; criterion text kept).** The criterion says the child "before anything else, sets `sys.platform = "darwin"` and replaces `platform.machine`" and then runs `import airllm`. Option L, chosen: the child imports `platform` and `sys`, sets the two patches as its first effective statements, then installs four stub modules in `sys.modules` (`_scproxy`; `ctypes.macholib` and `ctypes.macholib.dyld`; `psutil`), then imports `airllm`. The stubs cover what fails on Linux under the patch (C-3 to C-5). Option P, verified but not chosen (C-5): pre-import `urllib.request`, `psutil`, `ctypes.util`, `huggingface_hub` and the transformers names before the patch. It also passes, but it runs imports before the patch, which the criterion's "before anything else" forbids. Option L keeps the criterion's order and mocks the three platform-specific modules, the way the unit's own suggestion allows (pre-stubbing, or stubbing `_scproxy`). The arm64 darwin branch is still run in the child, not mocked: the five names come from the real `airllm/__init__.py` darwin block and the real `airllm_llama_mlx`, `airllm_lora`, `airllm_base` and `auto_model` modules.
  - Reason: the criterion text stays as written; the stubs are the smallest set that passes on this host (each one was added because the run failed without it).
- **R-2. Two existing tests change by one line each.** Their assertions check the class name in `__init__.py` text. The names move to `_exports.py`, so the assertion must also read that file (C-9). Option (ii), keeping the names in `__init__.py`, would keep the loop there, which the unit moves away.
  - Reason: the smallest change that keeps those tests meaning the same thing. Settled by the Navigator (option A, 2026-12-01, D12): the unit's Files list now names the two files.
- **R-3. The Linux export names run in a subprocess.** `test_linux_exports_unchanged` uses `subprocess` (as the unit's `test_from_import_works` does), because three test files bind a package object into `sys.modules` at import time (C-10).
  - Reason: an in-process `hasattr` would fail depending on test order. The criterion's wording ("asserts that `airllm` has ...") is kept; only the process changes.
- **R-4. Placement of the import line.** `from ._exports import export_torch_classes` sits directly above `if is_on_mac_os:`, after the `is_on_mac_os = True` block. The guard (MXP-05) above and the Bonsai line (BMX-16) below stay where they are. Merge results: C-11.
  - Reason: one unchanged line (`if is_on_mac_os:`) separates this hunk from BMX-16's hunk, so git merges both in either order.
- **R-5. The call sits in both branches.** The darwin branch calls the export after its three imports; the `else` branch is only the call. The old `else` body (37 lines) leaves the file.
  - Reason: the unit's decision (both branches run the same code); the 37 lines are now in `_exports.py`.
- **R-6. The one-line test edits do not change the assertions.** The tests still assert the class name occurs in the export text; only the text read now includes `_exports.py` (R-2).

## 7. Review parts

One part; the plan is small. Each step and each test is in exactly this part.

**Part 1 (all of it).**
- Steps: 1 (start state), 2 (`_exports.py`), 3 (`__init__.py`), 4 (the two split-test lines; D12, O-2 settled), 5 (`test_package_exports.py`), 6 (criteria runs), 7 (mutations A and B), 8 (tree check), 9 (hand-over), 10 (host checks, outside the unit; nothing to review but that nothing was attempted).
- Tests: AC1 `test_linux_exports_unchanged`, AC2 `test_export_function_fills_a_namespace`, AC3 `test_from_import_works`, AC4 `test_failing_optional_class_warns`, AC5 `test_darwin_branch_imports_torch_classes`, AC6 `test_both_branches_call_the_export`, AC7 `tests/test_bonsai_automodel.py tests/test_platform_guard.py`, and the regression run `T tests` (no `failed`).
- The reviewer checks: `_exports.py` has the three substitutions and the warning text and tuple of HEAD; `__init__.py` equals step 3 (4 added and 37 removed lines against HEAD, C-12); the two split-test edits are the only changes in those files; the six tests match section 5; mutations A and B fail as in C-8; the criteria commands give the counts of section 5.

## 8. Agreement with the other units

**The shared file `air_llm/airllm/__init__.py`**, order MXP-05 (done), BMX-16 (done), MTC-02 (this plan).

- **MXP-05** (done) inserted the guard block at lines 2 to 6, after line 1. Its test `test_init_calls_guard` needs one `check_macos_arch(` line before one `from .airllm_llama_mlx import` line; both still hold (the new `_exports` line contains neither string).
- **BMX-16** (done) inserted `from .bonsai_mlx.model import AirLLMBonsaiMlx` as the first statement of the darwin block. Its test `test_darwin_branch_exports_class` (`air_llm/tests/test_bonsai_automodel.py`, lines 268 to 273) needs the exact line once, between `if is_on_mac_os:` and `else:`. Still holds (18 passed, C-9).
- **MTC-02** (this plan) adds the `_exports` import line above `if is_on_mac_os:`, one call after the `AutoModel` import in the darwin block, and replaces the `else` body by one call.
- **Both orders are clean.** Base = HEAD without the Bonsai line: BMX-16 then MTC-02 and MTC-02 then BMX-16 give the same text, and the same holds for MXP-05 with MTC-02 (C-11). The hunks are separated by unchanged lines: the MXP-05 guard lies above the `if platform` block; the `_exports` insertion and BMX-16's line are separated by the unchanged `if is_on_mac_os:` line; the darwin call is separated from BMX-16's line by the Llama and `AutoModel` import lines.

**Other units.**

- **MTC-05** (blocked by BMX-16, MTC-02, MTC-03; changes `auto_model.py` only). Its generic path reads `getattr(importlib.import_module("airllm"), class_name)`, which works on darwin after this plan. No file in common.
- **MTC-07** (`inference_example.py`). `from airllm import AirLLMLlama2` works on macOS after this plan (F10, its first line). The rest of its fix is MTC-07's.
- **MTC-08** (README). Its sentence "`from airllm import AirLLMBaseModel` works on a Mac" is what this plan makes true.
- **DAM-10** (deferred). Step 1 prints five names: `AirLLMBaseModel`, `AirLLMLlama2`, `AirLLMLoRA`, `AirLLMLoRAQwen4Exp`, `AirLLMLlamaMlx`. All five are exported (`AirLLMLoRAQwen4Exp` is in the optional tuple). It records the warnings of the export loop, which this plan keeps.
- **DAM-01 and `scripts/apple_silicon_check.py`.** After this plan the darwin export check of the script prints WARN, not PASS or FAIL (C-16). The script is not changed here (open point O-3).
- **BMX-18** (demo gate). Its plan needs the Linux export names (`plans/BMX-18.md` line 155). All 17 are present (C-7).
- **BMX-19** (`plans/BMX-19.md` line 203). Its note for MTC-02's reviewer: a change that breaks `import airllm.bonsai_mlx.model` on Linux would break that test. This plan does not change what the Linux branch imports (the same modules, now called from `_exports.py`); the Linux run passes (C-7, C-9).
- **MXP-03** (`plans/MXP-03.md` A-2). `import airllm` on Linux works (C-7).
- **MTC-03** (`airllm_base.py`, planned). This plan imports `AirLLMBaseModel` from `airllm_base.py` and changes nothing in it. No overlap.
- **MTC-09** (`airllm_llama_mlx.py`). No overlap.
- **LMX-08**, **MTC-01**, **LMX-01**, **MXP-01** run the two split tests as criteria. They still pass after step 4 (C-9).

## 9. Open points

- **O-1 (for the Navigator, optional).** R-1 chose option L, the literal order with four stubs. Option P (pre-import, no stubs) passes too (C-5) and is simpler, but it is against "before anything else". The stubs are tied to the venv's versions (A3). If the owner prefers P, the change is in the child string of `test_package_exports.py` only.
- **O-2 (settled: option A, Navigator decision of 2026-12-01; `plans/DECISIONS.md`, MTC-02).** The unit's Files list now names both split tests, one line each, assertions unchanged (unit commit `dfa482c`; D12). History of the point: `units/MTC-02-export-torch-classes-on-macos.md` listed three files. Two more had to be listed: `air_llm/tests/test_qwen3_8_split.py` and `air_llm/tests/test_qwen38_flash_next_split.py` (one line each, step 4). Without them the full suite has two failures (C-9). The unit's stale line numbers (C-2) and the `auto_model.py` line numbers (lines 77 and 78 are now 128 and 129) should be replaced by content anchors. The planner does not edit the unit.
  - Reviser's finding: none of the allowed unit changes adds files. A split can only move scope the unit already has, and these two edits are not in MTC-02's Scope or Files; a new subunit owning them would be a Files growth by another name. The plan cannot avoid the edits honestly: the tests check the class name in the package's export text, which the unit's Scope moves to `_exports.py` (with the tuple fixed there by K2 and the Scope); putting the names back into `__init__.py` (for example in a comment) would only satisfy the text check. Without the edit, the full suite fails exactly these two tests (C-18 (c)). Referred to the Navigator, who chose A; B (a new blocker unit MTC-10) and C (class names kept in a comment of `__init__.py`) were rejected. Step 4 and step 8 stand as written. The stale line numbers of the unit (C-2) stay: the decision changes the Files list only, and this plan anchors on content.
- **O-3 (for DAM-01).** `scripts/apple_silicon_check.py` (lines 225 to 236) expects `AirLLMBaseModel` to be absent on darwin. After MTC-02 the check prints WARN ("the base class is exported on macOS. The doc needs an update."). The exit status is unchanged (DAM-01 line 34). Either the DAM-01 step is changed to expect the present name, or the WARN stays. Not decided here; outside this unit's Files.
- **O-4 (note).** The unit's criterion 1 says "asserts that `airllm` has ..."; the test runs that check in a subprocess (R-3). This is how the criterion is implemented, not a change to what it asserts.

## 10. Summary of checked and assumed

Checked by running in `/tmp` copies, with the venv: the known problem reproduces on HEAD and its cause is `_scproxy`, `psutil` and `ctypes.macholib` under the patch (C-3 to C-5); the chosen child passes with four stubs (C-6); the candidate exports the 17 names and the export function behaves as the criteria say (C-7); the six new tests pass and fail under the two mutations (C-8); the two existing files of the unit and the BMX-16 and MXP-05 tests pass (C-9); the two split tests fail on the candidate and pass after the one-line change (C-9, step 4); the merge is clean in both orders with BMX-16 and with MXP-05 (C-11); the F rows and the downstream units were read (section 2.2). Checked by reading and grep: the file list and the readers of `__init__.py` text (C-14, C-15), the `model_persister` default (C-13), the script's export check (C-16). Assumed, not run: the arm64 darwin branch on a real Mac, and the stubs being harmless there (A1, A2); the other versions of the libraries (A3); the repository-level suite (A4).
