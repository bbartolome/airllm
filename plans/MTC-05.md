---
id: MTC-05
title: "Plan: AutoModel backend keyword, opt-in PyTorch route on macOS"
unit: units/MTC-05-automodel-torch-backend.md
module: mac-torch-compat
based_on: b57759f
status: planned
---

# MTC-05 — Plan: AutoModel backend keyword

This plan implements `units/MTC-05-automodel-torch-backend.md`. It changes one existing file, `air_llm/airllm/auto_model.py` (the text that BMX-16 merged at `545e65a`), and creates one test file, `air_llm/tests/test_automodel_backend.py`. Nothing else changes.

Planned on `e99be48`; revised on `b57759f`. Between the two, MTC-07 (`778424e`) and MTC-02 (`05f6c19`) were merged; `air_llm/airllm/auto_model.py` is unchanged (its last commit is still BMX-16's `545e65a`), so every line number below for that file holds. The reviser applied steps 2 to 4 to a scratch copy of `air_llm/` outside the repository and ran steps 5 to 8 there (section 2.1, C15).

**Merge order (section 6).** BMX-16, MTC-02 and MTC-03 (all blockers) are merged, so their text is the base. MTC-02 shares no file with this unit; it is a blocker for the darwin route only (section 6.2).

**Stale line numbers.** The unit cites line numbers from before BMX-16 (`auto_model.py` lines 65 to 74, 76 to 79, 10 and 11, 74 and 79). This plan anchors on content. The mapping is in 2.1, C1.

Summary: the keyword is popped as the first statement of `from_pretrained`; the value is checked before any lookup; a local Bonsai pack or a repo id that resolves to one refuses `backend="torch"`; on macOS only `backend="torch"` skips the MLX gate and takes the generic class lookup; the gate error gets one sentence. Six new tests in one new file cover the six unit criteria; the seventh criterion is the unchanged `tests/test_bonsai_automodel.py`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Opt-in. `backend="torch"` is the only way to reach the torch classes through `AutoModel`. The macOS default stays MLX. No automatic fallback. | Unit, Decisions, first bullet, and Out of scope; `plans/DECISIONS.md` "Torch import and default decoding" (line 53) and MTC-OP2 (line 51); `modules/mac-torch-compat.md`, "Chosen behaviour" (row F1) and "Cross-cutting decisions" (first bullet) |
| D2 | The keyword is popped as the first statement of `from_pretrained`, so no model class receives it. | Unit, Scope step 1, and Decisions, second bullet; `modules/mac-torch-compat.md`, K3. None of the three constructors takes `backend` or `**kwargs` (C3), so a leaked keyword would raise `TypeError` |
| D3 | A value other than `None`, `"mlx"` or `"torch"` raises `ValueError` before any file is read and before any lookup. | Unit, Scope step 2 |
| D4 | A local Bonsai pack: `"torch"` raises `ValueError` naming MLX; `None` and `"mlx"` return the Bonsai class on every system. The check comes right after the local-pack test, before the macOS gate. | Unit, Scope step 3; BMX-16 plan, R-13 (the local-pack check is the first statement after the pop) |
| D5 | A repo id: the rule of D4 runs after the architecture lookup has failed and the `config.json` fallback has found a Bonsai pack. The lookup is never skipped for that decision. | Unit, Scope step 7, and Decisions, third bullet; `plans/DECISIONS.md` S1 (line 12); `plans/BMX-16.md` section 8 (the test expects the lookup first) |
| D6 | On macOS only `backend="torch"` skips the gate. The gate condition and its code stay as BMX-16 left them, except for one added sentence in the message. | Unit, Scope steps 4 and 5, and the gate-text bullet; `units/README.md` shared-file row for `auto_model.py` (line 173) |
| D7 | The generic path reads the class from the package, `getattr(importlib.import_module("airllm"), class_name)`. On darwin this works because MTC-02 (merged) exports the classes there (C2). | Unit, Scope step 4; `plans/MTC-02.md` section 8 (the MTC-05 entry); unit `blocked_by` |
| D8 | `backend="mlx"` outside macOS raises `ValueError`, after the lookup and after the repo-id Bonsai check. | Unit, Scope steps 6 and 7. The order follows from step 7 (open point OP-2) |
| D9 | The gate error keeps its text and gets one sentence that contains `backend="torch"` and "experimental". | Unit, Scope, last bullet of the gate text; `units/README.md` line 173 ("one sentence to the gate error"); `plans/DECISIONS.md` MTC-OP2 (line 51) |
| D10 | On a Mac the torch base class asks for the safetensors persister (MTC-03). A conflict with an MLX model raises MTC-01's `RuntimeError` before any shard download. MTC-05 adds no persister code. | `plans/DECISIONS.md` MTC-OP1 (line 49); `air_llm/airllm/airllm_base.py` line 151 (MTC-03, merged); `air_llm/airllm/persist/model_persister.py` line 44 (MTC-01, merged) |
| D11 | macOS branches are tested on Linux through `monkeypatch` of `auto_model.is_on_mac_os` and through stubs. No test re-imports the package under a patched platform. | `modules/mac-torch-compat.md`, "Cross-cutting decisions", the platform-dependent bullet |
| D12 | Every test is `linux-local`: no network, no CUDA, no Metal. Every test patches `huggingface_hub.hf_hub_download`. | `units/README.md`, "Test environments"; the unit's tags |
| D13 | Files: `auto_model.py` (edit) and `tests/test_automodel_backend.py` (new). `tests/test_bonsai_automodel.py` is not changed. | Unit, Files; `units/README.md` shared-file table (line 173); `plans/BMX-18.md` C13 and line 157 |
| D14 | `auto_model.py` gets no top-level import of `bonsai_mlx.model` or `mlx`. | `air_llm/tests/test_bonsai_automodel.py`, lines 230 to 265 and 307 to 317 (they read `auto_model.py` and import it without MLX) |

## 2. Facts checked and assumed

### 2.1 Checked

Read or grepped at `e99be48` and re-checked at `b57759f`. Line numbers are those of the file as it is in the tree.

- **C1** `air_llm/airllm/auto_model.py` (130 lines, BMX-16 merged). Mapping from the unit's stale numbers:
  - The `is_on_mac_os` binding: `if is_on_mac_os:` at line 13 and `from airllm import AirLLMLlamaMlx` at line 14. The unit says lines 10 and 11.
  - `_is_local_bonsai_pack` at lines 47 to 53; `_is_bonsai_repo` at lines 56 to 63; `class AutoModel:` at line 66. The new helper goes after line 63.
  - `get_architecture` at lines 74 to 82; `get_module_class` at lines 85 to 92.
  - `from_pretrained`: `def` at line 95. Local-pack branch: comment at 96, `if _is_local_bonsai_pack(...)` at 97, return at 98. macOS block: `if is_on_mac_os:` at 100, the Bonsai `if bonsai:` at 110 with its return at 111, the gate `raise ValueError` at 112 to 116, `return AirLLMLlamaMlx(...)` at 117. Generic path: `bonsai = False` at 119, `try` at 120, `get_module_class` at 121, `except` at 122 with `_is_bonsai_repo` and `raise` at 123 to 125, `if bonsai:` at 126 and its return at 127, `importlib.import_module` at 128, `getattr` at 129, `return class_(...)` at 130.
  - The unit's "lines 65 to 74" is now 100 to 117. "76 to 79" is now 119 to 130. The constructor calls that the unit cites at "74 and 79" are now at 98, 111, 117, 127 and 130.
- **C2** `air_llm/airllm/__init__.py` (MTC-02 merged at `05f6c19`): the MXP-05 guard at lines 4 to 6; `from ._exports import export_torch_classes` at line 13; `if is_on_mac_os:` at line 15 with the Bonsai, Llama and `AutoModel` imports at lines 16 to 18 and `export_torch_classes(globals(), __name__)` at line 19; `else:` at line 20 with the same call at line 21. `air_llm/airllm/_exports.py` puts `AirLLMBaseModel` into the package namespace (line 12) and imports the optional classes, `AirLLMQwen3_5` among them, defensively (lines 19 to 41: a failed import gives a warning, not an error). So on darwin `getattr(importlib.import_module("airllm"), class_name)` finds `AirLLMBaseModel`.
- **C3** The constructors: `AirLLMBaseModel.__init__` (`airllm_base.py` line 84), `AirLLMLlamaMlx.__init__` (`airllm_llama_mlx.py` line 245; the unit says lines 233 to 236) and `AirLLMBonsaiMlx.__init__` (`bonsai_mlx/model.py` line 32) take no `backend` and no `**kwargs`. This confirms the unit's Decisions, second bullet.
- **C4** MTC-03 is done: `ModelPersister.require("safetensors")` at `airllm_base.py` line 151, before the split. MTC-01 is done: `require` at `persist/model_persister.py` line 44.
- **C5** `air_llm/tests/conftest.py`: the session fixture `tiny_pack_dir` at lines 38 and 39.
- **C6** `air_llm/tests/test_bonsai_automodel.py` (BMX-16, 14 test functions). Four of them pin what this unit changes or must keep: `test_macos_branch` (the gate message is matched with "not supported on macOS"), `test_darwin_branch_exports_class` (reads `__init__.py` text, lines 268 to 273), `test_auto_model_imports_without_mlx` (reads `auto_model.py` text, lines 230 to 265) and `test_kwargs_are_passed` (`compression` raises `ValueError` from the Bonsai class). None of them needs a change.
- **C7** Plan statuses at `b57759f`: MTC-01, MTC-02, MTC-03, MTC-06, MTC-07, BMX-16, BMX-18, BMX-20 and MXP-05 are `done`. MTC-04 is `planned` (in review on its branch).
- **C8** Other files that name `auto_model.py`, by grep of `units/*.md` and `plans/*.md`: BMX-16 (merged) and MTC-05 change it. `plans/MTC-02.md` section 3 says `auto_model.py` is not changed; `plans/MTC-04.md` and `plans/MTC-07.md` do not change it. `air_llm/tests/test_automodel_backend.py` is named only by MTC-05 (`plans/BMX-18.md` C13 and line 157).
- **C9** `units/README.md` wave 7 (line 154) lists MTC-05 with BMX-18 and BMX-20. Neither of those changes `auto_model.py` or `test_automodel_backend.py`.
- **C10** The unit header: `blocked_by` is BMX-16, MTC-02, MTC-03; `unblocks` is DAM-09 and MTC-08. The six unit criteria are unchecked.
- **C11** The gate message, lines 112 to 116, is one `ValueError` with the text "{arch} is not supported on macOS yet. The macOS backend (MLX) only runs Llama-style models: {list}."
- **C12** `get_architecture` and `get_module_class` take `**kwargs` and read only `hf_token` (lines 74 and 85). A `compression` keyword passes through them unchanged.
- **C13** `plans/BMX-16.md` section 8 and R-13 name the anchors for this unit: the first statement of `from_pretrained`, the `if is_on_mac_os:` line (kept), the `if bonsai:` branch before the constructor. The BMX-16 fallback runs the lookup first, which the unit's test `test_bonsai_repo_id_and_backend` needs.
- **C15** Checked by the reviser in a scratch copy of `air_llm/` (outside the repository; nothing in the tree changed), with the Linux venv: steps 2 to 4 applied from this plan's code blocks; `T tests/test_automodel_backend.py tests/test_bonsai_automodel.py` gave 20 passed (6 new, 14 existing); the offline suite gave the same 15 failures before and after (all from files outside `air_llm/` that the scratch copy lacks: `test_bonsai_check_script.py`, `test_ci_workflow_*.py`; in the real tree they are expected to pass) and 276 passed before, 282 after; each mutation of the step 8 table made its named test fail.
- **C14** The downstream text was read: `units/MTC-08-readme-torch-backend.md` (Scope, bullets 1 and 2); `units/DAM-09-torch-mps-route.md` (steps 2, 4 and 5); `units/DAM-10-mac-torch-exports-lora-example.md` (step 2); `docs/apple-silicon-limitations.md` row F1 (line 44).

### 2.2 Assumed (not verified in this round)

- **A1, A2** (venv present; `tiny_pack_dir` accepted by `is_bonsai_config`): now checked by the run in C15.
- **A3** On a real Mac, `getattr(airllm, "AirLLMBaseModel")` works. The code path is checked (C2) and MTC-02's tests check it on Linux with the platform patched; it has not been run on a Mac (DAM-09).
- **A4** A real `from_pretrained(repo, backend="torch")` on a Mac reaches `AirLLMBaseModel` and then MTC-03's `require`. DAM-09 checks this.
- **A5** `transformers.AutoConfig` does not recognise the Bonsai pack's `model_type` (`units/README.md`, V11, checked there). Only the repo-id test depends on it, and that test patches the lookup, so the assumption is not load-bearing.

## 3. Files to change

1. `air_llm/airllm/auto_model.py` (edit; section 4, steps 2 and 3). Anchors by content: the first statement of `from_pretrained`, the `if is_on_mac_os:` line, the gate message, the `try` and the `if bonsai:` block of the generic path. No import is added.
2. `air_llm/tests/test_automodel_backend.py` (new; section 5). Six tests with the unit's names.

Not changed: `air_llm/airllm/__init__.py` (MTC-02), `airllm_base.py` (MTC-03, MTC-04), `airllm_llama_mlx.py` (LMX-06, MTC-09), `bonsai_mlx/*`, `tests/test_bonsai_automodel.py`, `README.md`, `units/*`, `modules/*`, `docs/*`, and every other plan. This plan file is `plans/MTC-05.md`. The orchestrator commits.

## 4. Procedure

**Step 1. Check the starting state.** `git diff --quiet -- air_llm/airllm/auto_model.py` must succeed. `grep -c 'kwargs.pop("backend"' air_llm/airllm/auto_model.py` must print `0`. `test -e air_llm/tests/test_automodel_backend.py` must fail. Run `T tests/test_bonsai_automodel.py` and keep the pass count as the baseline for step 6. `T` is defined in `units/README.md`.

**Step 2. Add a helper after `_is_bonsai_repo`.** The anchor is the `return False` that ends `_is_bonsai_repo`, just before `class AutoModel:`. Insert, with one blank line before and after:

```python
def _refuse_torch_for_bonsai(backend) -> None:
    if backend == "torch":
        raise ValueError(
            'the Bonsai pack runs only on MLX: pass backend=None or backend="mlx" for this checkpoint'
        )
```

**Step 3. Replace the whole `from_pretrained` method.** The anchor is the `@classmethod` line above `def from_pretrained` through the final `return class_(...)`. The method becomes:

```python
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        # The keyword is consumed here, first, so that no model class receives it.
        backend = kwargs.pop("backend", None)
        # Checked before any file is read and before any lookup runs.
        if backend not in (None, "mlx", "torch"):
            raise ValueError(f'backend must be None, "mlx" or "torch", not {backend!r}')

        # The Bonsai pack is routed first, before any architecture lookup.
        if _is_local_bonsai_pack(pretrained_model_name_or_path):
            _refuse_torch_for_bonsai(backend)
            return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)

        # backend="torch" skips the MLX gate on every system and takes the generic path below.
        if is_on_mac_os and backend != "torch":
            # Check this before AirLLMLlamaMlx downloads and splits the whole checkpoint, otherwise an
            # unsupported model only fails (or gives garbage) after that is done.
            bonsai = False
            try:
                arch = AutoModel.get_architecture(pretrained_model_name_or_path, *inputs, **kwargs)
            except Exception:
                bonsai = _is_bonsai_repo(pretrained_model_name_or_path, kwargs)
                if not bonsai:
                    raise  # the original exception object
            if bonsai:
                return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)
            if arch and arch not in MLX_ARCHITECTURES:
                raise ValueError(
                    f"{arch} is not supported on macOS yet. The macOS backend (MLX) only runs "
                    f"Llama-style models: {', '.join(sorted(MLX_ARCHITECTURES))}. "
                    'To use the PyTorch classes on the MPS device instead, pass backend="torch" '
                    "(experimental)."
                )
            return AirLLMLlamaMlx(pretrained_model_name_or_path, *inputs, **kwargs)

        bonsai = False
        try:
            module, class_name = AutoModel.get_module_class(pretrained_model_name_or_path, *inputs, **kwargs)
        except Exception:
            bonsai = _is_bonsai_repo(pretrained_model_name_or_path, kwargs)
            if not bonsai:
                raise  # the original exception object
        if bonsai:
            _refuse_torch_for_bonsai(backend)
            return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)
        if backend == "mlx":
            raise ValueError(
                'backend="mlx" needs macOS and a Llama-style model; on this system use '
                'backend=None or backend="torch"'
            )
        module = importlib.import_module(module)
        class_ = getattr(module, class_name)
        return class_(pretrained_model_name_or_path, *inputs, **kwargs)
```

What changed in words, against the BMX-16 text:
- The pop and the value check are new, and come first.
- The local-pack branch calls `_refuse_torch_for_bonsai` before its constructor call.
- The macOS condition gains `and backend != "torch"`. Nothing else in that block changes except the one added sentence in the gate message.
- The generic path gains the refusal in its Bonsai branch and the `"mlx"` check after the lookup.
- `_is_local_bonsai_pack`, `_is_bonsai_repo`, `_bonsai_class`, the module imports and the top of the file are unchanged.

**Step 4. Create `air_llm/tests/test_automodel_backend.py`** with the content of section 5.2, verbatim.

**Step 5. Run the new file.** `T tests/test_automodel_backend.py` must print six passed.

**Step 6. Run the unchanged file.** `T tests/test_bonsai_automodel.py` must print the baseline count from step 1.

**Step 7. Run the suite offline.** `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests`. The failures must be the ones that were there before this change (none expected from this change). The passed count must be the baseline plus six.

**Step 8. Mutation check.** Apply each mutation in turn to a copy or in place, run the named test, and then restore the file (`git diff` must show only the intended change). Each mutation must make the named test fail:

| Mutation of `auto_model.py` | Test that must fail |
|---|---|
| The pop is replaced by `backend = None`, so the keyword stays in `kwargs` and reaches the stub | `test_macos_torch_backend_skips_gate`, `test_linux_backends` |
| The macOS condition is `if is_on_mac_os:` (no `and backend != "torch"`) | `test_macos_torch_backend_skips_gate` |
| The value check is deleted | `test_invalid_value_before_any_lookup` |
| The refusal in the local-pack branch is deleted | `test_bonsai_pack_path_and_backend` |
| The refusal in the generic Bonsai branch is deleted | `test_bonsai_repo_id_and_backend` |
| The `"mlx"` check is moved before the lookup | `test_bonsai_repo_id_and_backend` |
| The `"mlx"` check is deleted | `test_linux_backends` |
| The sentence with `backend="torch"` is removed from the gate message | `test_macos_default_is_unchanged` |

**Step 9. Check the tree.** `git status --short` must list only `air_llm/airllm/auto_model.py` and `air_llm/tests/test_automodel_backend.py` from this unit. Other agents' files must not be touched. Do not commit.

## 5. One test for each acceptance criterion

### 5.1 Table

| Unit criterion | Test | Asserts |
|---|---|---|
| 1 `test_macos_torch_backend_skips_gate` | `test_macos_torch_backend_skips_gate` | With `is_on_mac_os` True, `get_architecture` failing when called, and `get_module_class` stubbed: `from_pretrained("org/name", backend="torch")` constructs the stub with no `backend` keyword, and the MLX stub is not constructed |
| 2 `test_macos_default_is_unchanged` | `test_macos_default_is_unchanged` | Same patches as test 1 (the torch stub module too) with a fixed architecture. With `"LlamaForCausalLM"`: `None`, `"mlx"` and no keyword construct the MLX stub, without `backend`. With `backend=None` and `"Qwen3_5ForConditionalGeneration"` the gate raises `ValueError` whose text contains `backend="torch"` and the kept "not supported on macOS"; the torch stub is never constructed |
| 3 `test_invalid_value_before_any_lookup` | `test_invalid_value_before_any_lookup` | `backend="x"` raises `ValueError` for a repo id and for the tiny pack path, with `get_architecture`, `get_module_class`, `hf_hub_download` and the local-pack test all failing when called. The check also runs with `is_on_mac_os` True and False (extra guard, same test) |
| 4 `test_linux_backends` | `test_linux_backends` | On the unpatched Linux host: `"torch"` and `None` construct the stub; `"mlx"` raises `ValueError` and constructs nothing |
| 5 `test_bonsai_pack_path_and_backend` | `test_bonsai_pack_path_and_backend` | For the tiny pack path, with `is_on_mac_os` False and True: `"torch"` raises `ValueError` naming MLX; `"mlx"` and `None` construct the Bonsai stub with no `backend`; no lookup and no download |
| 6 `test_bonsai_repo_id_and_backend` | `test_bonsai_repo_id_and_backend` | With the lookup failing and `config.json` returning the tiny pack's: `"mlx"` and `None` construct the Bonsai stub with no `backend`; `"torch"` raises `ValueError` naming MLX, after exactly one more lookup (on Linux and on macOS); the download happens only after a failed lookup |
| 7 `T tests/test_bonsai_automodel.py` still passes | existing file, no new test | Unchanged file, same pass count as the baseline (step 6) |

### 5.2 Test file `air_llm/tests/test_automodel_backend.py` (new)

```python
import sys
import types

import huggingface_hub
import pytest

import airllm.auto_model as auto_model
from airllm.auto_model import AutoModel

MOD = "mtc05_stub_module"
LLAMA = "LlamaForCausalLM"
QWEN35 = "Qwen3_5ForConditionalGeneration"


def _make_stub(built):
    class Stub:
        def __init__(self, *args, **kwargs):
            built.append((args, kwargs))

    return Stub


def _fail(*args, **kwargs):
    raise AssertionError("must not be called")


def _no_download(monkeypatch):
    # Every test is offline. _is_bonsai_repo swallows errors, so a download shows up as a failed
    # assertion or as the wrong error type, never as a network call.
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _fail)


def _use_stub_module(monkeypatch, cls):
    mod = types.ModuleType(MOD)
    mod.Stub = cls
    monkeypatch.setitem(sys.modules, MOD, mod)
    monkeypatch.setattr(AutoModel, "get_module_class", lambda *a, **k: (MOD, "Stub"))


def _fixed_arch(monkeypatch, value):
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(lambda cls, *a, **k: value))


def _macos(monkeypatch, mlx_built):
    monkeypatch.setattr(auto_model, "is_on_mac_os", True)
    monkeypatch.setattr(auto_model, "AirLLMLlamaMlx", _make_stub(mlx_built), raising=False)


def test_macos_torch_backend_skips_gate(monkeypatch):
    mlx_built, built = [], []
    _macos(monkeypatch, mlx_built)
    _no_download(monkeypatch)
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(_fail))
    _use_stub_module(monkeypatch, _make_stub(built))

    AutoModel.from_pretrained("org/name", backend="torch")

    assert built == [(("org/name",), {})]
    assert mlx_built == []


def test_macos_default_is_unchanged(monkeypatch):
    mlx_built, built = [], []
    _macos(monkeypatch, mlx_built)
    _no_download(monkeypatch)
    _use_stub_module(monkeypatch, _make_stub(built))  # the same patches as the first test

    _fixed_arch(monkeypatch, LLAMA)
    AutoModel.from_pretrained("org/name")
    AutoModel.from_pretrained("org/name", backend=None)
    AutoModel.from_pretrained("org/name", backend="mlx")
    assert mlx_built == [(("org/name",), {})] * 3

    _fixed_arch(monkeypatch, QWEN35)
    with pytest.raises(ValueError) as info:
        AutoModel.from_pretrained("org/name", backend=None)
    assert 'backend="torch"' in str(info.value)
    assert "not supported on macOS" in str(info.value)  # the gate's text is kept
    assert len(mlx_built) == 3
    assert built == []  # the torch stub is never reached without backend="torch"


def test_invalid_value_before_any_lookup(monkeypatch, tiny_pack_dir):
    _no_download(monkeypatch)
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(_fail))
    monkeypatch.setattr(AutoModel, "get_module_class", _fail)
    monkeypatch.setattr(auto_model, "_is_local_bonsai_pack", _fail)
    for mac in (False, True):
        monkeypatch.setattr(auto_model, "is_on_mac_os", mac)
        for path in ("org/name", str(tiny_pack_dir)):
            with pytest.raises(ValueError):
                AutoModel.from_pretrained(path, backend="x")


def test_linux_backends(monkeypatch):
    assert auto_model.is_on_mac_os is False  # the unpatched Linux host
    _no_download(monkeypatch)
    built = []
    _use_stub_module(monkeypatch, _make_stub(built))

    AutoModel.from_pretrained("org/name", backend="torch")
    AutoModel.from_pretrained("org/name")
    assert built == [(("org/name",), {})] * 2

    with pytest.raises(ValueError):
        AutoModel.from_pretrained("org/name", backend="mlx")
    assert len(built) == 2


def test_bonsai_pack_path_and_backend(monkeypatch, tiny_pack_dir):
    import airllm.bonsai_mlx.model as bonsai_model

    built = []
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", _make_stub(built))
    monkeypatch.setattr(AutoModel, "get_architecture", classmethod(_fail))
    _no_download(monkeypatch)
    path = str(tiny_pack_dir)
    for mac in (False, True):
        monkeypatch.setattr(auto_model, "is_on_mac_os", mac)
        with pytest.raises(ValueError, match="MLX"):
            AutoModel.from_pretrained(path, backend="torch")
        AutoModel.from_pretrained(path, backend="mlx")
        AutoModel.from_pretrained(path)
    assert built == [((path,), {})] * 4


def test_bonsai_repo_id_and_backend(monkeypatch, tiny_pack_dir):
    import airllm.bonsai_mlx.model as bonsai_model

    lookups, downloads, built = [], [], []

    def unrecognized(*args, **kwargs):
        lookups.append(args)
        raise ValueError("unrecognized")

    def config_download(repo_id, filename, token=None, **kwargs):
        downloads.append((repo_id, filename))
        return str(tiny_pack_dir / "config.json")

    monkeypatch.setattr(AutoModel, "get_module_class", unrecognized)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", config_download)
    monkeypatch.setattr(bonsai_model, "AirLLMBonsaiMlx", _make_stub(built))

    AutoModel.from_pretrained("org/name", backend="mlx")
    AutoModel.from_pretrained("org/name")
    assert built == [(("org/name",), {})] * 2
    assert len(lookups) == 2

    with pytest.raises(ValueError, match="MLX"):
        AutoModel.from_pretrained("org/name", backend="torch")
    assert len(lookups) == 3  # the lookup ran before the check
    assert len(built) == 2

    monkeypatch.setattr(auto_model, "is_on_mac_os", True)
    with pytest.raises(ValueError, match="MLX"):
        AutoModel.from_pretrained("org/name", backend="torch")
    assert len(lookups) == 4
    assert len(downloads) == len(lookups)  # the config.json fallback runs only after a failed lookup
    assert len(built) == 2
```

Notes on the test code. Each test names its seams: `auto_model.is_on_mac_os`, `auto_model.AirLLMLlamaMlx` (set with `raising=False`, because the name exists only on darwin, `auto_model.py` lines 13 and 14), `AutoModel.get_architecture`, `AutoModel.get_module_class`, `huggingface_hub.hf_hub_download` and `bonsai_mlx.model.AirLLMBonsaiMlx`, which `_bonsai_class()` reads at call time. No test imports `airllm` under a patched platform.

## 6. Agreement with other units, and merge order

### 6.1 `air_llm/airllm/auto_model.py`

- **BMX-16 (done, merged at `545e65a`).** It added the local-pack branch (lines 96 to 98), the helpers `_is_local_bonsai_pack`, `_is_bonsai_repo` and `_bonsai_class`, and the `if bonsai:` branches of both paths. The current file is the base of this plan.
- **MTC-05 (this plan).** It adds the pop and the value check at the top, the refusal in the local-pack branch, the `and backend != "torch"` condition, one sentence in the gate message, the refusal and the `"mlx"` check in the generic path, and the helper after `_is_bonsai_repo`. The hunks sit on the same function as BMX-16's hunks, so the order matters for a text merge. It is fixed by `blocked_by` (BMX-16 first). BMX-16 is merged, so the reverse order cannot happen.
- BMX-16's anchors are kept: the local-pack check is still the first statement after the pop, the macOS block keeps its place and body (only its `if` condition changes, to add `and backend != "torch"`), and the `if bonsai:` branch still calls `_bonsai_class()` before the constructor. `plans/BMX-16.md` section 8 agrees.
- `tests/test_bonsai_automodel.py` passes unchanged with this text (criterion 7, step 6). Its tests stub the same seams, so they do not depend on MTC-05's new file.

### 6.2 `air_llm/airllm/__init__.py` (MTC-02)

- **MTC-02 (done, merged at `05f6c19`).** It added `_exports.py`, puts `export_torch_classes(globals(), __name__)` in both branches, and keeps the MXP-05 guard and the BMX-16 Bonsai import (C2). It did not change `auto_model.py`.
- **No common file.** MTC-05 does not touch `__init__.py` or `_exports.py`.
- **Linux tests.** The new tests patch the lookup, so they do not depend on the export. `test_darwin_branch_exports_class` in `test_bonsai_automodel.py` reads only the Bonsai line, which MTC-02 kept; it passes (C15).
- **Darwin behaviour.** The generic path reads `getattr(airllm, "AirLLMBaseModel")` (D7), which MTC-02's export provides on darwin. This is why MTC-02 is a blocker; it is satisfied.

### 6.3 `air_llm/airllm/airllm_base.py` (MTC-03 done, MTC-04 planned)

- MTC-03 (done) adds `require("safetensors")` before the split (line 151). MTC-05 relies on it for the darwin conflict rule (D10). No change by MTC-05.
- MTC-04 (planned) adds the compression guard in the same constructor, before the split. `plans/MTC-04.md` (section about DAM-10 and MTC-05) says that MTC-05 has no compression logic and forwards `**kwargs` unchanged. That holds here (C12). No file in common.

### 6.4 Test files

- `air_llm/tests/test_automodel_backend.py` is new and is named only by this unit (C8).
- `air_llm/tests/test_bonsai_automodel.py` is not changed (D13).
- MTC-02's two split-test edits (`test_qwen3_8_split.py`, `test_qwen38_flash_next_split.py`) are unrelated to `AutoModel`.

### 6.5 Downstream units

- **MTC-08 (README, blocked by MTC-05).** Its text says that `AutoModel.from_pretrained(repo, backend="torch")` uses the PyTorch classes on MPS, that the default stays MLX, and that one process uses one backend. This plan does all three (D1, D10). MTC-08 does not quote the gate message, so the sentence of D9 is not tied to its wording. Agreement.
- **DAM-09 (deferred; blocked by DAM-01, MTC-05, MTC-09).** Step 2 (`backend="torch"` gives a torch class on `mps`, with `.safetensors` shards) relies on D1, D7 and MTC-03. Step 4 (a) expects MTC-01's `RuntimeError` before any shard download. In this plan the `config.json` fetch happens in `get_architecture`, and the `RuntimeError` comes from `AirLLMBaseModel.__init__` before the split (D10). Step 5 (Qwen3.5 through `ARCH_OVERRIDES`) relies on D7. DAM-09 cites `auto_model.py` line 25 for that mapping; it is at line 28 now. That is a stale number in DAM-09, not changed here (OP-4). Agreement.
- **DAM-10 (deferred; blocked by DAM-01, MTC-02, MTC-04, MTC-06, MTC-07).** Step 2 (`from_pretrained(<repo>, backend="torch", compression="4bit")`) relies on D2: `compression` is not popped, so it reaches the guard of MTC-04, which raises before any shard. Agreement.
- **MTC-07 (example script).** Its plan (line 293) says that MTC-05 "adds `backend=None`". This plan adds a keyword that is popped from `kwargs`, as the unit says. For any call with the keyword the behaviour is the same, and MTC-07 passes no `backend`. See OP-5.
- **BMX-18 and BMX-20 (wave 7, parallel with MTC-05).** BMX-18's demo passes no `backend` and uses a local pack, which is the path of D4 and returns the Bonsai class (unchanged). `plans/BMX-18.md` C13 and line 157 name the same Files as this plan. No common file with BMX-20. Either order works.
- **BMX-13 and BMX-22 plans.** They already state that the Bonsai constructor never receives `backend` and that `"torch"` with a local Bonsai pack raises (`plans/BMX-13.md` C-15; `plans/BMX-22.md` C18). Agreement.

## 7. Open points (decided by the planner, simplest option)

- **OP-1 Merge order.** Settled: MTC-02 is merged (`05f6c19`) before this unit, as `blocked_by` says. No code workaround is needed (section 6.2).
- **OP-2 `backend="mlx"` outside macOS.** The check raises after the lookup, not before. A Bonsai repo id must return the Bonsai class for `"mlx"` on every system (unit Scope step 7), and the Bonsai decision for a repo id can only be made after the lookup (S1). The only order that satisfies both is lookup, then Bonsai check, then the `"mlx"` check. It is the one written in step 3.
- **OP-3 Message wording.** The value-error and `"mlx"` messages are the planner's wording. The unit fixes no wording except the gate sentence (`backend="torch"`), which is in D9. Tests match only `MLX`, `backend="torch"` and the existing "not supported on macOS".
- **OP-4 Stale line numbers.** The unit (lines 65 to 74, 76 to 79, 10 and 11, 74 and 79, and 233 to 236 for `airllm_llama_mlx.py`) predates BMX-16 and the later merges. The planner does not edit units, so the plan anchors on content and gives the mapping in C1. `units/DAM-09-torch-mps-route.md` cites `auto_model.py` line 25 for the Qwen3.5 mapping; it is line 28 now. Not changed here.
- **OP-5 MTC-07 plan wording.** It says MTC-05 "adds `backend=None`" to the signature. The unit says the keyword is popped from `kwargs`. The plan follows the unit. The observable behaviour is the same, and MTC-07 passes no `backend`. The MTC-07 plan is another unit's file and is not changed.
- **OP-6 Optional classes on darwin.** If one optional class, for example `AirLLMQwen3_5`, is not exported on darwin, the generic path raises `AttributeError` from `getattr`, not a clear message. The unit does not ask for a clearer error. Simplest option: leave it. DAM-09 step 5 would show it on a Mac; a clearer error would be a new unit.
- **OP-7 MTC-OP2.** No automatic torch fallback when the MLX gate rejects an architecture. This plan adds none (D1, D9). Recorded for reviewers, no change.

## 8. Summary of checked and assumed

- **Checked by reading and grep:** the current `auto_model.py` text and its line map (C1); the constructors take no `backend` (C3); MTC-01 and MTC-03 are merged (C4); the fixture (C5); the existing `test_bonsai_automodel.py` tests that must keep passing (C6); plan statuses (C7); which files other units change (C8, C9); the unit's header and criteria (C10); the gate message (C11); the kwargs flow (C12); BMX-16's anchors (C13); the downstream texts (C14); the HEAD move from `e99be48` to `b57759f` and its diff (section header).
- **Checked by a run (reviser, scratch copy):** the new tests, the unchanged BMX-16 tests, the offline suite and the mutation table (C15).
- **Assumed:** the darwin export of MTC-02 works on a real Mac (A3, checked on Linux only); the torch route on a Mac (A4, DAM-09); the Bonsai pack's `model_type` is unknown to `AutoConfig` (A5, not load-bearing).
- **Not decided here:** nothing. The open points OP-1 to OP-7 are decided by the planner with the simplest option.

## Review parts

One part (small plan: one source file, one new test file).

- **Part 1.** Section 4, steps 1 to 9 (the helper, the new `from_pretrained`, the new test file, the runs, the mutation check and the tree check), and section 5, all seven criteria: `test_macos_torch_backend_skips_gate`, `test_macos_default_is_unchanged`, `test_invalid_value_before_any_lookup`, `test_linux_backends`, `test_bonsai_pack_path_and_backend`, `test_bonsai_repo_id_and_backend`, and the unchanged `tests/test_bonsai_automodel.py`. Files: `air_llm/airllm/auto_model.py`, `air_llm/tests/test_automodel_backend.py`.
