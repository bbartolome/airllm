---
id: BMX-16
title: Route prism_hadamard_qwen35 from AutoModel to the Bonsai class before the architecture check
unit: units/BMX-16-automodel-routing.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: 1ad3b02
status: planned
---

# BMX-16 — Plan: AutoModel routing

This plan implements `units/BMX-16-automodel-routing.md`. It changes two existing files and adds one test file: `air_llm/airllm/auto_model.py` (three imports, three helpers, and the body of `from_pretrained`), `air_llm/airllm/__init__.py` (one import line in the darwin branch) and `air_llm/tests/test_bonsai_automodel.py` (new). No other file changes.

The plan was written on `385c1f8` and revised on `1ad3b02` (BMX-14 merged in between; it changes `bonsai_mlx/model.py` and adds `tests/test_bonsai_forward.py`, and no file of this plan) (C-1).

Section 1 lists the decisions and their sources. Section 2 lists the facts checked and assumed. Every criterion is kept as written. AC10 is implemented with the `sys.meta_path` finder it names: the AC10 child process loads only `config.py` by file path and never imports `transformers`, so the finder does not break it (C-11, R-8). The stronger check that `import airllm.auto_model` works without MLX is an extra test, E3, which blocks MLX with `sys.modules` entries set to `None` (C-10).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The Bonsai check reads the raw `model_type` (`prism_hadamard_qwen35`), not `architectures`. The pack has no top-level `architectures`, and `AutoConfig` cannot load it. | Unit, Decisions bullet 1; B1, F11 (`docs/apple-silicon-limitations.md` lines 54 and 239); V11 (`units/README.md` line 219); `air_llm/airllm/bonsai_mlx/config.py` lines 20 to 21 (CHECKED) |
| D2 | A local directory with a `config.json` is read first, before `AutoConfig` and before any network call. A read error or a JSON error means "not a Bonsai pack". | Unit, Scope "Local directory" and Decisions bullet 3 |
| D3 | S1: no `config.json` download for a repo id that resolves. `hf_hub_download` runs only after the lookup has raised. When the download or its parse fails, or the config is not Bonsai, the original exception is re-raised. | `plans/DECISIONS.md` S1 (lines 12 and 13); unit Decisions bullet 2 |
| D4 | Only the architecture lookup is inside a `try`. Every model constructor is outside every `try`. | Unit, Decisions bullet 6 and Scope "Repo id" |
| D5 | The routing is in `from_pretrained`, for both platform branches, so that Linux with `mlx[cpu]` and macOS behave alike. | Unit, Decisions bullet 5; `plans/DECISIONS.md` OP8 and the M4 demo on Linux (`units/README.md` M4) |
| D6 | `auto_model.py` imports `bonsai_mlx.config` at module level. `bonsai_mlx.model`, which needs MLX, is imported inside `_bonsai_class()`. `config.py` does not import `mlx`, and the package file is lazy. | Unit, Decisions bullet 4; `modules/bonsai-mlx.md` line 73; BMX-23 D13 (`plans/BMX-23.md` line 39) |
| D7 | `AirLLMBonsaiMlx` is exported from `airllm` on darwin only. On Linux it is reached as `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`. | `plans/DECISIONS.md` OP8 (lines 29 and 30); unit Out of scope |
| D8 | Order: MXP-05 (done), then BMX-16. The MXP-05 guard stays above the darwin block. | `plans/DECISIONS.md` "Hard blocker and DAM ordering"; `units/README.md` "Files that more than one unit changes", row `air_llm/airllm/__init__.py`; `plans/MXP-05.md` D5 |
| D9 | The macOS branch is tested with mocks on Linux: `monkeypatch` of `auto_model.is_on_mac_os`, and a stub `AirLLMLlamaMlx` bound with `raising=False`. A text check covers the darwin export. The real darwin import is DAM-01 step 5. | Unit, Decisions bullet 7 and criteria; `units/README.md` "Test environments"; `modules/mlx-platform.md` "Testing principles" (no global patch of `sys.platform` in the test process) |
| D10 | No test uses the network. Every lookup and download is patched. No test writes into the repository. | `modules/bonsai-mlx.md` "Testing principles"; unit Decisions bullet 9 |
| D11 | Errors are plain `ValueError` and `ImportError`, with a message that names the cause. | `modules/bonsai-mlx.md` "Cross-cutting decisions" (Errors) |
| D12 | `hf_hub_download` is called as a module attribute, at call time, so that the tests can patch `huggingface_hub.hf_hub_download`. | Unit criteria (`huggingface_hub.hf_hub_download` is patched) |
| D13 | Unchanged: `MLX_ARCHITECTURES`, `ARCH_OVERRIDES`, `get_architecture`, `get_module_class`, the macOS gate and its text, and the two constructor calls (today lines 74 and 79). | Unit, Scope "Nothing else changes" |
| D14 | No new dependency. `huggingface-hub` is already declared in `air_llm/setup.py` (line 36). | `air_llm/setup.py` line 36 (CHECKED) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Tree and base.** At revision HEAD is `1ad3b02`. `git diff --stat 385c1f8 HEAD -- air_llm/` lists only `airllm/bonsai_mlx/model.py` (BMX-14: MLX imports at the top, methods after `__init__`) and `tests/test_bonsai_forward.py` (new). `auto_model.py`, `__init__.py`, `config.py` and `source.py` are unchanged, so C-2 to C-5 and C-7 hold; C-6 and C-17 carry the new line numbers of `model.py`.
- **C-2 `auto_model.py` at HEAD.** `MLX_ARCHITECTURES` is at line 31. `get_architecture` is at lines 42 to 50 (`AutoConfig.from_pretrained(..., trust_remote_code=True)` at lines 44 and 47). `get_module_class` is at lines 53 to 60. `from_pretrained` is at lines 63 to 79: the darwin branch is lines 65 to 74 (lookup at line 68, gate raise at lines 69 to 73, `AirLLMLlamaMlx(...)` at line 74), and the generic branch is lines 76 to 79 (lookup at line 76, constructor at line 79). `AirLLMLlamaMlx` is bound on darwin only, at lines 10 and 11. Every line number the unit cites for this file is correct.
- **C-3 `__init__.py` at HEAD (MXP-05 applied).** The guard is at lines 4 to 6, with the call `check_macos_arch(platform, _host_platform.machine())` at line 6. `if is_on_mac_os:` is at line 13, `from .airllm_llama_mlx import AirLLMLlamaMlx` at line 14, `from .auto_model import AutoModel` at line 15, and `else:` at line 16. The unit's "lines 8 to 10" are now lines 13 to 15 (`plans/MXP-05.md` C-9 and C-12 agree).
- **C-4 `bonsai_mlx/config.py`.** `read_raw_config` is at lines 15 to 17 (`json.load`). `is_bonsai_config` is at lines 20 to 21: an `isinstance(raw, dict)` check, then `raw.get("model_type") == BONSAI_MODEL_TYPE`. `load_bonsai_config` is at lines 24 to 25. The imports are `json`, `dataclasses`, `pathlib` and `typing` only.
- **C-5 `bonsai_mlx/__init__.py`.** No eager import; names resolve through a PEP 562 `__getattr__` (BMX-23).
- **C-6 `bonsai_mlx/model.py`.** `AirLLMBonsaiMlx.__init__` has the Llama parameter names. `compression` and `delete_original` raise `ValueError` before anything is read (lines 20 to 23). The constructor calls `resolve_pack_dir`, `load_bonsai_config`, `BonsaiWeights.open` and `AutoTokenizer.from_pretrained` (lines 35 to 38). Since BMX-14, `model.py` imports `mlx.core` and `mlx.nn` at module level (lines 3 and 4), so it must stay a lazy import in `auto_model.py` (D6). It accepts every keyword AutoModel passes today and does not accept `backend`; MTC-05 pops that keyword first (`plans/BMX-13.md` C-15).
- **C-7 `bonsai_mlx/source.py`.** `resolve_pack_dir` raises `FileNotFoundError("not a local pack directory: ...")` for any argument that is not a directory (line 7). So the class accepts a repo id only after BMX-17 is merged (OP-4).
- **C-8 `tests/conftest.py`.** `collect_ignore` is set only on darwin without MLX, and it ignores each test file with a top-level `import airllm` or `from airllm` line (regex at line 16). The new test file matches that rule, so on a Mac without MLX it is ignored, as intended.
- **C-9 Module identity (probe P-a, run in the venv from `air_llm/`, outside the repository).** `import air_llm.airllm.auto_model` and `import airllm.auto_model` in one process give two distinct module objects. `tests/test_automodel.py` line 8 uses `from ..airllm.auto_model import AutoModel`, and `tests/test_bonsai_model_init.py` lines 9 to 10 use absolute `airllm.` names. A stub patched into one tree is invisible to the other, so the new test file uses absolute names only.
- **C-10 Probe P-b.** With `sys.modules["mlx"]`, `["mlx.core"]` and `["mlx.nn"]` set to `None`, `import airllm.auto_model` succeeds on Linux, and `importlib.util.find_spec("mlx")` returns `None`.
- **C-11 Probe P-c (re-run by the reviser in a `/tmp` copy).** A `sys.meta_path` finder that raises `ImportError` for `mlx` breaks `import transformers`: `transformers/utils/import_utils.py` line 78 calls `importlib.util.find_spec("mlx")`, the finder raises, and the import fails. This matters only for a child that imports `transformers`. AC10's child, as the criterion words it, does not: it reads `auto_model.py` as text and loads `airllm/bonsai_mlx/config.py` by file path (imports: `json`, `dataclasses`, `pathlib`, `typing`). Re-run with the finder installed: `import mlx.core` raises `ImportError`, the text check holds, `config.py` loads, `BONSAI_MODEL_TYPE` is `prism_hadamard_qwen35`, `transformers` is not in `sys.modules`, exit status 0. So AC10 is used as worded (R-8). Only `import airllm.auto_model` in a child needs the `sys.modules` block of C-10 (E3).
- **C-12 `huggingface_hub.hf_hub_download`.** The signature is `(repo_id, filename, *, ..., token=None, ...)` in the venv (huggingface_hub 2.5.0; transformers 5.24.1). The `token` keyword exists.
- **C-13 Baseline.** `cd air_llm && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q -p no:cacheprovider tests/test_automodel.py tests/test_platform_guard.py tests/test_bonsai_model_init.py tests/test_bonsai_package_init.py tests/test_bonsai_config.py` gives `35 passed, 2 skipped` (re-run by the reviser at `1ad3b02`; the two skips are the real-pack tests `test_bonsai_model_init.py:98` and `test_bonsai_config.py:140`, which skip without `BONSAI_PACK_DIR`). `test_automodel.py` passes offline now (MXP-03 is done). The same command on a `/tmp` copy with steps 1 and 2 applied gives the same `35 passed, 2 skipped`.
- **C-14 Other units and plans on the same files.** Grep of the `Files` sections of `units/*.md`: `auto_model.py` is named by BMX-16 and MTC-05 only; `airllm/__init__.py` by MXP-05, BMX-16 and MTC-02 only. BMX-14 (done at `52bbf43`) changed `bonsai_mlx/model.py` and its own test, and no file of this plan. No other plan in `plans/` is `draft` or `planned`, and no `unit/*` branch exists.
- **C-15 Downstream units read.** BMX-18 (closure includes `tests/test_bonsai_automodel.py`; its demo calls `AutoModel.from_pretrained` on a local tiny pack). MTC-02 (both branches make one export call; keeps the Bonsai import line; its test checks the `airllm_llama_mlx` line stays in the darwin branch). MTC-05 (`backend` popped as the first statement of `from_pretrained`; a local-pack rule; a repo-id rule after the lookup; one sentence added to the gate text). BMX-17 (`source.py` and `test_bonsai_model_init.py` only). BMX-22 (README example, see OP-4). DAM-01 step 5 (`import airllm` on arm64 prints `AirLLMBonsaiMlx`).
- **C-16 `scripts/apple_silicon_check.py` lines 230 to 234.** The check on darwin tests only that `AirLLMBaseModel` is absent, and prints WARN when it is present. DAM-01 line 34 says the script's export check "may print WARN once BMX-16 adds a third export". That is not what the script tests (OP-2).
- **C-17 Error texts.** The compression error of BMX-13 is "the Bonsai pack is already 2-bit; compression is not supported" (`model.py` line 21); the test matches `compression`. The gate text is `auto_model.py` lines 70 to 72 and contains "is not supported on macOS yet".

- **C-18 `AutoTokenizer` calls `AutoConfig` (reviser, `/tmp` prototype of AC1).** The real Bonsai constructor runs `AutoTokenizer.from_pretrained(<tiny pack>)`, and transformers calls `transformers.AutoConfig.from_pretrained` from inside it (`_from_auto=True`). A fake set on `transformers.AutoConfig.from_pretrained` therefore records one call and its raise fails AC1, although `AutoModel` never calls it. `auto_model.py` binds its own name `AutoConfig` (line 2), and `get_architecture` (lines 44 and 47) reads that name. Patching `auto_model.AutoConfig` with a class whose `from_pretrained` records and raises leaves the tokenizer alone: with that patch the prototype AC1 passes and both records are empty (R-14). `huggingface_hub.hf_hub_download` is not called by the tokenizer for a local directory (record empty, with and without `HF_HUB_OFFLINE=1`).
- **C-19 Prototype (reviser).** In a `/tmp` copy with steps 1 and 2 applied, prototypes of AC1, AC2, AC5, AC6 (a), AC8 (i) and (iv), AC9, AC10 (finder, as worded) and E3 passed (`8 passed`). The copy was deleted.

### 2.2 Read from the docs, not run

- `docs/apple-silicon-limitations.md` B1 (line 239): "Route `prism_hadamard_qwen35` to the new class. Read the config before the architecture check." F2 (line 45) and F11 (line 54) name the same failure.
- `plans/DECISIONS.md` S1 (line 12), OP8 (line 29), "Hard blocker and DAM ordering" (line 57).
- V11 (`units/README.md` line 219): `AutoConfig.from_pretrained(<pack>)` raises `ValueError`. Probed earlier by the README author; not rerun here, which would need the network.

### 2.3 Assumed

- **A-1** A bare `raise` inside an `except` block re-raises the exception being handled, even after a call that catches and handles its own exception. This is standard Python behaviour. AC6 checks the identity of the object.
- **A-2** A real `hf_hub_download("<repo>", "config.json")` returns a path whose parent directory holds `config.json` (the standard cache layout). The tests patch the download, so Linux does not depend on it.
- **A-3** The darwin branch of `from_pretrained` runs on a Mac with arm64 Python and `mlx`. Not run here. The mocked test covers the branch's logic; DAM-01 step 5 covers the import.
- **A-4** `Path("org/name").is_dir()` is False in the working directory `air_llm/`. The tests use `org/name` as a repo id.
- **A-5** On a Mac, a failed lookup for a repo id fails quickly when offline. This matters only for the host run, not for the Linux tests, which patch the download.

## 3. Files to change

1. `air_llm/airllm/auto_model.py` (modified). Step 1: three imports, three helpers after `MLX_ARCHITECTURES`, and the body of `from_pretrained`.
2. `air_llm/airllm/__init__.py` (one line inserted). Step 2.
3. `air_llm/tests/test_bonsai_automodel.py` (new). Step 3.

Not changed: every other file, including `air_llm/airllm/airllm_llama_mlx.py`, the `bonsai_mlx/` package (BMX-13 and BMX-23 are done and their files are used as they are), `air_llm/tests/test_automodel.py`, `air_llm/tests/conftest.py`, `README.md`, `units/`, `modules/`, `docs/`. The plan file `plans/BMX-16.md` is this file, which the orchestrator commits.

## 4. Procedure

**Step 0. Check the starting state.**
- (a) `git status --short` prints nothing.
- (b) `grep -c 'check_macos_arch(' air_llm/airllm/__init__.py` prints `1` (MXP-05 is in).
- (c) `grep -c 'bonsai' air_llm/airllm/__init__.py` prints `0`, and `grep -c '_bonsai_class\|_is_bonsai_repo\|_is_local_bonsai_pack' air_llm/airllm/auto_model.py` prints `0`.
- (d) `grep -c 'class AirLLMBonsaiMlx' air_llm/airllm/bonsai_mlx/model.py` prints `1` (BMX-13 is in).
- (e) Run the baseline of C-13 and keep its output. Also run `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests` once and keep the counts for step 4.
- (f) If (a) to (d) differ, repeat the checks of C-2, C-3 and C-6 before writing.

**Step 1. Edit `air_llm/airllm/auto_model.py`.**

1. Imports. Add `from pathlib import Path` and `import huggingface_hub` after `import importlib`. Add `from .bonsai_mlx.config import is_bonsai_config, read_raw_config` after `from transformers import AutoConfig`. Keep the other lines as they are.
2. After the `MLX_ARCHITECTURES = {...}` line, add the three helpers below (before `class AutoModel`).
3. Replace the body of `from_pretrained` (today lines 63 to 79) with the code below. The two comment lines of the darwin branch and the gate `raise` are kept word for word. `get_architecture`, `get_module_class`, `ARCH_OVERRIDES`, `MLX_ARCHITECTURES` and the gate text are not touched.

```python
def _bonsai_class():
    try:
        from .bonsai_mlx.model import AirLLMBonsaiMlx
    except ImportError as exc:
        raise ImportError(
            "the Bonsai pack needs MLX; install mlx on Apple silicon or mlx[cpu] on Linux"
        ) from exc
    return AirLLMBonsaiMlx


def _is_local_bonsai_pack(path) -> bool:
    if not Path(path).is_dir() or not (Path(path) / "config.json").is_file():
        return False
    try:
        return is_bonsai_config(read_raw_config(path))
    except (OSError, ValueError):  # a JSON error is a ValueError; a read error is an OSError
        return False


def _is_bonsai_repo(repo_id, kwargs) -> bool:
    if Path(repo_id).is_dir():  # a local directory is never a repo id
        return False
    try:
        local = huggingface_hub.hf_hub_download(repo_id, "config.json", token=kwargs.get("hf_token"))
        return is_bonsai_config(read_raw_config(Path(local).parent))
    except Exception:  # the caller re-raises the original error
        return False
```

```python
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs):
        # The Bonsai pack is routed first, before any architecture lookup.
        if _is_local_bonsai_pack(pretrained_model_name_or_path):
            return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)

        if is_on_mac_os:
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
                    f"Llama-style models: {', '.join(sorted(MLX_ARCHITECTURES))}."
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
            return _bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)
        module = importlib.import_module(module)
        class_ = getattr(module, class_name)
        return class_(pretrained_model_name_or_path, *inputs, **kwargs)
```

The constructors are called after the `try` blocks, never inside them, and the `except` blocks only set a flag or re-raise (R-4). `_is_bonsai_repo` catches its own errors, so the bare `raise` re-raises the lookup's exception (A-1).

**Step 2. Edit `air_llm/airllm/__init__.py`.** Insert one line directly after `if is_on_mac_os:` (line 13), so that it is the first statement of the darwin block:

```python
    from .bonsai_mlx.model import AirLLMBonsaiMlx
```

Nothing else changes. The MXP-05 guard above line 6 and the two existing darwin imports stay as they are, and `else:` stays as it is (R-1, section 8).

**Step 3. Create `air_llm/tests/test_bonsai_automodel.py`** with the tests of section 5. Conventions:
- Absolute imports only: `import airllm.auto_model as auto_model` and `from airllm.auto_model import AutoModel` (C-9).
- `airllm.bonsai_mlx.model` is imported inside the tests that need it, not at module level.
- Fakes record their calls and do not raise. Each fake appends to a list, and the test asserts the list is empty when no call is expected. A raise inside a fake would be swallowed by the `except Exception` of the fallback and would hide the call (R-9).
- Stub classes and stub modules are installed with `monkeypatch`. A stub module is a `types.ModuleType` with the stub class as an attribute, put in `sys.modules` with `monkeypatch.setitem`, because `from_pretrained` calls `importlib.import_module(module)` (R-10).
- `AutoModel.get_architecture` and `AutoModel.get_module_class` are replaced with `monkeypatch.setattr(AutoModel, name, fake)`, since `from_pretrained` calls them through the class.
- `huggingface_hub.hf_hub_download` is replaced with `monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake)`. `fake(repo_id, filename, token=None, **kwargs)`.
- `AutoConfig.from_pretrained` is replaced as `auto_model` sees it: `monkeypatch.setattr(auto_model, "AutoConfig", RaisingAutoConfig)`, where `RaisingAutoConfig.from_pretrained` is a `staticmethod` that records and raises. Never patch `transformers.AutoConfig.from_pretrained`: the tokenizer of the real Bonsai constructor calls it (C-18, R-14).
- `auto_model.is_on_mac_os` is set with `monkeypatch.setattr(auto_model, "is_on_mac_os", True)`. `AirLLMLlamaMlx` is set with `monkeypatch.setattr(auto_model, "AirLLMLlamaMlx", stub, raising=False)`.
- Local packs are `tiny_pack_dir` (session fixture, read only) or a `tmp_path` directory. The tests never write into the repository.

**Step 4. Run the tests.**
- `T tests/test_bonsai_automodel.py` gives `14 passed` (11 criteria and three extra tests, section 5).
- Regression: `T tests/test_automodel.py tests/test_platform_guard.py tests/test_bonsai_model_init.py tests/test_bonsai_package_init.py tests/test_bonsai_config.py tests/test_bonsai_automodel.py` gives `49 passed, 2 skipped` (the baseline of C-13 is 35 passed and 2 skipped, plus 14; with `BONSAI_PACK_DIR` set, the 2 skips become passes).
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests` must show no failure beyond the step 0 counts.

**Step 5. Mutation checks, outside the repository.** Each one runs in a copy under `/tmp/bmx16-mut`, which is then deleted. Example for M-A:

```bash
VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"
rm -rf /tmp/bmx16-mut && mkdir -p /tmp/bmx16-mut && cp -r air_llm /tmp/bmx16-mut/
cd /tmp/bmx16-mut/air_llm && python3 - <<'EOF'
import pathlib
p = pathlib.Path("airllm/auto_model.py")
s = p.read_text(encoding="utf-8")
p.write_text(s.replace("if _is_local_bonsai_pack(pretrained_model_name_or_path):",
                       "if False:", 1), encoding="utf-8")
EOF
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_bonsai_automodel.py
rm -rf /tmp/bmx16-mut
```

- M-A: the local routing is disabled (`if False:`). Expected: `test_routes_tiny_pack` and `test_kwargs_are_passed` fail.
- M-B: `_is_bonsai_repo` is called before the lookup in the generic branch. Expected: `test_repo_id_that_resolves_makes_no_extra_call` fails.
- M-C: the constructor call of the generic branch is moved inside the `try`. Expected: `test_constructor_errors_are_not_caught` fails.
- M-D: the bare `raise` is replaced by `raise ValueError("other")`. Expected: `test_repo_id_fallback_reraises_original` fails, on the identity check.
- M-E: the darwin import line is deleted from `__init__.py`. Expected: `test_darwin_branch_exports_class` fails.

**Step 6. Check the tree.** `git status --short` must equal the step 0 output plus exactly these lines: ` M air_llm/airllm/auto_model.py`, ` M air_llm/airllm/__init__.py` and `?? air_llm/tests/test_bonsai_automodel.py`. `git diff -- air_llm/airllm/__init__.py` must show one `+` line and no `-` line. `git diff -- air_llm/airllm/auto_model.py` must show no change to `ARCH_OVERRIDES`, `MLX_ARCHITECTURES`, `get_architecture`, `get_module_class`, the gate's condition and text, or the two constructor calls' arguments.

**Step 7. Hand over.** The implementer does not commit or push. The orchestrator commits the three files.

## 5. One test for each acceptance criterion

All criteria are `linux-local`. The command is `T tests/test_bonsai_automodel.py::<name>` from `air_llm/`, in the venv of `units/README.md`.

| # | Test | Expected | Design |
|---|---|---|---|
| AC1 | `test_routes_tiny_pack` | `1 passed` | `AutoModel.from_pretrained(str(tiny_pack_dir))` returns an instance whose class name is `AirLLMBonsaiMlx`. `AutoConfig.from_pretrained` (as `auto_model.AutoConfig`, step 3, R-14) and `huggingface_hub.hf_hub_download` are replaced with fakes that record and then raise. Both records are empty. |
| AC2 | `test_kwargs_are_passed` | `1 passed` | `pytest.raises(ValueError, match="compression")` around `from_pretrained(str(tiny_pack_dir), compression="4bit")`. The error comes from the BMX-13 constructor (C-17). |
| AC3 | `test_other_local_models_keep_the_old_path` | `1 passed` | `tmp_path` holds `config.json` = `{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}`. `AutoModel.get_module_class` returns `(stub_module_name, "Stub")`. The result is a `Stub` built with the directory, and the `hf_hub_download` record is empty. |
| AC4 | `test_repo_id_that_resolves_makes_no_extra_call` | `1 passed` | `get_module_class` returns a stub. `from_pretrained("org/name")` returns a `Stub`. The download record is empty. |
| AC5 | `test_repo_id_fallback_routes_bonsai` | `1 passed` | `get_module_class` raises `ValueError("unrecognized")`. The download fake returns `tiny_pack_dir/"config.json"`. `airllm.bonsai_mlx.model.AirLLMBonsaiMlx` is replaced with a recording `Stub`. The stub is built with `("org/name",)`, and the download was called once with `("org/name", "config.json")` and `token=None`. |
| AC6 | `test_repo_id_fallback_reraises_original` | `1 passed` | `original = ValueError("unrecognized")` is what `get_module_class` raises. (a) The download fake raises `OSError`. `pytest.raises(ValueError)` gives `info.value is original`. (b) The download fake returns the path of `tmp_path / "config.json"`, which holds `{"model_type": "llama"}`. Same identity check. No `Stub` is built. |
| AC7 | `test_constructor_errors_are_not_caught` | `1 passed` | `get_module_class` returns a stub class whose `__init__` raises `RuntimeError`. The `RuntimeError` reaches the caller, and the download record is empty. |
| AC8 | `test_macos_branch` | `1 passed` | `is_on_mac_os` is True and the stub `AirLLMLlamaMlx` is bound with `raising=False`. `get_architecture` is replaced per sub-case. (i) `"Qwen3_5ForConditionalGeneration"`: `ValueError` whose text contains `not supported on macOS`. (ii) `"LlamaForCausalLM"`: the MLX stub is built with the repo id. (iii) the fake raises `ValueError("unrecognized")` and the download fake returns the tiny config: the Bonsai stub is built with the repo id. (iv) `from_pretrained(str(tiny_pack_dir))`: a real `AirLLMBonsaiMlx` (class name checked) and an empty `get_architecture` record. |
| AC9 | `test_missing_mlx_message` | `1 passed` | `monkeypatch.setitem(sys.modules, "airllm.bonsai_mlx.model", None)`. `from_pretrained(str(tiny_pack_dir))` raises `ImportError` matching `mlx\[cpu\]`. The `__cause__` is the original `ImportError` (R-7). |
| AC10 | `test_auto_model_imports_without_mlx` | `1 passed` | Subprocess with `cwd` at `air_llm/` and `sys.executable`. The child first inserts at `sys.meta_path[0]` a finder whose `find_spec` raises `ImportError` for `mlx` and every `mlx.*` name, and checks that `import mlx.core` now raises `ImportError` (R-8). It reads `airllm/auto_model.py` as text and asserts that no line starts with `from .bonsai_mlx.model`, `from airllm.bonsai_mlx.model` or `import airllm.bonsai_mlx.model`. It loads `airllm/bonsai_mlx/config.py` by file path with `importlib.util.spec_from_file_location` (registering the module in `sys.modules` before `exec_module`, as `tests/test_bonsai_config.py` line 125 does, for `@dataclass`), checks `BONSAI_MODEL_TYPE == "prism_hadamard_qwen35"` and prints `ok`. The child never imports `airllm` or `transformers` (C-11). The parent asserts exit status 0 and `ok`. |
| AC11 | `test_darwin_branch_exports_class` | `1 passed` | Reads `Path(auto_model.__file__).with_name("__init__.py")`. The exact line `    from .bonsai_mlx.model import AirLLMBonsaiMlx` (four spaces) occurs once, and its index lies between the exact lines `if is_on_mac_os:` and `else:`. |

Three extra tests, not criteria, for R-2, R-3 and R-8:

| # | Test | Expected | Design |
|---|---|---|---|
| E1 | `test_unreadable_local_config_is_not_a_bonsai_pack` | `1 passed` | `tmp_path` holds a `config.json` with the text `{not json`. `get_module_class` returns a stub. The stub is built, and the download record is empty. |
| E2 | `test_local_lookup_failure_never_downloads` | `1 passed` | `tmp_path` holds a non-Bonsai `config.json` (`llama`). `get_module_class` raises `original = ValueError("unrecognized")`. `from_pretrained(dir)` raises that same object (`is original`), and the download record is empty. |
| E3 | `test_auto_model_module_imports_without_mlx` | `1 passed` | Subprocess with `cwd` at `air_llm/` and `sys.executable`. The child sets `sys.modules["mlx"]`, `["mlx.core"]` and `["mlx.nn"]` to `None` (C-10), runs `import airllm.auto_model` and prints `ok`. The parent asserts exit status 0 and `ok`. A raising finder cannot be used here, because `airllm` imports `transformers` (C-11). |

The file `T tests/test_bonsai_automodel.py` gives `14 passed`.

## 6. Decisions taken by the planner

The unit leaves these open. Each is settled here by the simplest option that meets it.

- **R-1. Position of the darwin import line.** It is the first statement of the darwin block, directly after `if is_on_mac_os:`. The unit gives no position. With this position, the hunk is separated from MTC-02's hunks by unchanged lines in either merge order (section 8). AC11 checks only that the line is between the two anchors.
- **R-2. Local pack test.** A local pack is a directory that is a directory and holds a regular file `config.json`. `read_raw_config` runs inside `try`; `OSError` (read) and `ValueError` (JSON, `UnicodeDecodeError`) mean "not a Bonsai pack". Any other error is raised. E1 covers the JSON case.
- **R-3. Repo-id fallback never runs for a local directory.** `_is_bonsai_repo` returns False first when `Path(repo_id).is_dir()`. Without that check, a failing non-Bonsai local directory with a relative name (valid repo-id syntax, such as `pack`) would make a network request. E2 covers it.
- **R-4. The constructor is outside every `except`.** The `except` blocks set a flag or re-raise. The Bonsai class and the Llama class are then built outside the handler, so their errors are not chained to the lookup error (no `__context__`) and are not swallowed. The re-raise is a bare `raise`, so the caller gets the original object.
- **R-5. Exception types.** The lookup and the download catch `Exception`. `KeyboardInterrupt` and `SystemExit` pass through.
- **R-6. Parsing the download.** The file is parsed with `read_raw_config(Path(local).parent)`, so there is one config reader and no second `json.load`. This relies on A-2.
- **R-7. The MLX error.** `_bonsai_class()` raises `ImportError` with the unit's sentence and `from exc`, so the original import error stays as `__cause__`. The sentence is the unit's; the test matches `mlx\[cpu\]`.
- **R-8. The AC10 mechanism.** AC10 uses the raising `sys.meta_path` finder it names. Its child does only what the criterion lists (text check of `auto_model.py`, `config.py` loaded by file path) and imports neither `airllm` nor `transformers`, so the finder works there (C-11, re-run). The import of `airllm.auto_model` itself without MLX is checked by E3 with `sys.modules` entries set to `None` (C-10), because `transformers` calls `find_spec("mlx")` and a raising finder breaks it. No criterion text changes.
- **R-9. Fakes record and do not raise.** See step 3. A raise in a fake inside the fallback would be caught by `except Exception` and would turn into a plain re-raise, so the test could pass for the wrong reason.
- **R-10. Stub modules.** `get_module_class` returns a module name; `from_pretrained` imports it. The tests register `types.ModuleType` objects in `sys.modules` with `monkeypatch.setitem`.
- **R-11. Absolute imports.** The new file uses `airllm.` names only (C-9).
- **R-12. Three extra tests (E1, E2, E3).** They cover R-2, R-3 and R-8. They add no criterion and change no criterion.
- **R-13. Anchors for MTC-05.** The local-pack check is the first statement of `from_pretrained`. The `if is_on_mac_os:` line is kept as it is. The fallback sets a flag and the constructor is called after the `try`. MTC-05 can insert above or inside these points (section 8).
- **R-14. Where AC1 patches `AutoConfig`.** On `auto_model.AutoConfig`, the name `get_architecture` reads, not on `transformers.AutoConfig`. The real Bonsai constructor's tokenizer calls `transformers.AutoConfig.from_pretrained` (C-18); that call is not made by `AutoModel`, and AC1's "neither is called" is about `AutoModel`'s lookups. A mutation that disables the local routing still fails AC1: the lookup then calls the patched `auto_model.AutoConfig`, which raises.

## 7. Review parts

One part; the change is small.

- **Part 1: routing, `__init__` line and tests.** Steps 0 to 7. Tests AC1 to AC11 and E1, E2, E3. The reviewer checks: the `auto_model.py` diff touches only the imports, the three helpers and the body of `from_pretrained`; the constructors are not inside a `try`; each `except` re-raises with a bare `raise` or sets the flag; the `__init__.py` diff is one added line; the five mutations of step 5 fail as stated.

## 8. Agreement with the other units

The order of the two shared files is fixed by `blocked_by`: `airllm/__init__.py` goes MXP-05, then BMX-16, then MTC-02; `auto_model.py` goes BMX-16, then MTC-05.

**`air_llm/airllm/__init__.py` (MXP-05, BMX-16, MTC-02).**
- MXP-05 (done): the guard at lines 4 to 6. BMX-16 is 7 or more unchanged lines away from it.
- BMX-16 (this plan): one line after `if is_on_mac_os:` (R-1). AC11 checks its position.
- MTC-02 (`units/MTC-02-export-torch-classes-on-macos.md`): both branches call `export_torch_classes(globals(), __name__)`. Its Scope says the darwin branch "keeps its MLX imports (and the Bonsai import of BMX-16) and then makes the same call". So its final darwin block is: the `if`, the Bonsai import, the Llama import, the AutoModel import, then the call; then `else:` and its call.
- Final content, in the enforced order: guard, then the darwin block as above, then `else:` and the call. Reverse order, which `blocked_by` excludes: the BMX-16 hunk is after line 13 and the MTC-02 hunk is after line 15. Two unchanged lines separate them, so git merges both without conflict, and the final text is the same.
- Checks that hold in both orders: MTC-02's `test_both_branches_call_the_export` (one call between the anchors, one after `else:`, and the `airllm_llama_mlx` line still in the darwin block); this unit's AC11; MXP-05's `test_init_calls_guard` (one `check_macos_arch(` line, one `from .airllm_llama_mlx import` line, the call first). The BMX-16 line contains neither of MXP-05's search strings.

**`air_llm/airllm/auto_model.py` (BMX-16, MTC-05).**
- MTC-05 (`units/MTC-05-automodel-torch-backend.md`) adds `backend = kwargs.pop("backend", None)` as the first statement of `from_pretrained`, above the local-pack check. It adds a `backend="torch"` rule inside the local-pack branch and a repo-id rule after the lookup. It makes the macOS gate skip for `backend="torch"`, and adds one sentence to the gate text.
- BMX-16 keeps each anchor MTC-05 needs: the local-pack check is the first statement of `from_pretrained` (R-13); `if is_on_mac_os:` is unchanged; the fallback sets a flag and the `if bonsai:` branch that calls `_bonsai_class()` stands before the constructor; the gate condition and text are unchanged (D13).
- The reverse order is excluded by `blocked_by`. Both units edit the same function, so a text merge would conflict in that order. The order is therefore required, not optional.
- MTC-05's test `test_bonsai_repo_id_and_backend` expects the lookup to run before the `backend` check. The BMX-16 fallback runs the lookup first, so that holds.
- The constructor must never see `backend`. BMX-16 passes `**kwargs` to the Bonsai constructor unchanged, and that constructor does not accept `backend` (`plans/BMX-13.md` C-15). So MTC-05 has to pop the keyword first, and BMX-16 does not need to know about it.

**Other units.**
- **BMX-17** (`source.py`, `test_bonsai_source.py`, one assertion in `test_bonsai_model_init.py`): no shared file. A Bonsai repo id reaches the class only after BMX-17 (C-7). BMX-16's tests use stubs for repo ids, so they pass without BMX-17 (OP-4).
- **BMX-18** (demo gate): the demo calls `AutoModel.from_pretrained` on a local tiny pack, which is AC1's path. BMX-18's closure lists `tests/test_bonsai_automodel.py`, so the file name is fixed.
- **BMX-14** (`bonsai_mlx/model.py` and its own test): no shared file.
- **BMX-22** (README): its example uses a repo id through `AutoModel.from_pretrained` (unit lines 21 and 22). It is blocked by BMX-18 and MXP-08, not by BMX-17 (OP-4).
- **BMX-13** (done): the constructor signature and the `compression` error are the ones AC2 and the fallback use (C-6, C-17).
- **MXP-05** (done): line numbers of `__init__.py` are the ones in C-3.
- **DAM-01 step 5** (macOS host): `import airllm` on arm64 must print `AirLLMBonsaiMlx` (D7). DAM-01 line 34's WARN expectation is not supported by the script (OP-2).
- **MTC-03, LMX-06, MTC-08, MTC-09**: no file in common with BMX-16 (C-14).

## 9. Open points

- **OP-1 (orchestrator, `units/README.md` and `units/BMX-16-automodel-routing.md`).** Stale line numbers. The README row for `air_llm/airllm/__init__.py` says "(lines 8 to 10)", and the unit's Scope says the same. The current lines are 13 to 15 (C-3). This plan changes no other file, so it does not edit them. The `auto_model.py` line numbers in the unit are correct (C-2).
- **OP-2 (orchestrator, `units/DAM-01-apple-host-and-suite.md` line 34).** DAM-01 says `scripts/apple_silicon_check.py` "may print WARN once BMX-16 adds a third export". The script's export check (lines 230 to 234) tests only that `AirLLMBaseModel` is absent on darwin (C-16). BMX-16 does not add that name, so BMX-16 causes no WARN. MTC-02, which exports `AirLLMBaseModel` on darwin, would. This is for DAM-01's and MTC-02's planners.
- **OP-3 (closed by the revision).** The draft treated AC10's raising finder as unusable. It breaks only a child that imports `transformers`; AC10's child does not (C-11, re-run). AC10 now uses the finder as worded, and the `import airllm.auto_model` check moved to E3 (R-8). No criterion text changes and no decision is needed.
- **OP-4 (BMX-17 and BMX-22 planners, orchestrator).** A Bonsai repo id reaches `AirLLMBonsaiMlx`, and `resolve_pack_dir` rejects it, until BMX-17 is merged (C-7). BMX-22's README example uses a repo id, and BMX-22 does not list BMX-17 as a blocker. Either BMX-22 gets BMX-17 as a blocker, or its example uses a local path. Not decided here.
- **OP-5 (behaviour, S1).** For every repo id whose lookup fails, one `hf_hub_download` of `config.json` is attempted before the original error is re-raised. This is the accepted cost of S1. A future transformers that recognizes `prism_hadamard_qwen35` would make the lookup succeed and the generic path would win for repo ids; local packs would still route to Bonsai. Not a problem with the current transformers (V11).
- **OP-6 (host check).** The darwin branch and its import run only on a Mac (A-3). The mocked tests cover the logic of the macOS branch. DAM-01 step 5 covers the real import.
- **OP-7 (decisions file).** R-1, R-3, R-8 and R-14 are planner choices that `plans/DECISIONS.md` does not record. The orchestrator may add them there. None changes a criterion.

## 10. Summary of checked and assumed

- **Checked by reading:** `auto_model.py` (C-2), `__init__.py` after MXP-05 (C-3), `bonsai_mlx/config.py`, `__init__.py`, `model.py`, `source.py` (C-4 to C-7), the test conftest rule (C-8), the test files' imports (C-9), the downstream units MTC-02, MTC-05, BMX-17, BMX-18, BMX-22 and the shared-file grep (C-14, C-15), `scripts/apple_silicon_check.py` (C-16), and the docs rows (2.2).
- **Checked by running, in the venv, outside the repository:** module identity of the two import trees (C-9, probe P-a); the `sys.modules` block of MLX (C-10, probe P-b); the raising finder, which breaks `transformers` but not AC10's child (C-11, probe P-c, re-run by the reviser); the signature of `hf_hub_download` (C-12); the baseline of 35 passed and 2 skipped offline (C-13); the tokenizer's own `AutoConfig` call (C-18); prototypes of the main tests (C-19). `git status --short` stayed empty.
- **Assumed, not run:** A-1 (bare `raise` semantics), A-2 (cache layout of a real download), A-3 (the darwin branch on a Mac), A-4 (the working directory has no `org/name` folder), A-5 (offline failure speed on a Mac).
