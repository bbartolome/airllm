---
id: BMX-13
title: "AirLLMBonsaiMlx constructor: local pack, config, key index, tokenizer, argument checks"
unit: units/BMX-13-model-class-constructor.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: e282a56
status: draft
---

# BMX-13 — Plan: Model class constructor

This plan implements `units/BMX-13-model-class-constructor.md`. It creates exactly three new files: `air_llm/airllm/bonsai_mlx/source.py` (`resolve_pack_dir`), `air_llm/airllm/bonsai_mlx/model.py` (the `AirLLMBonsaiMlx.__init__` of interface I8, and nothing else) and `air_llm/tests/test_bonsai_model_init.py` (the eight criteria, nine test functions). No other file changes. `air_llm/airllm/bonsai_mlx/__init__.py` already maps both names (`"resolve_pack_dir": "source"` and `"AirLLMBonsaiMlx": "model"`, BMX-23), so BMX-13 adds no export.

Seven findings come first. None changes the unit text. Section 7 settles each one and the open points.

1. **The unit's `test_missing_files` cannot stay as written.** Its second case passes `"no/such-repo"` and expects the text `not a local pack directory`. BMX-17 replaces that branch with a Hub download, so after BMX-17 the same call reaches the network. The plan makes the test patch `huggingface_hub.snapshot_download` with an offline stub and match `no/such-repo`, which holds before and after BMX-17. The literal text is dropped (O-1). This also makes BMX-17's listed edit to this test unnecessary.
2. **The constructor passes `hf_token` to `resolve_pack_dir`.** The unit's step 4 leaves the call open. BMX-17 needs the token for the download, so the call is fixed now (D7). BMX-17 then needs no edit to `model.py`.
3. **`resolve_pack_dir` returns `Path(arg)` without `resolve()`.** Criterion 1 compares `model_local_path` with `Path(tiny_pack_dir)`. A resolved path can differ from it on a Mac where `/var` is a link to `/private/var` (D6).
4. **The class is a near copy of the Llama signature, with three default changes.** Names and order match `AirLLMLlamaMlx.__init__` (lines 233 to 236). Only `device`, `max_seq_len` and `prefetching` take other defaults (`None`, `None`, `False`). The probe P-4 shows the names are equal. Criterion 7 compares names only, so later changes to Llama defaults (LMX-06) do not affect it.
5. **Two accepted arguments have no effect.** `profiling_mode` and `max_seq_len` are stored and not used (O-2). The limit on positions is `config.max_position_embeddings` (OP10, BMX-14).
6. **The two argument errors run before any file access.** Compression and `delete_original` are checked first, so `AirLLMBonsaiMlx("no/such-dir", compression="4bit")` raises `ValueError`, not `FileNotFoundError`. Criterion 4 asserts this (D5).
7. **A citation in the unit is wider than needed.** Its Why cites `airllm_llama_mlx.py` lines 247 to 259. The code that matters is lines 247 (split), 249 (compression), 254 to 256 (`AutoConfig`). The cite is accepted as it stands (C-13).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Signature of I8: `model_local_path_or_repo_id, device=None, dtype=None, max_seq_len=None, layer_shards_saving_path=None, profiling_mode=False, compression=None, hf_token=None, prefetching=False, test_nonlayered=False, show_memory_util=False, delete_original=False`. Same names and order as `AirLLMLlamaMlx.__init__`. | Unit Decisions bullet 1; `air_llm/airllm/airllm_llama_mlx.py` lines 233 to 236; I8 | CHECKED (C-9, P-4) |
| D2 | `compression is not None` raises `ValueError` ("the Bonsai pack is already 2-bit; compression is not supported"). It runs before any file is read. | Unit Scope 1 and Decisions bullet 2; P14 (`docs/apple-silicon-limitations.md` row P14, line 260); LMX-06 applies the same rule to the Llama class | Unit text; CHECKED (doc row) |
| D3 | `delete_original` True raises `ValueError` ("the pack is read in place and is never deleted"). It is not ignored and not honoured. | Unit Scope 2 and Decisions bullet 2. The Llama path differs: it raises `FileNotFoundError` on a plain file (`docs/apple-silicon-review.md` row, line 37, `utils.py` lines 533 to 538). The Bonsai class has no file to delete, so the difference is kept (O-3) | Unit text |
| D4 | One `UserWarning` for each of `device` (not None), `dtype` (not None), `layer_shards_saving_path` (not None), `prefetching` (True) and `test_nonlayered` (True). The message starts with `AirLLMBonsaiMlx ignores <name>`. | Unit Scope 3 (lists five arguments; the criterion names four, and the test covers the fifth too). LMX-06 Decision L8 uses the same policy for `device` and `dtype` | Unit text; message form is this plan's (O-5) |
| D5 | Order of the constructor: (1) compression, (2) `delete_original`, (3) warnings, (4) `resolve_pack_dir`, (5) `load_bonsai_config`, (6) `BonsaiWeights.open`, (7) tokenizer, (8) store the other attributes. Steps 1 and 2 touch no file. | Unit Scope 1 to 6. The order itself is this plan's, so that criterion 4 can prove that no file is read first | Plan choice (finding 6) |
| D6 | `resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path`. An existing directory is returned as `Path(arg)`, without `resolve()`. It must contain `config.json` and then `model.safetensors`; a missing one raises `FileNotFoundError` naming it. Any other argument raises `FileNotFoundError("not a local pack directory: <arg>")`. | Unit Scope (source.py); criterion 1 | Unit text; the no-resolve choice is this plan's (finding 3) |
| D7 | The constructor calls `resolve_pack_dir(model_local_path_or_repo_id, hf_token=hf_token)`. BMX-13 accepts `hf_token` and does not use it in `resolve_pack_dir`. | BMX-17 scope (the token goes to `snapshot_download`) | Plan choice (finding 2, O-6) |
| D8 | `self.weights = BonsaiWeights.open(self.model_local_path, self.config)`. The header is read with `safe_open(..., framework="numpy").keys()`. No tensor is read, so `BonsaiWeights._read_tensor` is never called. | I4; `air_llm/airllm/bonsai_mlx/loader.py` lines 35 to 41 (`open`) and line 43 (`_read_tensor`, instance method, BMX-04 D1) | CHECKED (C-6) |
| D9 | `self.config = load_bonsai_config(self.model_local_path)`. No `AutoConfig`. | I2; `air_llm/airllm/bonsai_mlx/config.py` lines 15 to 25; V11 (`AutoConfig` raises on the pack); F11 | CHECKED (C-6, P-1) |
| D10 | `self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_local_path), token=hf_token)`. No `trust_remote_code`. The Llama class passes `trust_remote_code=True` (`airllm_llama_mlx.py` lines 285 and 287). | Unit Decisions bullet 4; V11 | CHECKED (P-2, P-3) |
| D11 | Stored attributes: `hf_token`, `show_memory_util` (read by BMX-14), `profiling_mode`, `max_seq_len`. `generation_defaults` is not set here (BMX-15 sets it). | Unit Scope 6; I8; BMX-14 Scope; BMX-15 Scope | Unit text; no-effect choice for two attributes (O-2) |
| D12 | A plain Python class, not an `nn.Module`. It holds no tensor and no module. The constructor reads no tensor and writes no file. | Unit Decisions bullets 5 and 6; OP5; BMX-14 criterion 5 (no module survives a call) | Unit text |
| D13 | `source.py` imports only `pathlib`. It imports neither `mlx` nor `huggingface_hub` at module level. `model.py` imports `transformers.AutoTokenizer` and the absolute names `airllm.bonsai_mlx.config`, `airllm.bonsai_mlx.loader` and `airllm.bonsai_mlx.source`, in the style `loader.py` uses. It imports no `torch`, `airllm.utils` or `airllm_llama_mlx`. | Unit Decisions bullet 7; module "Package layout" (`source.py` and `model.py` rows); `loader.py` line 9 | Unit text |
| D14 | OP5: no split, no `find_or_create_local_splitted_path`, no persister, nothing written into the pack directory. | OP5 (`plans/DECISIONS.md`); module "Cross-cutting decisions", first bullet; F12 and F13 (`docs/apple-silicon-limitations.md` rows, lines 55 and 56) | CHECKED (C-4, C-11) |
| D15 | OP8: on Linux the class is reached as `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`. This plan does not edit `air_llm/airllm/__init__.py`; the darwin export is BMX-16's. | OP8 (`plans/DECISIONS.md`); BMX-16 Scope | CHECKED (C-3) |
| D16 | OP1, OP7 and OP10 are not implemented here. BMX-13 does not read `generation_config.json`, so the rule that the pack's `do_sample` is never a default cannot be broken in this unit. | OP1, OP7, OP10 (`plans/DECISIONS.md`); BMX-15 | Plan |
| D17 | The tests are `linux-local`: no network, no write into the repository, no torch import in the file. Criterion 8 uses `real_pack_dir()` and skips when it returns `None`. | `units/README.md` "Test environments"; module "Testing principles" | Unit text |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** Unit read in full. `blocked_by` is `[BMX-01, BMX-04]`. The closure is `MXP-01`, `BMX-23`, `BMX-02` and `BMX-03`, all with `status: done` (`plans/BMX-01.md` to `plans/BMX-04.md`, `plans/BMX-23.md`). BMX-13 is therefore available. `parallel_with` is `[BMX-11, BMX-24, LMX-05]`, and each of the three lists BMX-13 back (`units/BMX-11-decoder-layer-and-cache.md` line 9, `units/BMX-24-package-exports-resolve.md` line 9, `units/LMX-05-generate-input-handling.md` line 9).
- **C-2** Module `modules/bonsai-mlx.md` read in full: the Ordering, Dependency graph, Parallelism, Package layout, interfaces I1 to I8, the cross-cutting decisions and the testing principles.
- **C-3** `units/README.md` read in full. The wave table puts BMX-13 in wave 4 with BMX-11, BMX-24 and LMX-05. The "Files that more than one unit changes" table has three rows for this unit: `model.py` (BMX-13, BMX-14, BMX-15), `source.py` (BMX-13, BMX-17) and `test_bonsai_model_init.py` (BMX-13, BMX-17). The critical-path diagram gives BMX-16 "also needs BMX-13".
- **C-4** `plans/DECISIONS.md` read in full. It changed on disk while this plan was written: a review entry for BMX-10 was added (`d4ba6c38`), and no entry concerns BMX-13. The entries used here are OP1, OP5, OP7, OP8, OP10, S1, the "Shared file" entry for `__init__.py`, the "Hard blocker" entry, and the BMX-23 and BMX-24 split entry.
- **C-5** Downstream units read in full: `units/BMX-14-streaming-forward.md`, `units/BMX-15-generate-eos-stop.md`, `units/BMX-16-automodel-routing.md`, `units/BMX-17-hub-repo-source.md`. Read by grep: BMX-18 (`model.tokenizer`, `generate`, `generate_ids`), BMX-19 and BMX-20 (`AirLLMBonsaiMlx(tiny_pack_dir)`), BMX-22 (`model.tokenizer.apply_chat_template`), BMX-24 (its one test), BMX-11 (file list), LMX-05 and LMX-06 (file lists and constructor criteria), MTC-04 and MTC-05.
- **C-6** Code, read directly. `air_llm/airllm/bonsai_mlx/loader.py`: `BonsaiWeights.__init__(self, path, index)`; `open(cls, pack_dir, config)` uses `safe_open(..., framework="numpy")` and `keys()` only; `_read_tensor(self, handle, full_key)` is an instance method; `load(component)`. `config.py`: `read_raw_config`, `is_bonsai_config`, `load_bonsai_config` (lines 15 to 25). `keymap.py`: `BonsaiKeyIndex.__init__` sets `self.components`, `self.ignored`. `__init__.py`: `_EXPORTS` has `"resolve_pack_dir": "source"` and `"AirLLMBonsaiMlx": "model"`; `__getattr__` imports the submodule on access.
- **C-7** `air_llm/tests/conftest.py` read in full. `tiny_pack_dir` is session-scoped and built with `seed=0`. On darwin without MLX, `modules_to_ignore` drops any `test_*.py` with a top-level `airllm` import, so the new test file (which imports `airllm`) is ignored there and runs on Linux.
- **C-8** `air_llm/tests/bonsai_fixtures.py` read at the cited lines: `build_tiny_pack(dst, *, seed=0, num_hidden_layers=8, with_tokenizer=True, ...)`; `generation_config.json` has `eos_token_id` `[248046, 248044]` (line 153); `tokenizer_config.json` has `"eos_token": "<|im_end|>"` (line 172); `real_pack_dir()` returns `None` when the directory is absent (lines 208 to 212). Other tests import the helper with `from .bonsai_fixtures import real_pack_dir` (`tests/test_bonsai_loader.py` line 13); this plan uses the same form.
- **C-9** `air_llm/airllm/airllm_llama_mlx.py` (grep and read): `__init__` at line 233 to 236 with defaults `device="cuda:0"`, `max_seq_len=512`, `prefetching=True`; `find_or_create_local_splitted_path` at line 247; `compression=compression` at line 249; `AutoConfig.from_pretrained` at lines 254 and 256; `get_tokenizer` at lines 283 to 287 with `trust_remote_code=True`.
- **C-10** The real pack, read without touching its weights. `ls` of `.models/Ternary-Bonsai-2.5-27B-mlx-2bit`: `model.safetensors` is 8.6 GB and was not opened by any class. `config.json`: `model_type` `prism_hadamard_qwen35`, no top-level `architectures`, `text_config.eos_token_id` 248044, `text_config.max_position_embeddings` 262144. `generation_config.json`: `do_sample` true, `eos_token_id` `[248046, 248044]`. `tokenizer_config.json`: `"eos_token": "<|im_end|>"`, `"pad_token": "<|endoftext|>"`.
- **C-11** Docs read at the cited rows: `docs/apple-silicon-limitations.md` F2 (line 45), F11 (line 54), F12 (line 55), F13 (line 56), B1, B14, B15 (lines 239 to 241), N8, N9, N10, B9, B11, B16 (lines 227 to 232), P14 (line 260); `docs/apple-silicon-review.md` section 5 (line 51 onward) and the `delete_original` row (line 37).
- **C-12** Other plans. `plans/BMX-10.md` is `status: planned` (front matter, read) and is not merged: `air_llm/airllm/bonsai_mlx/gdn.py` does not exist in the tree. Its files are `gdn.py` and `test_bonsai_gdn.py` only (its section 3), so it shares no file with BMX-13. `plans/BMX-04.md` decision D1 confirms the instance method `_read_tensor(self, handle, full_key)`. `plans/BMX-09.md` is the structure example.
- **C-13** The unit's Why cites `airllm_llama_mlx.py` lines 247 to 259. Lines 247, 249, 254 to 256 are the lines the Why names. Lines 257 to 259 are `get_model_args_from_config`, which the Bonsai class does not have. Cosmetic; no change.
- **C-14** LMX-06 (read, `units/LMX-06-constructor-checks-cleanup.md`): `device` default becomes `None`, and a non-None `device` or `dtype` gives one `UserWarning` each. Its constructor criteria do not add a parameter.
- **C-15** MTC-04 names the Bonsai class (BMX-13) as out of scope for compression. MTC-05 pops `backend` before the Bonsai routing, so the Bonsai constructor never receives it.
- **C-16** Git: `HEAD` is `e282a56`. `git status --short` was empty before and after the planner's probes. The probe scratch directory was removed.

**Probes (run by the planner, not by the implementer).** All used `/Users/bbartolome/.venvs/airllm-bonsai/bin/python -I -B` (mlx 0.32.5, transformers 5.24.1) with the repository on `sys.path` and a scratch directory under `/tmp`. Nothing was written into the repository.

- **P-1** Tiny pack (`build_tiny_pack`, seed 0): `load_bonsai_config` gives `num_hidden_layers` 8; `BonsaiWeights.open` gives `len(index.components)` 11, first `embed`, last `lm_head`.
- **P-2** Tiny pack tokenizer: `AutoTokenizer.from_pretrained(path, token=None)` gives `eos_token_id` 248046. The name, size and mtime listing of the directory is identical before and after the load.
- **P-3** Real pack, header only (the 8-byte length and the JSON header, read with `struct`; no `safe_open`): 2390 keys, 333 under `vision_tower.` (ignored), and `BonsaiKeyIndex.from_keys(keys, 64)` gives 67 components. `load_bonsai_config` gives `num_hidden_layers` 64 and `eos_token_id` 248044. `AutoTokenizer.from_pretrained` gives `eos_token_id` 248046, `convert_tokens_to_ids("<|im_end|>")` 248046, `convert_tokens_to_ids("<|endoftext|>")` 248044, in 0.57 s.
- **P-4** `airllm.airllm_llama_mlx` imports on Linux. `inspect.signature(AirLLMLlamaMlx.__init__).parameters` is `[self, model_local_path_or_repo_id, device, dtype, max_seq_len, layer_shards_saving_path, profiling_mode, compression, hf_token, prefetching, test_nonlayered, show_memory_util, delete_original]`, the same as I8. Defaults: `device` `"cuda:0"`, `max_seq_len` 512, `prefetching` True, the rest as D1.
- **P-5** Loading the tokenizer prints a transformers log line: "You are using a model of type `prism_hadamard_qwen35` to instantiate a model of type ``...". It is a log record, not an error and not a `warnings` warning (O-7).

### 2.2 Assumed (not run)

- **A-1** The whole constructor writes nothing (P-2 covers the tokenizer load only; `BonsaiWeights.open` only reads the header). Criterion 3 decides.
- **A-2** The constructor on the real pack takes under 30 s. P-3 gives the tokenizer and the header; the full constructor and `BonsaiWeights.open` on the real pack were not run, so that the 8.6 GB file was not opened.
- **A-3** `warnings.warn(..., UserWarning, stacklevel=2)` inside the constructor is captured by `warnings.catch_warnings(record=True)` with `simplefilter("always")`. Standard behaviour.
- **A-4** `huggingface_hub.snapshot_download` is looked up as an attribute of the module when `resolve_pack_dir` calls it, so `monkeypatch.setattr(huggingface_hub, "snapshot_download", ...)` takes effect. BMX-17 must keep this form (section 6).
- **A-5** With `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` the test run makes no network call.

## 3. Files to change

Exactly three new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/source.py` (new). Section 4, step 1.
2. `air_llm/airllm/bonsai_mlx/model.py` (new). Section 4, step 2. Only the import block and `AirLLMBonsaiMlx.__init__`.
3. `air_llm/tests/test_bonsai_model_init.py` (new). Section 4, step 3.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it and already maps both names), `air_llm/airllm/bonsai_mlx/config.py`, `loader.py` and `keymap.py` (BMX-01, BMX-04 and BMX-03 own them), `air_llm/airllm/auto_model.py` and `air_llm/airllm/__init__.py` (BMX-16 and MTC-05 own them), `air_llm/airllm/airllm_llama_mlx.py` (LMX units own it), `air_llm/tests/conftest.py` and `air_llm/tests/bonsai_fixtures.py` (BMX-02 owns them; BMX-14 may change the seed of `conftest.py`), and everything in `units/`, `modules/`, `docs/` and `plans/`, except this plan, which the orchestrator commits.

## 4. Procedure

The implementer works in the tree of `unit/BMX-13`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Every test run sets `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` (the check command of `units/README.md`). Record passed, failed and skipped counts. The step-5 run must show the same counts plus the nine new passes.

**Step 1. `air_llm/airllm/bonsai_mlx/source.py`.** Imports: `from pathlib import Path`, and nothing else. One function:

```python
def resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path:
    path = Path(model_local_path_or_repo_id)
    if not path.is_dir():
        raise FileNotFoundError(f"not a local pack directory: {model_local_path_or_repo_id}")
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{name} not found in {path}")
    return path  # Path(arg), not resolved: D6
```

`hf_token` is accepted and not used in this unit (D7). Do not add a list of six pack files here; BMX-17 owns that list.

**Step 2. `air_llm/airllm/bonsai_mlx/model.py`.** Imports, in this order: `import warnings`, `from transformers import AutoTokenizer`, `from airllm.bonsai_mlx.config import load_bonsai_config`, `from airllm.bonsai_mlx.loader import BonsaiWeights`, `from airllm.bonsai_mlx.source import resolve_pack_dir`. The class has only `__init__`; `make_cache`, `forward`, `generate_ids` and `generate` come later (BMX-14, BMX-15). The body follows D4, D5 and D7 to D12:

```python
class AirLLMBonsaiMlx:
    def __init__(self, model_local_path_or_repo_id, device=None, dtype=None, max_seq_len=None,
                 layer_shards_saving_path=None, profiling_mode=False, compression=None,
                 hf_token=None, prefetching=False, test_nonlayered=False, show_memory_util=False,
                 delete_original=False):
        if compression is not None:
            raise ValueError("the Bonsai pack is already 2-bit; compression is not supported")
        if delete_original:
            raise ValueError("the pack is read in place and is never deleted")
        ignored = {"device": device is not None, "dtype": dtype is not None,
                   "layer_shards_saving_path": layer_shards_saving_path is not None,
                   "prefetching": bool(prefetching), "test_nonlayered": bool(test_nonlayered)}
        for name, is_ignored in ignored.items():
            if is_ignored:
                warnings.warn(f"AirLLMBonsaiMlx ignores {name}: the argument has no effect here",
                              UserWarning, stacklevel=2)
        self.hf_token = hf_token
        self.show_memory_util = show_memory_util
        self.profiling_mode = profiling_mode
        self.max_seq_len = max_seq_len
        self.model_local_path = resolve_pack_dir(model_local_path_or_repo_id, hf_token=hf_token)
        self.config = load_bonsai_config(self.model_local_path)
        self.weights = BonsaiWeights.open(self.model_local_path, self.config)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_local_path), token=hf_token)
```

Note for the implementer: on a Mac without MLX, importing `airllm.bonsai_mlx.model` raises `ImportError` through `loader.py`. That is expected; BMX-16 catches it.

**Step 3. `air_llm/tests/test_bonsai_model_init.py`.** Imports: `inspect`, `shutil`, `time`, `warnings`, `pathlib.Path`, `pytest`, `from airllm.bonsai_mlx.loader import BonsaiWeights`, `from airllm.bonsai_mlx.model import AirLLMBonsaiMlx`, `from airllm.bonsai_mlx.source import resolve_pack_dir`, and `from .bonsai_fixtures import real_pack_dir`. The nine test functions are in section 5. Each test writes only under `tmp_path` or uses the read-only `tiny_pack_dir`. A shared offline stub for criterion 6:

```python
def _offline_stub(*args, **kwargs):  # the Hub is never reached in this unit's tests
    raise FileNotFoundError("offline stub: no/such-repo")
```

**Step 4. Run the new file.** `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests/test_bonsai_model_init.py`. Expected: nine passed, zero skipped. The real-pack test runs because `.models/Ternary-Bonsai-2.5-27B-mlx-2bit` exists on the planning host. A skip in `test_signature_matches_llama_class` counts as a failure of criterion 7 (O-4).

**Step 5. Full suite.** `T tests -rs`. The counts equal the step-0 baseline plus nine passed. Any new failure outside this unit's three files stops the unit.

**Step 6. Tree and import checks.** `git status --short` shows exactly `?? air_llm/airllm/bonsai_mlx/model.py`, `?? air_llm/airllm/bonsai_mlx/source.py` and `?? air_llm/tests/test_bonsai_model_init.py`. `grep -n "import torch\|airllm.utils\|airllm_llama_mlx\|mlx_vlm\|huggingface" air_llm/airllm/bonsai_mlx/model.py air_llm/airllm/bonsai_mlx/source.py` prints nothing. The check is for the names in the import lines; a docstring that names them is not a failure, but none is planned.

## 5. One test for each acceptance criterion

The check command is T of `units/README.md`, with `-rs` and the offline variables of section 4.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_model_init.py::test_init_on_tiny_pack` | `1 passed`. `AirLLMBonsaiMlx(tiny_pack_dir)`: `config.num_hidden_layers == 8`; `len(weights.index.components) == 11`; `tokenizer.eos_token_id == 248046`; `model_local_path == Path(tiny_pack_dir)` | new |
| AC2 | `linux-local` | `T tests/test_bonsai_model_init.py::test_init_reads_no_tensor` | `1 passed`. `monkeypatch.setattr(BonsaiWeights, "_read_tensor", counting)` where `counting` appends the key and calls the original; the list is empty after construction | new |
| AC3 | `linux-local` | `T tests/test_bonsai_model_init.py::test_init_writes_nothing` | `1 passed`. `shutil.copytree(tiny_pack_dir, tmp_path / "pack")`; the sorted list of `(relative path, st_size, st_mtime_ns)` over `rglob("*")` files is equal before and after construction | new |
| AC4 | `linux-local` | `T tests/test_bonsai_model_init.py::test_compression_raises` and `::test_delete_original_raises` | `2 passed`. `ValueError` for `compression="4bit"` and for `delete_original=True`. Each also runs with the path `"no/such-dir"`, to show that the error comes before any file access (D5) | new |
| AC5 | `linux-local` | `T tests/test_bonsai_model_init.py::test_ignored_arguments_warn` | `1 passed`. Under `catch_warnings(record=True)` with `simplefilter("always")`: construction with `device="cuda:0"`, `dtype="float16"`, `layer_shards_saving_path="/x"`, `prefetching=True`, `test_nonlayered=True` on `tiny_pack_dir`. For each of the five names, exactly one `UserWarning` message starts with `AirLLMBonsaiMlx ignores <name>`. A second construction with no arguments gives none | new |
| AC6 | `linux-local` | `T tests/test_bonsai_model_init.py::test_missing_files` | `1 passed`. `huggingface_hub.snapshot_download` patched with `_offline_stub`. `resolve_pack_dir` of a directory with only `config.json` raises `FileNotFoundError` matching `model.safetensors`. `resolve_pack_dir("no/such-repo")` raises `FileNotFoundError` matching `no/such-repo` (O-1) | new |
| AC7 | `linux-local` | `T tests/test_bonsai_model_init.py::test_signature_matches_llama_class` | `1 passed`, not skipped. `llama = pytest.importorskip("airllm.airllm_llama_mlx").AirLLMLlamaMlx`; `list(inspect.signature(AirLLMBonsaiMlx.__init__).parameters) == list(inspect.signature(llama.__init__).parameters)` | new |
| AC8 | `linux-local (pack)` | `T tests/test_bonsai_model_init.py::test_init_on_real_pack` | `1 passed` on the planning host; skipped when `real_pack_dir()` is `None`. Construction takes under 30 s (`time.perf_counter()`); `len(weights.index.components) == 67`; `tokenizer.convert_tokens_to_ids("<|im_end|>") == 248046` | new |

Nine test functions: AC4 names two, the others one each.

## 6. Agreement with the downstream units and the shared files

**6.1 Shared files.** Each file below is changed by BMX-13 and by a later unit. The order is fixed by `blocked_by`, so the two units never merge in the other order. For each pair the check is that the BMX-13 tests pass whether or not the later change is in the tree.

- **`air_llm/airllm/bonsai_mlx/model.py`: BMX-13, then BMX-14, then BMX-15 (a chain; BMX-14 is blocked by BMX-13, BMX-15 by BMX-14).** BMX-14 adds `make_cache` and `forward` after `__init__`, and BMX-15 adds `generation_defaults` as the last statement of `__init__` and the generation methods. BMX-14 and BMX-15 add their imports below BMX-13's import block. None of their changes alters an assertion of AC1 to AC8. BMX-13 sets no `generation_defaults`, so BMX-15's line is the only one that sets it.
- **`air_llm/airllm/bonsai_mlx/source.py`: BMX-13, then BMX-17 (a chain).** BMX-17 replaces the `not a local pack directory` raise with the `snapshot_download` call and adds its own file list and an import inside the function. The signature `resolve_pack_dir(model_local_path_or_repo_id, hf_token=None)` stays. AC6 passes with the raise (before BMX-17) and with the stub (after BMX-17). AC6 patches the module attribute `huggingface_hub.snapshot_download`, so BMX-17 must call it as `huggingface_hub.snapshot_download(...)` at call time, not through a name imported at module level (A-4).
- **`air_llm/tests/test_bonsai_model_init.py`: BMX-13, then BMX-17 (a chain).** The unit's Files list says BMX-17 changes one assertion of `test_missing_files`. With the stub of this plan, the assertion needs no change, so BMX-17's listed edit is not needed (O-1). If BMX-17 is implemented as written, its edit must still leave AC6 passing with the offline stub in place.

**6.2 Downstream consumers.**

- **BMX-14** (blocked by BMX-06, BMX-11, BMX-13). Uses `self.config`, `self.weights.load(...)` with `strict=True`, `self.show_memory_util` (set in D11) and the `model.py` file. BMX-14's criterion "no module survives" needs that BMX-13 stores no `nn.Module`; D12 ensures that.
- **BMX-15** (blocked by BMX-12, BMX-14). Adds `self.generation_defaults = load_generation_defaults(self.model_local_path, self.config.eos_token_id)`. The two inputs are set in D8 to D11; this plan sets no other attribute that BMX-15 reads.
- **BMX-16** (blocked by BMX-13 and MXP-05). Calls `_bonsai_class()(path, *inputs, **kwargs)` for a local pack and for a repo id that falls back. The constructor takes every keyword AutoModel passes, and raises `ValueError` for `compression="4bit"` (its `test_kwargs_are_passed`, D2). It does not accept `backend`; MTC-05 pops it first (C-15). `airllm.bonsai_mlx.model` imports on Linux (the BMX-16 tests decide).
- **BMX-17** (blocked by BMX-13). Its `test_class_accepts_repo_id` constructs `AirLLMBonsaiMlx("prism-ml/...")`. The constructor already passes `hf_token` to `resolve_pack_dir` (D7), so BMX-17 changes no line of `model.py`.
- **BMX-18** (demo gate). Uses `AutoModel`, `model.tokenizer`, `model.generate` and `model.generate_ids`. The tokenizer attribute (D10) is the one it needs.
- **BMX-19 and BMX-20.** Construct `AirLLMBonsaiMlx(tiny_pack_dir)`. The positional path and the defaults of D1 are what they use.
- **BMX-22** (README). Shows `model.tokenizer.apply_chat_template(...)`. Same attribute.

**6.3 Parallel units (no shared file).**

- **BMX-11** creates `block.py`, `cache.py` and `test_bonsai_block.py`. BMX-13 imports neither file, so both merge orders are safe.
- **BMX-24** appends one test to `air_llm/tests/test_bonsai_package_init.py`. Its test imports each submodule whose file exists and compares each name of `_EXPORTS` by identity. `AirLLMBonsaiMlx` and `resolve_pack_dir` are module-level objects of `model.py` and `source.py` (D1, D6), so the identity holds after BMX-13 merges. Before BMX-13 merges, those two names are skipped. Both merge orders pass.
- **LMX-05** changes `airllm_llama_mlx.py` and two Llama test files. AC7 compares parameter names only, so no change in LMX-05 affects it. **LMX-06** (later) changes the default of `device` to `None` and adds warnings for `device` and `dtype` (C-14). That matches D1 and D4. Its names are unchanged, so AC7 still passes.
- **MTC-04 and MTC-05** change `airllm_base.py` and `auto_model.py`. No file in common with BMX-13.
- **BMX-10** (`plans/BMX-10.md`, `status: planned`, code approved in `plans/DECISIONS.md`) changes `gdn.py` and `test_bonsai_gdn.py` only (C-12). It shares no file with BMX-13, and no unit of BMX-10's closure changes `model.py`.

**6.4 Units that change the files of BMX-13 and need no edit here.** `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it; it already maps `resolve_pack_dir` and `AirLLMBonsaiMlx`). `air_llm/tests/conftest.py` (BMX-14 may change the seed, which the constructor does not use).

## 7. Review parts

One part: three small new files. The reviewer checks that only the three files of section 3 changed; that the constructor order (D5) matches the test of AC4; that AC5 counts exactly one warning for each of the five names; that AC6 patches `huggingface_hub.snapshot_download`; that AC7 shows `passed` and not `skipped`; and that `model.py` and `source.py` import no `torch`, `airllm.utils` or `airllm_llama_mlx`, and no `mlx` at module level in `source.py`.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **O-1. `test_missing_files` uses a Hub stub and matches `no/such-repo`.** The unit's text expects `not a local pack directory`. After BMX-17 that text is gone, and the call would use the network. Choice: the stub, and `match="no/such-repo"`, which both branches produce. Consequence: BMX-17's listed edit of this test is not needed. The orchestrator should pass this to the BMX-17 planner or implementer; this plan does not edit BMX-17's unit.
- **O-2. `profiling_mode` and `max_seq_len` are stored, not used.** Reason: no criterion uses them, and keeping the Llama signature means keeping the parameters. The limit on positions is `config.max_position_embeddings` (OP10, BMX-14).
- **O-3. `delete_original` raises `ValueError`, not `FileNotFoundError`.** The Llama path raises `FileNotFoundError` on a plain file (review row, line 37). The Bonsai class has no file to delete, so an explicit `ValueError` is clearer. Reason: the unit's Decisions bullet 2.
- **O-4. `importorskip` in AC7.** The criterion names it, so it is kept. The implementer runs with `-rs`; a skip is reported as a failure of AC7, not as a pass. The planner ran the same import and it succeeded on Linux (P-4).
- **O-5. The warning text.** `AirLLMBonsaiMlx ignores <name>: ...` is fixed here so that AC5 can count one message per name. Reason: transformers can emit its own `UserWarning`s, so a count on the bare argument name could be wrong.
- **O-6. `hf_token` is accepted and unused in `resolve_pack_dir` until BMX-17.** Reason: BMX-17 then needs no change to `model.py`.
- **O-7. The transformers log line (P-5).** It is printed when the tokenizer is loaded, is not an error, and is not counted by any test. No change.
- **O-8. The real-pack constructor was not run by the planner.** AC8 is the first run of `BonsaiWeights.open` on the real pack. The planner read only the header JSON with `struct` and loaded only the tokenizer, to keep the 8.6 GB file unopened. The 67 components come from the same key list that `open` reads (P-3).

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit, the module, the README tables, the decisions (C-1 to C-4); the downstream units and the parallel units (C-5, C-14, C-15); the code of `loader.py`, `config.py`, `keymap.py`, `__init__.py`, `conftest.py`, `bonsai_fixtures.py` and the Llama constructor (C-6 to C-9); the real pack's configuration and tokenizer files (C-10); the docs rows (C-11); the other plans (C-12); and the probes P-1 to P-5, which cover the tiny pack, the real pack's header and tokenizer, and the Llama signature.

Assumed, not run: that the full constructor writes nothing (A-1); its time on the real pack (A-2); the warning capture (A-3); the attribute lookup for the Hub stub (A-4); and the offline run (A-5). Each of these is decided by a criterion test in section 5.
