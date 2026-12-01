---
id: BMX-17
title: "Hub repo id source: download only the six pack files"
unit: units/BMX-17-hub-repo-source.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: 012f8be
status: planned
---

# BMX-17 — Plan: Hub repo id source

This plan implements `units/BMX-17-hub-repo-source.md`. It changes one branch of `air_llm/airllm/bonsai_mlx/source.py` (the "not a local pack directory" raise becomes a `snapshot_download` call for the six pack files), creates `air_llm/tests/test_bonsai_source.py` (the five new criteria), and changes one case of `test_missing_files` in `air_llm/tests/test_bonsai_model_init.py`. No other file changes. `model.py` does not change: the constructor already passes `hf_token` (BMX-13 D7).

Planning started at `706c3e2`. HEAD is now `012f8be`: BMX-16 was merged in between (`545e65a`, docs `012f8be`). None of the files this plan reads or changes differs between the two commits (C-12), so every fact below holds at `012f8be`.

Revision: after the draft (`6bb0585`), `29b5cd4` recorded BMX-15's code approval (one line in `plans/DECISIONS.md`), and `8d4fb2b` added BMX-17 to BMX-22's `blocked_by` and BMX-22 to this unit's `unblocks` (O-1). No code file and no criterion of this unit changed.

Eight findings come first. None changes the unit text.

1. **The unit's `utils.py` line cites are stale.** The unit's Why cites lines 859 to 911, 869 to 871 and 876 to 887. At HEAD the function `find_or_create_local_splitted_path` starts at line 854 and the repo-id download is at lines 891 to 907. `utils.py` last changed in LMX-07 (`534703b`). This plan cites current lines only (C-17).
2. **`test_missing_files` would reach the Hub.** Its second case calls `resolve_pack_dir("no/such-repo")`. After this change that call reaches `snapshot_download`, which contacts the Hub for `no/such-repo` unless it is patched. The asserted message would then no longer match. The second case therefore gets a patched download that records the call (D13).
3. **The six files are enough.** Of the real pack's 24 files (names only, nothing opened), the six patterns select exactly the six root files. No file under `mtp/` or `runtime/` matches (C-8, C-9). The tokenizer loads from three of the six files alone (C-10). The list is the unit's and is not changed.
4. **The patch must reach the module attribute.** `resolve_pack_dir` imports `huggingface_hub` inside the function and calls `huggingface_hub.snapshot_download` through the module, so that `monkeypatch.setattr(huggingface_hub, "snapshot_download", ...)` takes effect (D3).
5. **Argument errors still come first.** Compression and `delete_original` raise before `resolve_pack_dir` (BMX-13 D5), so `AirLLMBonsaiMlx("no/such-dir", compression="4bit")` makes no Hub call.
6. **BMX-16 is merged and makes no Hub call here.** Its tests stub `AirLLMBonsaiMlx` for every repo id and never reach `resolve_pack_dir` (C-13). Its plan's OP-4 asked what a repo id does before this unit merges: the class rejects it. This unit makes it work.
7. **BMX-22 needs this unit as a blocker.** Its unit (line 21) says a user can "pass the repo id to `AutoModel.from_pretrained`". That holds only after this unit merges: until then `auto_model.py` lines 104 to 111 route a Bonsai repo id to the class, and `source.py` line 7 rejects it. BMX-22's closure (BMX-18, BMX-15, BMX-16, BMX-13, ..., MXP-08) did not contain BMX-17. Done in `8d4fb2b` (O-1): BMX-22 is blocked by BMX-17, and this unit's `unblocks` lists BMX-22. This plan changes no BMX-22 file.
8. **BMX-15's plan describes this unit incompletely.** Its lines 69 and 233 say BMX-17 "changes `source.py` and one test file". It also changes `test_bonsai_model_init.py` (O-6). BMX-15 changes neither file, so there is no conflict.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | `PACK_FILES`, a module-level constant of `source.py`, holds the six names in this order: `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`. | Unit Scope 1; I1 (the files the class reads); BMX-12 and BMX-15 read `generation_config.json` from the same directory | Unit text; CHECKED (C-7, C-8, C-10) |
| D2 | The Hub call is `huggingface_hub.snapshot_download(str(arg), token=hf_token, allow_patterns=PACK_FILES)`. Exactly these two keyword arguments: no `ignore_patterns`, `local_dir` or `revision`. The argument is passed as a `str`. | Unit Scope 1. The keyword set and the `str` are this plan's choice, so that AC1 can compare the call by equality. `repo_id: str` in the hub 2.5.0 signature (C-8) | Unit text; plan choice (O-8, O-9) |
| D3 | `import huggingface_hub` is inside `resolve_pack_dir`. Module level keeps only `from pathlib import Path`, so `source.py` imports with neither `mlx` nor `huggingface_hub`. | Unit Decisions bullet 2; BMX-13 D13; module "Package layout" | Unit text |
| D4 | An existing directory is never sent to the Hub. The two file checks run on whichever directory results, the local one or the snapshot. The messages keep BMX-13's form: `f"{name} not found in {path}"`. | Unit Decisions bullet 3 and Scope 2; BMX-13 D6 | Unit text |
| D5 | Any argument that is not an existing directory goes to the Hub, including an existing regular file. | Unit Scope 1 ("when the argument is not an existing directory"), read literally | Plan choice, simplest reading (O-2) |
| D6 | Errors from huggingface_hub (unknown repo, gated repo, offline without a cache) propagate unchanged. No `try` block. | The unit names no mapping; the simplest option | Plan choice (O-3) |
| D7 | Return value is `Path(<str returned by the call>)`, not resolved, as for a local directory. | BMX-13 D6 | Consistent with BMX-13 |
| D8 | The signature is unchanged: `resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path`. `hf_token` is now used. | BMX-13 D6 and D7; I8 | Unit text |
| D9 | `model.py` does not change. `self.model_local_path` becomes the snapshot directory, and `load_bonsai_config`, `BonsaiWeights.open` and `AutoTokenizer.from_pretrained` read it as a local path. | BMX-13 plan D7, O-6 and section 6.2 (BMX-17 row) | CHECKED (C-5) |
| D10 | Argument errors stay first: compression and `delete_original` raise before `resolve_pack_dir`. | BMX-13 D2, D3 and D5 | Unchanged code: `model.py` lines 20 to 23 |
| D11 | No test uses the network. Every `snapshot_download` call made by a test is patched. The test runs set `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, so an unpatched call fails instead of reaching the Hub. | `units/README.md` "Test environments" and "Testing principles" (no test may use the network); unit Out of scope | Unit text; the environment variables are a plan choice (A-4) |
| D12 | No test downloads anything beyond the patched call. No new test reads the real pack. | Unit Out of scope ("a real download in a test") | Unit text |
| D13 | `test_missing_files`, second case: the function takes a `monkeypatch` argument; `snapshot_download` is replaced by a recorder that returns an empty directory under `tmp_path`; the assertion is `FileNotFoundError` matching `config.json`; the recorder shows one call with `"no/such-repo"`. The first case is unchanged. | Unit Decisions bullet 4 and criterion 5; BMX-13 O-1 | Plan choice (finding 2, O-7) |
| D14 | `air_llm/airllm/bonsai_mlx/__init__.py` does not change, and `PACK_FILES` is not exported. | BMX-23 owns `__init__.py`; its lazy map lists `resolve_pack_dir` only (`__init__.py` line 45) | CHECKED (C-5) |
| D15 | OP5: no split and no persister. The download writes into the Hub cache, not into the pack directory, so `test_init_writes_nothing` (which uses a local copy) is unaffected. | OP5 (`plans/DECISIONS.md` line 17); module "Cross-cutting decisions" | Unit text |
| D16 | S1 is not implemented here. BMX-16 calls this class for a repo id only after its `AutoConfig` lookup has failed. | S1 (`plans/DECISIONS.md` line 12); BMX-16 | Not applicable here (C-13) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** The unit read in full (44 lines). `blocked_by` is `[BMX-13]`, and BMX-13 is `status: done` (merged in `9973517`). `parallel_with` is `[BMX-14, BMX-16, LMX-06]`; each of the three lists BMX-17 back (`units/BMX-14-streaming-forward.md` line 9, `units/BMX-16-automodel-routing.md` line 9, `units/LMX-06-constructor-checks-cleanup.md` line 9). `unblocks` was `[DAM-01]`, which matches `units/DAM-01-apple-host-and-suite.md` line 8; since `8d4fb2b` it is `[BMX-22, DAM-01]`, the exact inverse (BMX-22 line 8 now lists BMX-17).
- **C-2** The unit's history (`git log -- units/BMX-17-hub-repo-source.md`): `e725026` created it; `0dc4a50` changed `unblocks` from `[]` to `[DAM-01]`; `a2a4339` changed the LMX label in `parallel_with` from LMX-05 to LMX-06. No change of scope is recorded.
- **C-3** `modules/bonsai-mlx.md` read: I1 (the files the class reads), I8, "Cross-cutting decisions", "Testing principles", and the "Package layout" row for `source.py` (BMX-13, BMX-17).
- **C-4** `units/README.md` read: wave 5 (BMX-14, BMX-16, BMX-17, LMX-06); the "Files that more than one unit changes" rows for `source.py` and `test_bonsai_model_init.py` (both BMX-13, then BMX-17); the `phase:generation` row (line 127), which closes when BMX-17 has merged; A8 (line 241); S1 (line 264).
- **C-5** Code at `012f8be`, read directly. `source.py` has 11 lines; the branch is lines 6 and 7. `model.py` lines 20 to 23 are the two argument errors, lines 35 to 38 resolve the path, load the config, open the weights and load the tokenizer. `test_bonsai_model_init.py` has 105 lines, nine test functions, and `test_missing_files` at lines 82 to 89. `loader.py` lines 34 to 41 (`open`) read the header only.
- **C-6** Callers of `resolve_pack_dir` (grep over `air_llm`, `scripts`, `docs`, `units`, `modules`, `plans`): `model.py` line 35, and the tests `test_bonsai_model_init.py` (lines 11, 87, 89) and `test_bonsai_package_init.py` line 28. No other caller.
- **C-7** The real pack's listing (`find`, names only; `model.safetensors` was not opened): 24 files. The root holds the six files of D1, plus `hadamard.json`, `files.json`, `preprocessor_config.json`, `video_preprocessor_config.json`, `quickstart.py`, `README.md`, `LICENSE`, `NOTICE.txt` and `.gitattributes`. Nested: `mtp/head-manifest.json`, `mtp/mtp-v2-head.safetensors`, and six `runtime/` files. The pack's own README gives the repo id `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` (its line 26).
- **C-8** Probe P-a: the venv Python `/Users/bbartolome/.venvs/airllm-bonsai/bin/python` (3.12.3, Linux aarch64, huggingface_hub 2.5.0, transformers 5.24.1), run with `-I -B` and the offline variables. `filter_repo_objects(names, allow_patterns=<D1 list>)` over the 24 names of C-7 keeps exactly the six root files. No nested name has a basename in the list. The hub 2.5.0 signature is `snapshot_download(repo_id: str, *, ..., token, ..., allow_patterns, ignore_patterns, ...) -> str`.
- **C-9** Code path, huggingface_hub 2.5.0 `huggingface_hub/_snapshot_download.py` lines 405 to 425: the files fetched are `filter_repo_objects(items=tree_entries.keys(), allow_patterns=..., ignore_patterns=...)`. So `allow_patterns` decides the download. This checks A8 for hub 2.5.0.
- **C-10** Probe P-b: a new temp directory holding copies of the real pack's `tokenizer.json`, `tokenizer_config.json` and `chat_template.jinja` (no weights), loaded with `AutoTokenizer.from_pretrained` offline. The results: `eos_token_id` 248046, `<|im_end|>` 248046, `<|endoftext|>` 248044; `apply_chat_template` returns shape `(1, 53)` and a template is present. So the tokenizer needs only three of the six files.
- **C-11** `air_llm/setup.py` line 36 lists `huggingface-hub` with no version pin.
- **C-12** Git: HEAD is `012f8be` on `feat/bonsai-mlx`. Between `706c3e2` and HEAD: `056b92a` (BMX-15 plan revised), `b3774b7` (BMX-16 review recorded), `545e65a` (BMX-16 merged), `012f8be` (BMX-16 done). `git diff 706c3e2 HEAD` is empty for `source.py`, `model.py`, `test_bonsai_model_init.py`, `__init__.py`, `utils.py`, the BMX-17 unit file, the BMX-22 unit and `modules/bonsai-mlx.md`. `plans/DECISIONS.md` gained one review line for BMX-16. `git status --short` was empty at the start and at the end of the planning.
- **C-13** BMX-16 code and tests. `auto_model.py` lines 37 to 98 route a repo id to the class only after the `AutoConfig` or architecture lookup has failed. `tests/test_bonsai_automodel.py` uses `AirLLMBonsaiMlx` stubs for every repo id, patches `hf_hub_download`, and uses the real class only with the tiny pack's local path (line 47). No BMX-16 test reaches `resolve_pack_dir` or `snapshot_download`.
- **C-14** `units/BMX-22-readme-bonsai.md`: `blocked_by` (line 8) was `[BMX-18, MXP-08]` and is `[BMX-18, BMX-17, MXP-08]` since `8d4fb2b`; the repo id appears in "How to get it" (line 21) and the README's "The repo id" bullet (line 35). Its criteria are greps and a `py_compile` of the example.
- **C-15** `units/DAM-01-apple-host-and-suite.md` line 8: `blocked_by` includes BMX-17. Its step 3 runs the whole suite, and its scope uses local paths only.
- **C-16** `plans/BMX-15.md` (draft) lines 69 and 233 describe BMX-17 as changing "source.py and one test file". `plans/BMX-16.md` line 296 lists `source.py`, `test_bonsai_source.py` and one assertion in `test_bonsai_model_init.py`, which agrees with this plan. `plans/BMX-14.md` line 212 agrees.
- **C-17** `utils.py` at HEAD: `find_or_create_local_splitted_path` starts at line 854; the "Try using ... as a HF repo" print is at line 891; the repo-id `snapshot_download` calls are at lines 896 and 905 to 907. The unit's cites (859 to 911; 869 to 871; 876 to 887) do not hold that code. `docs/apple-silicon-limitations.md` lines 82 and 130 cite `utils.py` lines 876 to 878, which are stale in the same way.
- **C-18** `plans/DECISIONS.md` (91 lines at HEAD): no entry names BMX-17. Used: OP1 (line 25), OP5 (line 17), OP8 (line 29), S1 (line 12), the "Shared file" entry (line 55) and the "Hard blocker" entry (line 57).
- **C-19** `air_llm/tests/conftest.py`: `tiny_pack_dir` is session-scoped and read-only. On darwin without MLX, `modules_to_ignore` drops test files that import `airllm` at top level; the new file does, as the existing `test_bonsai_model_init.py` does. No file named `test_bonsai_source.py` exists yet.

**Probes.** P-a and P-b were run by the planner with the venv Python (`-I -B`, offline variables). The scripts and the copied files were in new directories under `/tmp`, outside the repository, and were removed after the run. Nothing was written into the repository.

### 2.2 Assumed (not run)

- **A-1** A8 holds for hub 2.5.0 (C-8, C-9). Other versions are not checked, and `setup.py` does not pin the version (C-11).
- **A-2** A real `snapshot_download` returns a directory whose `config.json` and `model.safetensors` are links into the Hub blob store, so `Path.is_file()` and `safe_open` follow them. This is the standard huggingface_hub layout; not run, because there is no network.
- **A-3** The Hub repository `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` has the file list of the local `.models` copy (C-7). Not fetched.
- **A-4** With `HF_HUB_OFFLINE=1` and the patched download, the test run makes no network call, and an unpatched call fails loudly. The run decides this.
- **A-5** No new test is slow. The 8.6 GB `model.safetensors` is not opened by any new test; the only real-pack test is the existing `test_init_on_real_pack`.

## 3. Files to change

Exactly three files.

1. `air_llm/airllm/bonsai_mlx/source.py` (modify). Step 4 of section 4.
2. `air_llm/tests/test_bonsai_source.py` (new). Step 2 of section 4.
3. `air_llm/tests/test_bonsai_model_init.py` (modify): one new import line, a `monkeypatch` argument on `test_missing_files`, and its second case (lines 88 and 89). Step 3 of section 4.

Not changed: `model.py` (D9); `__init__.py` (BMX-23, D14); `loader.py`, `config.py`, `keymap.py`; `utils.py`; `auto_model.py` (BMX-16, merged); `conftest.py` and `bonsai_fixtures.py`; everything under `units/`, `modules/` and `docs/`; `plans/` except this plan, which the orchestrator commits.

## 4. Procedure

The implementer works in the tree of `unit/BMX-17`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Every test run is made from `air_llm/`, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`.

**Step 0. Baseline.** `T tests -rs` (the check command of `units/README.md`). Record passed, failed and skipped. The step-6 run must show the same failed and skipped counts, with five more passed.

**Step 1. Tests first.** Write `test_bonsai_source.py` (step 2) and the new `test_missing_files` (step 3) before the source change.

**Step 2. `air_llm/tests/test_bonsai_source.py` (new).**

```python
from pathlib import Path

import huggingface_hub
import pytest

from airllm.bonsai_mlx.model import AirLLMBonsaiMlx
from airllm.bonsai_mlx.source import resolve_pack_dir

REPO = "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"
SIX = ["config.json", "generation_config.json", "model.safetensors",
       "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def _recorder(monkeypatch, returns):
    calls = []

    def fake(repo_id, **kwargs):
        calls.append((repo_id, kwargs))
        return str(returns)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    return calls


def _no_hub(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("snapshot_download must not be called")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fail)


def test_repo_id_downloads_only_pack_files(tiny_pack_dir, monkeypatch):
    calls = _recorder(monkeypatch, tiny_pack_dir)
    assert resolve_pack_dir(REPO, hf_token="t") == Path(tiny_pack_dir)
    assert calls == [(REPO, {"token": "t", "allow_patterns": SIX})]


def test_local_directory_never_calls_the_hub(tiny_pack_dir, monkeypatch):
    _no_hub(monkeypatch)
    assert resolve_pack_dir(tiny_pack_dir) == Path(tiny_pack_dir)


def test_incomplete_local_directory_is_not_a_repo_id(tmp_path, monkeypatch):
    _no_hub(monkeypatch)
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_pack_dir(tmp_path)


def test_incomplete_download_raises(tmp_path, monkeypatch):
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_text("{}")
    calls = _recorder(monkeypatch, partial)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        resolve_pack_dir(REPO)
    assert len(calls) == 1


def test_class_accepts_repo_id(tiny_pack_dir, monkeypatch):
    calls = _recorder(monkeypatch, tiny_pack_dir)
    model = AirLLMBonsaiMlx(REPO)
    assert model.config.num_hidden_layers == 8
    assert len(calls) == 1
```

**Step 3. `air_llm/tests/test_bonsai_model_init.py` (modify).** Add `import huggingface_hub` after `import pytest`. Replace `test_missing_files` (lines 82 to 89) by:

```python
def test_missing_files(tmp_path, monkeypatch):
    only_config = tmp_path / "pack"
    only_config.mkdir()
    (only_config / "config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        resolve_pack_dir(only_config)
    empty = tmp_path / "hub_copy"
    empty.mkdir()
    calls = []

    def fake(repo_id, **kwargs):
        calls.append(repo_id)
        return str(empty)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    with pytest.raises(FileNotFoundError, match="config.json"):
        resolve_pack_dir("no/such-repo")
    assert calls == ["no/such-repo"]
```

**Step 4. Red run.** `T tests/test_bonsai_source.py tests/test_bonsai_model_init.py -rs`, before the source change. Expected: 4 failed (`test_repo_id_downloads_only_pack_files`, `test_incomplete_download_raises`, `test_class_accepts_repo_id`, `test_missing_files`) and 10 passed (`test_local_directory_never_calls_the_hub`, `test_incomplete_local_directory_is_not_a_repo_id`, and the eight other functions of `test_bonsai_model_init.py`). Without the real pack, `test_init_on_real_pack` is skipped instead: 4 failed, 9 passed, 1 skipped. Two tests pass before the change because they guard behaviour that already exists.

**Step 5. `air_llm/airllm/bonsai_mlx/source.py` (modify).** The whole file becomes:

```python
from pathlib import Path

PACK_FILES = ["config.json", "generation_config.json", "model.safetensors",
              "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]


def resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path:
    path = Path(model_local_path_or_repo_id)
    if not path.is_dir():
        import huggingface_hub  # inside the function: source.py imports without it (BMX-13 D13)

        path = Path(huggingface_hub.snapshot_download(str(model_local_path_or_repo_id),
                                                      token=hf_token, allow_patterns=PACK_FILES))
    for name in ("config.json", "model.safetensors"):
        if not (path / name).is_file():
            raise FileNotFoundError(f"{name} not found in {path}")
    return path  # Path(arg) or the snapshot path, not resolved (BMX-13 D6)
```

**Step 6. Green run and full suite.** `T tests/test_bonsai_source.py tests/test_bonsai_model_init.py -rs`: expected 14 passed, 0 failed, 0 skipped (the real-pack test runs when `.models/Ternary-Bonsai-2.5-27B-mlx-2bit` is present, as on the planning host; without it, 13 passed and 1 skipped). Then `T tests -rs`: the counts equal the step-0 counts plus five passed, and no failure appears outside the three files of section 3. Any such failure stops the unit.

**Step 7. Tree and import checks.** `git status --short` shows exactly ` M air_llm/airllm/bonsai_mlx/source.py`, ` M air_llm/tests/test_bonsai_model_init.py` and `?? air_llm/tests/test_bonsai_source.py`. `grep -n "^import\|^from" air_llm/airllm/bonsai_mlx/source.py` prints only `from pathlib import Path`. `grep -n "snapshot_download" air_llm/airllm/bonsai_mlx/source.py` prints one line, inside the function.

## 5. One test for each acceptance criterion

The check command is T of `units/README.md`, with `-rs` and the offline variables of section 4. Each test runs in `linux-local`.

| AC | Test | Before step 5 (red run, step 4) | After step 5 | New or changed |
|---|---|---|---|---|
| 1 | `T tests/test_bonsai_source.py::test_repo_id_downloads_only_pack_files` | fails | passes. One recorded call, `(REPO, {"token": "t", "allow_patterns": SIX})`; returns `Path(tiny_pack_dir)` | new |
| 2 | `T tests/test_bonsai_source.py::test_local_directory_never_calls_the_hub` | passes | passes; the patched download would fail the test if called | new |
| 3 | `T tests/test_bonsai_source.py::test_incomplete_local_directory_is_not_a_repo_id` | passes | passes; `FileNotFoundError` naming `config.json`; no download | new |
| 4 | `T tests/test_bonsai_source.py::test_incomplete_download_raises` | fails | passes; `FileNotFoundError` naming `model.safetensors`; one call | new |
| 5 | `T tests/test_bonsai_source.py::test_class_accepts_repo_id` | fails | passes; `config.num_hidden_layers == 8`; one call | new |
| 6 | `T tests/test_bonsai_model_init.py` (nine functions) | `test_missing_files` fails, the other eight pass (seven and one skipped without the pack) | 9 passed, 0 skipped on a host with the pack; 8 passed, 1 skipped without it | changed (one case, D13) |

The six rows follow the unit's six criteria in order. Criterion 6 is the whole model-init file, and the only change in it is the second case of `test_missing_files`.

## 6. Agreement with the downstream units and the shared files

**6.1 Shared files.** Both changed files also belong to BMX-13, which is merged. The order is fixed by `blocked_by` (BMX-17 waits for BMX-13), so the two never merge in the other order.

- **`air_llm/airllm/bonsai_mlx/source.py`.** BMX-13 wrote the non-directory branch (`not a local pack directory`). BMX-17 replaces that branch and nothing else. The signature and the two file checks with their messages stay, so the BMX-13 tests for a local directory (AC1 to AC5 of BMX-13, and the first case of its AC6) pass unchanged.
- **`air_llm/tests/test_bonsai_model_init.py`.** BMX-13 wrote `test_missing_files` with two cases. BMX-17 changes only the second case (D13). The other eight functions are unchanged.

**6.2 Downstream consumers.**

- **BMX-14** (done). Uses `self.config` and `self.weights`; no change.
- **BMX-15** (`status: planned`, code approved at `29b5cd4`, on `unit/BMX-15`). Its branch changes `model.py` and `test_bonsai_generate.py` only (`git diff --stat feat/bonsai-mlx...unit/BMX-15`), so it shares no file with this plan. Its constructor adds `load_generation_defaults(self.model_local_path, ...)` after the tokenizer line, which reads `generation_config.json` from the snapshot directory; `PACK_FILES` lists that file (D1), and in AC5 the patched download returns `tiny_pack_dir`. So both merge orders hold; only the `model.py` line numbers cited in C-5 and D10 shift after BMX-15 merges. Its plan's description of BMX-17 is incomplete (finding 8, O-6).
- **BMX-16** (merged). The fallback calls `AirLLMBonsaiMlx(repo_id, ..., **kwargs)`, and `kwargs` may carry `hf_token`, which this unit's signature accepts. BMX-16's tests pass with or without this unit (C-13). The repo id works end to end only after this unit merges, which answers BMX-16's OP-4.
- **BMX-18, BMX-19, BMX-20, BMX-21.** Use local paths (`tiny_pack_dir`, `real_pack_dir()`); no change.
- **BMX-22** (README; no plan, no branch). Its repo-id sentence needs this unit merged first. Since `8d4fb2b` BMX-22 is blocked by BMX-17 (O-1), so BMX-22 merges after this unit and the sentence is true when it lands.
- **BMX-24** (identity test). `resolve_pack_dir` stays the object of `source.py`, and no name is added to `__init__.py`. Both merge orders pass.
- **DAM-01** (blocked by BMX-17). Its suite run includes the new file, which is fully patched. No DAM unit runs a real download (O-4).
- **MTC-05.** Pops `backend` before the routing, so the constructor never receives it. Not affected.

**6.3 Parallel units (no file in common).** BMX-14 (done) changes `model.py` and `test_bonsai_forward.py` (BMX-16 plan C-1, from `git diff` since `385c1f8`). BMX-16 changes `auto_model.py`, `__init__.py` and `test_bonsai_automodel.py`. LMX-06 changes the Llama files. None of them is a file of this plan, so both merge orders are safe.

## 7. Review parts

**Part 1 (the only part).** Steps 0 to 7 (section 4), with the tests of all six criteria: AC1 `test_repo_id_downloads_only_pack_files`, AC2 `test_local_directory_never_calls_the_hub`, AC3 `test_incomplete_local_directory_is_not_a_repo_id`, AC4 `test_incomplete_download_raises`, AC5 `test_class_accepts_repo_id`, AC6 `tests/test_bonsai_model_init.py`. The reviewer checks that only those files changed; that the red run of step 4 has the four failures stated; that `source.py` imports `huggingface_hub` only inside the function and calls it as `huggingface_hub.snapshot_download` (so the monkeypatch of the tests works); that the call passes exactly `token` and `allow_patterns`; that the new tests and `test_missing_files` make no network call, which the offline variables make visible; and that `PACK_FILES` lists the six names in the unit's order.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **O-1. BMX-22 needs BMX-17 as a blocker.** Done in `8d4fb2b`: `BMX-17` is in `blocked_by` of `units/BMX-22-readme-bonsai.md`, and `BMX-22` is in `unblocks` of this unit. BMX-22 had no plan and no branch at that commit. The waves in `units/README.md` do not change (BMX-22 stays in wave 8, BMX-17 in wave 5). This also answers BMX-16's OP-4. Left stale, because module files are not changed by this revision: `modules/bonsai-mlx.md` line 41 (`BMX-22 README section (needs 18, MXP-08)`). DAM-01 step 0 still names BMX-17 as a terminal unit; it is no longer terminal, but stays a valid blocker.
- **O-2. An existing non-directory argument goes to the Hub** (D5). A file path, for example, is sent to `snapshot_download` and rejected by huggingface_hub's repo-id check. Decision: keep the unit's literal wording. A `FileNotFoundError` for existing non-directories would be a one-line change, and it is not made here.
- **O-3. Hub errors propagate unchanged** (D6). Under `HF_HUB_OFFLINE=1` without a cache, huggingface_hub raises its own error. Decision: no wrapping, and no test of it.
- **O-4. No real download is tested anywhere.** The network-free evidence is C-8, C-9 and C-10. Decision: nothing is added to any unit. A one-time check on a Mac, with `AirLLMBonsaiMlx("prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit")`, would confirm A-2 and A-3; the orchestrator may add it to a DAM unit later.
- **O-5. Stale line cites** (finding 1, C-17). Decision: this plan cites current lines. The unit file and `docs/apple-silicon-limitations.md` (lines 82 and 130) still carry the old cites; the orchestrator corrects them when those files are next revised. No code effect.
- **O-6. BMX-15's plan describes BMX-17 incompletely** (C-16). Decision: BMX-15's planner corrects lines 69 and 233 when that plan is next revised. No code effect, because BMX-15 changes neither file.
- **O-7. "Updates that one assertion"** (D13). Decision: the second case of `test_missing_files` is the unit of change. It needs the `monkeypatch` argument and the recorder, or the test reaches the network. The asserted text changes from `not a local pack directory` to `config.json`.
- **O-8. `str()` of the argument** (D2). Decision: pass `str(...)`, because the hub 2.5.0 signature types `repo_id` as `str` (C-8). For string arguments the call is unchanged.
- **O-9. Exact keyword set** (D2). Decision: `token` and `allow_patterns` only. The test compares the call by equality, so an added keyword would fail it, and the unit names no other keyword.
- **O-10. Version and layout** (A-1, A-2). Decision: no change. `setup.py` does not pin huggingface-hub, so the check is for 2.5.0 only. The snapshot layout is the standard one.

## 9. Summary of checked and assumed

Checked by reading, grep, `git` and offline probes: the unit, its history and its shared-file rows (C-1, C-2, C-4); the module (C-3); the code at HEAD (C-5, C-6, C-17); the real pack's file names and the repo id (C-7); the filter of `allow_patterns` on the real pack's names (C-8) and the download code path of hub 2.5.0 (C-9); the tokenizer loaded from three of the six files (C-10); the pins (C-11); the commits since planning started (C-12); the BMX-13, BMX-14, BMX-15, BMX-16, BMX-22 and DAM-01 units and plans (C-13 to C-16); and the decision log (C-18).

Assumed, not run: that a real Hub download matches the local file list and the symlink layout (A-2, A-3); the versions beyond 2.5.0 (A-1); that the offline run makes no network call (A-4, decided by the test run); and that no new test is slow (A-5).
