---
id: LMX-07
unit: units/LMX-07-single-file-split.md
module: llama-mlx
phase: phase:split
milestone: M6
based_on: e151301
status: planned
---

# LMX-07 — Plan: single-file split

This plan implements `units/LMX-07-single-file-split.md`. It changes two files: `air_llm/airllm/utils.py` (one helper added, one declaration, and the single-file branch of the per-layer loop) and the new `air_llm/tests/test_split_single_file.py`. No other file changes. The unit is `linux-local` only, so no macOS check is needed here.

The unit file is right; section 6 records where it is silent or easy to misread. In particular, Scope bullet 2 describes the **target** behaviour of the single-file `.bin` branch (load once, keep the dict). Today the branch reloads the file for every layer (C-4), so the plan adds the cache that bullet asks for.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | For a single-file safetensors checkpoint, each layer reads only its own tensors, with `safe_open`, from the one file. Keys with the `cpu_resident_marker` are not read for a layer, as lines 800 to 802 do today. | Unit LMX-07, Scope bullet 1 and Decisions bullet 1; L5 (`docs/apple-silicon-limitations.md` line 128: "Load a single-file checkpoint once. Load only the keys of each layer.") |
| D2 | The saved shards are the same as today's: same file names, same keys, same tensors. The test computes the reference with `load_file` and a prefix filter. | Unit LMX-07, Decisions bullet 2 |
| D3 | The free-memory step (lines 818 to 823) stays. | Unit LMX-07, Decisions bullet 3 (CHECKED, C-6) |
| D4 | The single-file `.bin` branch loads the file once and keeps the dict for the following layers. The cache is keyed by the file name. | Unit LMX-07, Scope bullet 2; acceptance criterion 4 counts the loads (`units/LMX-07-single-file-split.md` line 36); L5. Today the file is reloaded per layer (C-4), so this is new code. See section 6.1. |
| D5 | The sharded path (lines 754 to 785), the index read at line 607, and `delete_original` are not changed. | Unit LMX-07, Out of scope |
| D6 | No change for Bonsai. The Bonsai class reads `model.safetensors` in place and does not split. | `plans/DECISIONS.md`, OP5; `units/LMX-07-single-file-split.md` Out of scope; `units/README.md` line 184 (no BMX unit changes `utils.py`) |
| D7 | The new code uses the module-level name `safe_open` (line 25) inside a module-level helper. It does not use the local import at line 601. | CHECKED (C-2, C-3): line 601 makes `safe_open` a local of `split_and_save_layers` for the whole function. See section 6.2. |
| D8 | A key that the file does not hold is skipped, as the whole-file load skipped it before. | CHECKED (C-1): the old code took keys from `load_file` of `to_load` only and never asked for a missing key. |
| D9 | Tests come before the change. AC1, AC3 and AC4 fail before the change; AC2 and AC5 pin current behaviour and pass before and after. | `modules/llama-mlx.md`, "Testing principles" (lines 59 to 63): every fix has a test that fails before the change |
| D10 | No network. No test writes inside the repository (`tmp_path`). | `modules/llama-mlx.md`, "Testing principles" |
| D11 | The run is on Linux with the safetensors persister. No MLX is needed. The test pins the persister global to a `SafetensorModelPersister()` instance (with `monkeypatch`), as `tests/test_kimi_k3_split.py` lines 30 to 35 do, so the safetensors persister is used whatever an earlier test left and on any platform. | Unit LMX-07, Decisions bullet 4; `air_llm/airllm/persist/model_persister.py` lines 11 to 30 (choice by platform, CHECKED C-5) |
| D12 | Order with LMX-08 (same file): LMX-07 first, then LMX-08. The two changes do not share a hunk and do not depend on each other's order (section 8). | `units/README.md`, "Files that more than one unit changes" (row `air_llm/airllm/utils.py`); `units/LMX-08-index-order-ignore-list.md` `blocked_by: [LMX-07]` |
| D13 | Wave 0, no blockers. Nothing in the unit's `parallel_with` list shares a file with it. | `units/LMX-07-single-file-split.md` front matter; `units/README.md` wave table; `plans/DECISIONS.md` OP2 |

`plans/DECISIONS.md` has no entry that names LMX-07 (grep, C-12). The entries that touch it are OP2 (wave placement) and OP5 (Bonsai does not split).

## 2. Facts checked and assumed

### 2.1 Checked

The planner read the cited lines of the files at the current HEAD (`e151301`). Nothing was run. Line numbers are those of the current `air_llm/airllm/utils.py` (911 lines).

- **C-1** The single-file branch is the `else` at lines 787 to 803. It is taken when no key of the layer maps to a file name that contains `-` (`shards` is empty). In it, `single_modelfile = shards[0]` (line 789), then `torch.load(to_load, map_location='cpu')` (line 797) for `.bin`, or `load_file(to_load, device='cpu')` (line 799) for safetensors. Both run once per layer, with no cache. The marker filter is at lines 800 to 802 and `state_dict.update(loaded)` at line 803.
- **C-2** `from safetensors import safe_open` is at line 25 (module level). `from safetensors import safe_open` is again at line 601, inside `split_and_save_layers`, in the `elif` for `model.safetensors` (line 598). Line 602 uses that local name.
- **C-3** Python rule: a name bound by `import` anywhere in a function body is local to the whole function. So inside `split_and_save_layers`, `safe_open` is always local, and it is unbound when the branch at line 598 was not taken. That happens for a `model.safetensors.index.json` whose `weight_map` values have no `-`: the index branch at line 594 is taken, line 601 is skipped, and the else branch at line 787 runs. Code added to the loop must not name `safe_open`.
- **C-4** Per-layer `.bin` reload: the test layout (embedding, three layers, norm, head) makes six layers that take the else branch. With the current code, `torch.load` is called once at line 607 and six times at line 797: seven calls. The unit's criterion 4 allows two, and its Scope bullet 2 asks for the cache that gives two.
- **C-16** (reviser) `air_llm/airllm/utils.py` has no change between `e151301` and the current HEAD (`git diff e151301 HEAD -- air_llm/` touches only `tests/test_automodel.py`), so every line number above still holds. Passthrough (lines 683 to 700) does not take a single-file layer: the one file also holds other layers' keys. `check_space` sees only small files. `SafetensorModelPersister.persist_model` and `model_persist_exist` (`persist/safetensor_model_persister.py` lines 19 to 38) call neither `load_file` nor `safe_open`.
- **C-5** `ModelPersister.get_model_persister()` returns `SafetensorModelPersister` off darwin (`persist/model_persister.py` lines 11 to 30). `persist_model` writes `layer_name + 'safetensors'` (`persist/safetensor_model_persister.py` lines 32 to 38). Layer names keep their trailing dot (`utils.py` lines 621 and 632), so the files are `model.embed_tokens.safetensors`, `model.layers.0.safetensors`, `model.norm.safetensors`, `lm_head.safetensors`. `persist_model` and `model_persist_exist` do not call `load_file`.
- **C-6** Free-memory step at lines 818 to 823 (`del` of the layer's keys from `state_dict`, `clean_memory()`).
- **C-7** `layer_owner` is at lines 426 to 432 (longest prefix wins). `layer_tensor_names` and `load_layer_subset` (lines 435 to 451) take a layer name and build `<layer>.safetensors`, so they cannot read `model.safetensors`. The new helper goes after line 451.
- **C-8** The existing split tests use sharded checkpoints with a `model.safetensors.index.json` and shard files with `-` in their names: `test_kimi_k3_split.py` (lines 92, 193), `test_qwen3_8_split.py` (line 90), `test_qwen38_flash_next_split.py` (line 103). None of them has a single-file checkpoint. `test_check_space.py` only patches `shutil.disk_usage`. So criterion 5 runs the sharded branch, which this change does not touch.
- **C-9** `check_space` (lines 473 to 478) reads file sizes only.
- **C-10** Unit line references: 787 to 803, 799, 800 to 802, 818 to 823, 25, 601, 607, 592 to 593, 596 to 597, and 754 to 785 match the file.
- **C-11** Other units that touch `utils.py`: only LMX-08 (its unit file, and the README table). MTC-03, MTC-04 and MTC-09 say `utils.py` is not changed (`units/MTC-04-compression-guard.md` line 24 says LMX-07 and LMX-08 own the file). No BMX unit changes it (`units/README.md` line 184).
- **C-12** No revision note in the unit file (the whole file was read; no "note", "revised" or "changed" line). `plans/DECISIONS.md` names no LMX-07 decision.
- **C-13** Planning drafts: `plans/` holds `MXP-01.md` (done), `MXP-02.md` (done), `MXP-03.md` (draft, changes `test_automodel.py` only) and `QUEUE.md`. None of them changes `utils.py`.
- **C-14** `docs/apple-silicon-review.md` has no finding on the split. The split requirements are in `docs/apple-silicon-limitations.md`: F13 (line 56), section 5.1 (line 73), section 5.2 (lines 82 to 86), L5 (line 128) and N10 (line 229).
- **C-15** `units/DAM-07-llama-70b-split.md` cites lines 781 and 799 as "the sharded path reads each whole shard" and does not mention `.bin`. Both lines are `load_file` calls (781 sharded, 799 single file).

### 2.2 Assumed (not run)

- **A-1** safetensors 0.8.0 (the planning host's version, `units/README.md`) accepts `safe_open(path, framework="pt", device="cpu")`. `get_tensor` reads only that tensor (README A4). The keys of a file are listed by `f.keys()` without reading tensor data.
- **A-2** `save_file` and `load_file` round trip the test tensors unchanged (dtype, shape, values).
- **A-3** The Linux venv (`units/README.md`, "The Linux venv") has torch, safetensors and pytest, and `T` runs from `air_llm/`.
- **A-4** Per-layer reads keep peak memory near one layer. Not measured here; DAM-07 measures it on a real file.
- **A-5** The `layer_owner` pass over all keys per layer costs about as much as the existing filter at lines 807 to 808. Not measured.
- **A-6** (now CHECKED by the reviser) `air_llm/airllm/persist/__init__.py` only does `from .model_persister import ModelPersister`, so `from airllm.persist import model_persister as _persister_mod` gives the submodule, as `tests/test_kimi_k3_split.py` line 30 already uses.

## 3. Files to change

Exactly two files. The implementer changes no other file.

1. `air_llm/airllm/utils.py` (changed), in three places:
   - (a) the new helper `load_single_file_tensors`, inserted after line 451 (the end of `load_layer_subset`), before `def load_layer`. See section 4, step 2.
   - (b) the declaration `single_bin = (None, None)`, placed right after `single_modelfile = None` (line 723). See step 3.
   - (c) the `else` branch at lines 787 to 803 (now shifted). See step 3.
   - Not changed: line 25, line 601, the `.bin` index load at line 607, the sharded branch, the free-memory step, `delete_original`, and `find_or_create_local_splitted_path`.
2. `air_llm/tests/test_split_single_file.py` (new). Five tests, section 5.

## 4. Procedure

The implementer works in the worktree of `unit/LMX-07`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Write the test file first (section 5), and run it before any code change.** Expected: AC1, AC3 and AC4 fail. AC2 and AC5 pass. Record the output in the report. If AC1 passes before the change, the test is wrong.

**Step 2. Add the helper** after `load_layer_subset` (after line 451), before `def load_layer`, with two blank lines around it:

```python
def load_single_file_tensors(path, keys):
    """Read only `keys` from a single-file safetensors checkpoint, one tensor at a time.

    A key that the file does not hold is skipped, as the whole-file load skipped it.
    """
    out = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        present = set(f.keys())
        for k in keys:
            if k in present:
                out[k] = f.get_tensor(k)
    return out
```

**Step 3. Change the loop.** Add `single_bin = (None, None)  # (file name, dict) of the last single-file .bin load` right after `single_modelfile = None` (line 723). Replace the `else` branch (lines 787 to 803) with:

```python
        else:
            shards = [v for k, v in index.items() if k.startswith(layer)]
            single_modelfile = shards[0]
            to_load = checkpoint_path / single_modelfile
            # check if to_load exist, if not downloaad it...
            if not os.path.exists(to_load):
                assert repo_id is not None
                huggingface_hub.snapshot_download(repo_id, allow_patterns=os.path.basename(to_load),
                                                token=hf_token)
            marker = (layer_names or {}).get('cpu_resident_marker')
            if not safetensors_format:
                # torch.load cannot read part of a file: load it once, keep it for the next layers
                if single_bin[0] != single_modelfile:
                    single_bin = (single_modelfile, torch.load(to_load, map_location='cpu'))
                loaded = single_bin[1]
            else:
                # only this layer's tensors, and never the cpu-resident marker keys
                wanted = [k for k in index if layer_owner(k, layers) == layer and not (marker and marker in k)]
                loaded = load_single_file_tensors(to_load, wanted)
            if marker:
                loaded = {k: v for k, v in loaded.items() if marker not in k}
            state_dict.update(loaded)
```

The `marker` assignment moves up, so it is computed once; the later duplicate at old line 800 is removed. Everything after the `else` (the `layer_owner` filter at lines 805 to 808, compression, the save, and the free-memory step) stays as it is.

**Step 4. Run the checks.** `T tests/test_split_single_file.py` must pass in full (five tests). Then run AC5: `T tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py tests/test_check_space.py`. Both must pass.

**Step 5. Check the tree.** `git status --short` must show exactly:

```
 M air_llm/airllm/utils.py
?? air_llm/tests/test_split_single_file.py
```

The implementer does not commit; the orchestrator commits by path.

## 5. One test for each acceptance criterion

Every test is `linux-local`. `T` is the command of `units/README.md`, run from `air_llm/`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>`. Use `-rs` so skips show their reasons.

Shared test setup (in `test_split_single_file.py`):

- `single_file_checkpoint(tmp_path)` writes `model.safetensors` with `safetensors.torch.save_file` (seeded float32 tensors): `model.embed_tokens.weight` (16 by 8); for `i` in 0 to 2, `model.layers.{i}.self_attn.q_proj.weight` (8 by 8) and `model.layers.{i}.input_layernorm.weight` (8); `model.norm.weight` (8); `lm_head.weight` (16 by 8). It returns the directory and the source dict. The six layer prefixes are `model.embed_tokens.`, `model.layers.0.`, `model.layers.1.`, `model.layers.2.`, `model.norm.`, `lm_head.`.
- The test module imports `load_file` and `safe_open` from `safetensors` directly (`from safetensors.torch import load_file`, `from safetensors import safe_open as real_safe_open`), so that patches of `airllm.utils` do not change the references.
- An autouse fixture does `monkeypatch.setattr(_persister_mod, "model_persister", SafetensorModelPersister())`, with `from airllm.persist import model_persister as _persister_mod` and `from airllm.persist.safetensor_model_persister import SafetensorModelPersister`. This pins the safetensors persister (D11).
- The tests call `split_and_save_layers(str(root))` with the default arguments (`layer_names=None`, `compression=None`, `repo_id=None`). The result is `root / "splitted_model"`.

| AC | Tag | Test | Expected before the change | Expected after |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_split_single_file.py::test_whole_file_is_never_loaded` | Fails: `load_file` is called and the stub raises | Passes |
| AC2 | `linux-local` | `T tests/test_split_single_file.py::test_shards_have_exactly_their_keys` | Passes (pins today's output) | Passes |
| AC3 | `linux-local` | `T tests/test_split_single_file.py::test_each_key_is_read_once` | Fails: no key is read with `get_tensor` | Passes |
| AC4 | `linux-local` | `T tests/test_split_single_file.py::test_bin_checkpoint_is_loaded_once` | Fails: 7 `torch.load` calls | Passes: 2 calls |
| AC5 | `linux-local` | `T tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py tests/test_check_space.py` | Passes | Passes |

Details of each test:

- **AC1 `test_whole_file_is_never_loaded`.** `monkeypatch.setattr(airllm.utils, "load_file", stub)` where `stub` raises `AssertionError("whole file loaded")`. Run the split. Assert that the call returns and that the six shard files exist.
- **AC2 `test_shards_have_exactly_their_keys`.** The reference is today's split reproduced as the unit's Decisions bullet 2 says: `ref = load_file(root / "model.safetensors")` (the test module's own `load_file`), filtered by prefix. For each of the six prefixes `P`, load `<saved>/<P>safetensors` with the same `load_file`. Assert that its keys equal `{k for k in ref if k.startswith(P)}` (every prefix is owned by one layer in this layout) and that `torch.equal` holds for each tensor against `ref` and against the source dict.
- **AC3 `test_each_key_is_read_once`.** Write a wrapper that calls `real_safe_open(path, *args, **kw)` and returns a proxy. The proxy supports `with` (enter returns the proxy, exit closes the real handle), forwards `keys()`, and counts each `get_tensor(name)` in one shared dict. Install the same wrapper under both names with `monkeypatch.setattr`: `safetensors.safe_open` (the name the criterion gives; the local import at line 601 reads it) and `airllm.utils.safe_open` (the module-level binding of line 25 that the helper calls). Run the split and assert that the counts equal `{k: 1 for k in source}`. Before the change the count is empty (line 601 only calls `keys()`, and `load_file` uses its own binding inside `safetensors.torch`), so the test fails. See section 6.3.
- **AC4 `test_bin_checkpoint_is_loaded_once`.** Build the same tensors as `pytorch_model.bin` with `torch.save`, and no `model.safetensors`. Replace `torch.load` (`monkeypatch.setattr(torch, "load", counting)`, where `counting` increments a counter and calls the saved original). Run the split and assert `calls <= 2`, and that the six shards exist.
- **AC5.** The four existing files, unchanged.

Negative control, not a criterion: on macOS without mlx, MXP-01's rule (`conftest.py`, `modules_to_ignore`) ignores every test file with a top-level `airllm` import, including this one. That is the rule of MXP-01; it is not a defect here.

## 6. Where the unit file is silent or easy to misread, and what the plan decides

### 6.1 The `.bin` branch

The unit's Scope bullet 2 asks that the `.bin` file "loads the file once, on the first layer that needs it, and keeps the dict for the following layers; it is not reloaded per layer." That is the target: the code today reloads it per layer (C-4). Criterion 4 and L5 ("Load a single-file checkpoint once") both need one data load. The plan adds the cache (D4), keyed by file name, so that a split whose layers name different dash-less files still loads each file it needs.

Memory: the `.bin` dict is kept for the whole run, because `torch.load` cannot read part of a file. Peak memory is the file size, which is not higher than today's (today a second copy can exist while each layer's dict is built). This is recorded in section 9 (OP-b).

### 6.2 The local `safe_open` import (line 601)

The unit says `safe_open` "is already imported in this file (line 25 and again at line 601)". That is true, but the second import makes the name local to the whole of `split_and_save_layers` (C-3). A new line in the loop that calls `safe_open` would fail with `UnboundLocalError` for a checkpoint whose index maps to a single file without `-` (the case that reaches the else branch without line 601 running). The plan uses a module-level helper instead (D7), which reads the module-level name. Line 601 stays. The alternative, deleting line 601, is rejected: it would touch a line next to LMX-08's index change (lines 591 to 597), and the helper makes it unnecessary.

### 6.3 The patch target of AC3

The unit's criterion 3 says "wraps `safetensors.safe_open`". The helper calls the module-level name `safe_open` (bound at line 25 when `airllm.utils` was imported), so patching only `safetensors.safe_open` would not reach it. The test therefore installs the same counting wrapper under both `safetensors.safe_open` and `airllm.utils.safe_open` (section 5, AC3). That follows the criterion's text and counts every `get_tensor` call in the split, whichever binding makes it. No unit change is needed.

### 6.4 Keys the file does not hold

The old code took keys only from the loaded file, so a key named in an index but missing from the file was silently absent. The helper keeps that: it asks for `present` keys only (D8). Without it, an index that names an absent key would make `get_tensor` raise `KeyError`, which would be a new failure.

One edge case is outside the unit (a `model.safetensors.index.json` whose `weight_map` names several dash-less files, so one layer's keys sit in two files). There the old code could also hold a key left in `state_dict` from a file loaded for an earlier layer; the new code reads only the layer's keys from `shards[0]`. No known checkpoint has that layout, the unit is about single-file checkpoints, and no test covers it. The plan does not handle it; it is recorded here so that a later unit can.

### 6.5 Peak memory for `.bin` and for DAM-07

A single-file `.bin` split holds the whole file in RAM (section 6.1), so "peak RSS below the file size" (DAM-07 criterion, section 2 of its unit file) holds only for a single-file safetensors checkpoint. Section 8 gives the note for DAM-07.

## 7. Review parts

The plan is small, so it has one part.

| Part | Steps | Tests of its acceptance criteria |
|---|---|---|
| P1 — single-file split reads per layer, `.bin` cached | Steps 1, 2, 3, 4, 5 (section 4) | AC1 `::test_whole_file_is_never_loaded`, AC2 `::test_shards_have_exactly_their_keys`, AC3 `::test_each_key_is_read_once`, AC4 `::test_bin_checkpoint_is_loaded_once`, AC5 (the four existing files) |

The reviewer of P1 checks that the diff changes only the two files of section 3, that the `else` branch no longer calls `torch.load` per layer for `.bin` nor `load_file` for safetensors, that the helper is at module level and is the only new user of `safe_open`, and that AC1 to AC5 pass (section 5).

## 8. Agreement with the other units that touch `utils.py` or its line numbers

- **LMX-08** (same file, after LMX-07). LMX-08 changes two things and adds one test file:
  - L6: the two index checks at lines 591 to 597 are swapped, so `model.safetensors.index.json` is read first.
  - L7: the `ignore_patterns` at line 878 (in `find_or_create_local_splitted_path`) gain `*.pth` and `original/*`.
  - New `air_llm/tests/test_split_index_order.py`.

  The two changes commute:
  - LMX-08's L6 only decides which index file fills `index` and `safetensors_format`. LMX-07's else branch reads whatever `index` and `safetensors_format` say. For a given checkpoint, the same branch runs in either order.
  - LMX-08's L7 is in another function.
  - The hunks do not touch. LMX-07 changes the code after line 451, at line 723, and at lines 787 to 803. LMX-08 changes lines 591 to 597 and line 878. The helper is inserted above lines 591 to 597 (about 15 lines), so L6 moves down; that is a line-number shift, not a conflict.
  - Tests: LMX-08's `test_safetensors_index_wins` asserts that `torch.load` is never called. LMX-07 adds no `torch.load` to the safetensors path, so this holds in either order. LMX-07's fixtures contain one of `model.safetensors` or `pytorch_model.bin` and no index file, so LMX-08's reorder does not change them. LMX-08's `test_bin_index_still_works_alone` uses the sharded branch, which LMX-07 does not touch.
  - Line numbers: after LMX-07, LMX-08's citations move (591 to 597 to about 606 to 612; 878 to about 899). LMX-08's implementer must locate the code by content. The planner changes no other file, so the LMX-08 unit file is not edited here.
  - `units/README.md` row for `utils.py` says "Different functions". That is wrong for L6, which is inside `split_and_save_layers`. The hunks do not overlap, so the chain LMX-07 then LMX-08 stays right. Section 9 (OP-a) asks the orchestrator to fix the row.
- **DAM-07** (deferred; blocked by LMX-08 and DAM-01). Its step 2 splits a single-file checkpoint of at least 8 GB and its criterion "peak RSS below the file size" holds for safetensors only (section 6.5). Its citations of lines 781 and 799 move. It is not a blocker of any code unit.
- **MTC-01, MTC-03, MTC-04 and MTC-09** change no line of `utils.py`. Their line citations (for example MTC-01's 456, 664, 682, 739, 814, 816) move after LMX-07's edits. They are documentation only; no test depends on them.
- **BMX units.** None depends on LMX-07, and none changes `utils.py` (`units/README.md` line 184; OP5). The Bonsai class reads the pack in place.
- **MXP-01, MXP-02, MXP-03, MXP-04, MXP-05, MXP-08** (wave 0, parallel). No shared file. The new test file has a top-level `airllm` import, so MXP-01's darwin rule ignores it on a Mac without mlx; that is consistent with MXP-01.

## 9. Open points

- **OP-a.** The `units/README.md` row for `air_llm/airllm/utils.py` says "Different functions" for LMX-07 and LMX-08. That is wrong for L6 (section 8). The orchestrator fixes the row; this plan does not change `units/README.md`.
- **OP-b.** `.bin` single-file splits keep the whole dict in RAM for the run (section 6.1). This is not lower than today. The unit's L5 goal is met for safetensors; for `.bin` it is "once", not "bounded". DAM-07's memory criterion should name a safetensors file (section 8).
- **OP-c.** Not checked: how `persist_ngram_mmap` (lines 249 to 320) behaves for a single-file checkpoint with a `cpu_resident_marker`. The marker branch (lines 727 to 731) runs before any read in this unit, and it is unchanged. Whether it works for a single file is outside LMX-07.
- **OP-d.** Not measured: per-layer open and filter cost (A-5), and peak memory on a real file (A-4). DAM-07 covers the second.
- **OP-e.** Closed by revision: AC3 patches both `safetensors.safe_open` and `airllm.utils.safe_open` (section 6.3), so the criterion's text is followed and no unit change is needed.
- **OP-f.** Security: the `.bin` branch calls `torch.load(to_load, map_location='cpu')` with the default `weights_only`, which unpickles arbitrary objects (lines 607, 797 and the sharded path at 779). The plan keeps that call unchanged, because the unit does not ask for a change and `weights_only=True` would reject a `.bin` file that holds non-tensor objects. Not changed here. The orchestrator decides whether to add `weights_only=True` to the three calls as a separate unit or a later change.

## 10. Summary of checked and assumed

Checked by reading the code at the cited lines (section 2.1): the `else` branch and its per-layer `torch.load` and `load_file` (C-1, C-4); the two `safe_open` imports and the scoping consequence (C-2, C-3); the persister and the file names (C-5); the free-memory and marker lines (C-6); the existing helpers (C-7); the existing tests, which are all sharded (C-8); the other units' changes to `utils.py` (C-11); the absence of a revision note and of any DECISIONS entry naming LMX-07 (C-12).

Not run: no test, probe or command was run by the planner. The behaviour in section 6 (the `.bin` reload per layer and the scoping rule) is established by reading, and the implementer's red run of section 4 step 1 confirms it.

Assumed (section 2.2): the safetensors 0.8.0 `safe_open` signature and per-tensor reads (A-1), the round trip of the test tensors (A-2), the venv (A-3), memory and cost (A-4, A-5), and and the persister package's `__init__.py` (A-6, since checked by the reviser).
