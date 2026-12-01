---
id: LMX-08
unit: units/LMX-08-index-order-ignore-list.md
module: llama-mlx
phase: phase:split
milestone: M6
based_on: 4648ae3
status: planned
---

# LMX-08 — Plan: index order and ignore list

This plan implements `units/LMX-08-index-order-ignore-list.md`. It changes two files: `air_llm/airllm/utils.py` (one `if`/`elif` pair in `split_and_save_layers` and one argument in the first `snapshot_download` of `find_or_create_local_splitted_path`) and the new `air_llm/tests/test_split_index_order.py`. No other file changes. The unit is `linux-local` only, so no macOS check is needed here.

The unit file is right in substance, but its line numbers predate the merge of LMX-07 (commit `534703b`). Section 6.1 gives the current lines. The unit file itself is not edited here.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | When both index files exist, `model.safetensors.index.json` is read. `pytorch_model.bin.index.json` is read only when the safetensors index is absent. (L6) | Unit LMX-08, Scope bullet 1; `docs/apple-silicon-limitations.md` line 129 (L6, RECOMMENDED: "Check the safetensors index before the `.bin` index.") |
| D2 | The two single-file branches (`model.safetensors` at line 612, `pytorch_model.bin` at line 618) keep their order and are not edited. | Unit LMX-08, Scope bullet 1; CHECKED (section 2.1, C-3) |
| D3 | The first `snapshot_download` gets `ignore_patterns=['*.safetensors', '*.bin', '*.pth', 'original/*']`. (L7, OPTIONAL) | Unit LMX-08, Scope bullet 2 and Decisions bullet 1 ("one line in a function this unit already tests"); `docs/apple-silicon-limitations.md` line 130 (L7, OPTIONAL) |
| D4 | Not edited (out of scope): `has_index` (lines 902 and 903, which already accept either index), the second `snapshot_download` (lines 905 to 907), the commented-out block (lines 912 to 922, which holds a second copy of an `ignore_patterns` line), the sharded branch, the single-file branches and LMX-07's code. | Unit LMX-08, Out of scope; CHECKED (C-1) |
| D5 | Tests come before the change. AC1 and AC3 fail before the change; AC2 and AC4 pass before and after. | `modules/llama-mlx.md`, "Testing principles" (lines 61 to 63: every fix has a test that fails before the change) |
| D6 | No network. No test writes inside the repository. The L7 test stubs `huggingface_hub.snapshot_download` and runs in `tmp_path`. | `modules/llama-mlx.md` line 63; unit LMX-08, Decisions bullet 3; precedents `air_llm/tests/test_bonsai_source.py` line 21 and `air_llm/tests/test_bonsai_model_init.py` line 97 (both stub `snapshot_download` the same way) |
| D7 | The new tests pin the safetensors persister, as LMX-07 D11 does, so the result does not depend on the platform. | `air_llm/airllm/persist/model_persister.py` as merged by MTC-01 (`549a74e`): module global at line 3, `persister_kind_for` at lines 8 and 9, `get_model_persister` at lines 37 to 40, which returns the global when it is set (CHECKED); `plans/LMX-07.md` D11 |
| D8 | The mock-`mlx` rule of `modules/llama-mlx.md` line 54 does not apply: the new tests do not import `mlx`. | `modules/llama-mlx.md` line 54 |
| D9 | Ordering: LMX-08 is blocked by LMX-07, which is done. LMX-08 is in wave 1. LMX stays off the critical path. | Unit LMX-08 `blocked_by`; `units/README.md` line 148 (wave 1); `plans/DECISIONS.md` OP2 (lines 8 and 9); `plans/LMX-07.md` (status done) |
| D10 | The edit is line-neutral: the swap is seven lines for seven lines, and the ignore list stays on one line. `utils.py` stays at 931 lines. No code comment is added. | Planner's choice (the simplest option; no person answers). Keeps every current line citation valid, which matters for section 8 |
| D11 | L6 is done by swapping the two blocks, not by a flag or a helper. | Planner's choice (the simplest option) |
| D12 | The L7 test calls `find_or_create_local_splitted_path` after `monkeypatch.chdir(tmp_path)`, so the repo id `"org/name"` cannot match a path in the working directory. | Planner's choice (robustness; no write inside the repository) |

`plans/DECISIONS.md` has no entry that names LMX-08 (grep, C-11). OP2 applies. OP5 does not apply, because the Bonsai class does not split.

## 2. Facts checked and assumed

### 2.1 Checked

The planner read the files at HEAD `b20bb75`; the reviser re-checked them at HEAD `4648ae3`. Since `b20bb75` the commits are MTC-01 (`549a74e`, code in `persist/model_persister.py` and its own test; `78beac0`, docs) and this plan's draft (`4648ae3`). `air_llm/airllm/utils.py` last changed in `534703b` (LMX-07); every `utils.py` line below holds at `4648ae3`. Nothing was run: the planner made no test or command call beyond reads and read-only greps.

- **C-1 Stale line numbers.** The unit's citations predate LMX-07, which added 14 lines above line 591 and 20 lines above line 878. The current lines are in section 6.1. Line 605 is the first line of the L6 block (old 591), and line 898 is the live `ignore_patterns` (old 878). `wc -l` gives 931.
- **C-2 L6 block (lines 604 to 611).** Line 604 is `safetensors_format = False`. Lines 605 to 607 are the `pytorch_model.bin.index.json` branch (the `if`). Lines 608 to 611 are the `model.safetensors.index.json` branch (the `elif`, with `safetensors_format = True` at 609). The `.bin` index is read first, as the unit says.
- **C-3 Single-file branches.** `elif model.safetensors` at 612 to 617 (it sets `safetensors_format = True`, and has a local `from safetensors import safe_open` at 615, which makes `safe_open` local to the whole function, as LMX-07 C-3 says). `elif pytorch_model.bin` at 618 to 623. Both come after both index checks, and the safetensors one is first, as the unit says.
- **C-4 Sharded branch.** A missing shard is downloaded on demand when `repo_id` is set (lines 788 to 791). The passthrough path downloads the same way (lines 750 to 753). Under `safetensors_format`, the sharded branch calls `load_file` (line 796). `torch.load` (line 794) is reached only when `safetensors_format` is False. The shard loop is at 770 to 800, and the per-layer filter is at 827 to 828.
- **C-5 Hub calls.** `import huggingface_hub` is at line 39. Every download call uses the module attribute: `huggingface_hub.snapshot_download` at lines 261, 272, 752, 790, 896 and 905. So `monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)` reaches all of them.
- **C-6 Ignore-pattern semantics.** The installed `huggingface_hub` (2.5.0, in `~/.venvs/airllm-bonsai`, file `huggingface_hub/utils/_paths.py`) applies `allow_patterns` first and `ignore_patterns` second. Both use `fnmatchcase` on the full repo path (lines 159 to 170). So `*.bin` does not match `pytorch_model.bin.index.json`. `*.pth` matches `original/consolidated.00.pth`. `original/*` matches every path under `original/`, at any depth, not only the files directly in it. Read, not run.
- **C-7 Where the tokenizer and config are read.** `find_or_create_local_splitted_path` returns the tuple `(Path(hf_cache_path), <split path>)` (lines 929 to 931); the first item is the cache root. `airllm_base.py` reads `config` and the tokenizer from `self.model_local_path` (lines 168 to 172, 228 and 234). `airllm_llama_mlx.py` does the same (lines 254 to 256 and 285 to 287). So the root files stay, and `original/*` does not remove them.
- **C-8 Existing split reused.** `split_and_save_layers` returns early when every layer file already exists (lines 673 to 684). It does not compare the source index.
- **C-9 Tests and indexes.** `pytorch_model.bin.index` occurs in `air_llm/airllm/utils.py` only, not in any test file. `.pth` and `original/` occur in no Python file under `air_llm/airllm` or `air_llm/tests` (grep without range filter). The three existing split tests write only `model.safetensors.index.json` (`test_kimi_k3_split.py` lines 92 and 193, `test_qwen3_8_split.py` line 90, `test_qwen38_flash_next_split.py` line 103). So the swap does not change their branch, and AC4 is not affected.
- **C-10 Other units and the file.** LMX-07 is the only other unit that changes `utils.py` (done). The Files sections of MTC-01 (done at `549a74e`; it changed `persist/model_persister.py` and `tests/test_persister_require.py` only), LMX-02 (`airllm_llama_mlx.py` and `test_mlx_rope_theta.py`), MTC-04 (`airllm_base.py`; its unit line 24 says `utils.py` is not changed) and MTC-09 (`airllm_llama_mlx.py`) do not list `utils.py`. No BMX unit changes it (`units/README.md` line 185).
- **C-11 Decisions.** No entry in `plans/DECISIONS.md` names LMX-08. OP2 (lines 8 and 9) keeps LMX off the critical path.
- **C-12 Requirements.** `docs/apple-silicon-limitations.md`: F13 (line 56), L5 (line 128), L6 (line 129, RECOMMENDED), L7 (line 130, OPTIONAL). The rows of L6 and L7 cite the pre-LMX-07 lines 591 to 597 and 876 to 878. `docs/apple-silicon-review.md` has no finding on the index or the ignore list (grep).
- **C-13 LMX-07's tests.** `air_llm/tests/test_split_single_file.py` (146 lines, merged) has no index file, so the L6 choice never reaches it. Its AC5 files have a safetensors index only (C-9).
- **C-14 Persister.** After MTC-01 (`549a74e`), `model_persister` is a module global (line 3). `get_model_persister` (lines 37 to 40) returns the global when it is set; otherwise it creates the MLX persister on darwin and the safetensors persister elsewhere (`persister_kind_for`, lines 8 and 9). `utils.py` calls only `get_model_persister` (lines 470, 678, 696, 754, 834 and 836), never MTC-01's `require`, so the autouse pin of D7 still selects the safetensors persister.
- **C-15 Downstream.** DAM-07 has `blocked_by: [DAM-01, LMX-08]` (`units/DAM-07-llama-70b-split.md` line 8; `modules/deferred-apple-manual.md` line 20). Its step 1 splits `meta-llama/Llama-3.3-70B-Instruct`. Its "Why" says "LMX-08 the index order" and cites lines 781 and 799. DAM-01 lists LMX-08 in `blocked_by` (`units/DAM-01-apple-host-and-suite.md` line 8, which is its closure rule); that is no content dependency.
- **C-16 LMX-01 and LMX-02.** LMX-01's checkpoint has no index file, so this change does not reach it (`plans/LMX-01.md` line 196). LMX-02 changes no file that LMX-08 changes (C-10).
- **C-17 Files.** `air_llm/tests/test_split_index_order.py` does not exist yet. `air_llm/tests/test_split_single_file.py` exists.

### 2.2 Assumed (not run)

- **A-1** No test was run by the planner. The venv `$HOME/.venvs/airllm-bonsai` has torch, safetensors, pytest and `huggingface_hub` 2.5.0 (C-6), as `units/README.md` says.
- **A-2** A sharded checkpoint with one shard that holds every tensor is split into the same per-layer keys as a checkpoint with several shards. The layer filter at lines 827 to 828 is the reason. Not run; the tests of this unit check that the six shards exist, and the existing split tests check the keys of several shards.
- **A-3** `save_file` and `load_file` round-trip the test tensors unchanged (as in LMX-07, A-2).
- **A-4** From the public Hub layout, not checked on the network: `meta-llama/Llama-3.3-70B-Instruct` keeps `model-*.safetensors` with a safetensors index and no `.bin` index, keeps `original/consolidated.*.pth` and `original/params.json`, and keeps `config.json` and the tokenizer files at the root.
- **A-5** No file under `original/` is needed by the split or the loader. Checked for the code (C-4, C-7). Assumed for the repositories.
- **A-6** No supported checkpoint has a `.pth` file at the root that the split needs. The split reads only `.safetensors` and `.bin` files.
- **A-7** The real `snapshot_download` on the Mac host uses the same filter semantics as the installed 2.5.0 (C-6). Not checked on the host.

## 3. Files to change

Exactly two files. The implementer changes no other file.

1. `air_llm/airllm/utils.py` (changed) in two places:
   - (a) lines 605 to 611: the `if`/`elif` pair of the index choice, with the two blocks swapped (section 4, step 2).
   - (b) line 898: the `ignore_patterns` of the first `snapshot_download` (section 4, step 3).
   - Not changed: lines 602 to 604 (the comment and `safetensors_format = False`), 612 to 627 (the single-file branches and the error), 896 to 897 and 899 to 911, 912 to 922 (the commented-out block), 854 onward apart from line 898, LMX-07's helper at 454 to 465, the declaration at 738 and the single-file `else` branch at 802 to 823.
2. `air_llm/tests/test_split_index_order.py` (new). Three tests (AC1 to AC3). AC4 runs existing files and changes none.

## 4. Procedure

The implementer works in the worktree of `unit/LMX-08`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Write the test file (section 5) and run it before any code change.** Command: `T tests/test_split_index_order.py`, where `T` is the command of `units/README.md`, run from `air_llm/`. Expected: AC1 and AC3 fail, AC2 passes. Record the output. If AC1 passes before the change, the test is wrong.

**Step 2. Swap the two blocks at lines 605 to 611.** The new text is:

```python
    if os.path.exists(checkpoint_path / 'model.safetensors.index.json'):
        safetensors_format = True
        with open(checkpoint_path / 'model.safetensors.index.json', 'rb') as f:
            index = json.load(f)['weight_map']
    elif os.path.exists(checkpoint_path / 'pytorch_model.bin.index.json'):
        with open(checkpoint_path / 'pytorch_model.bin.index.json', 'rb') as f:
            index = json.load(f)['weight_map']
```

Add no comment and no line, so the line count stays. Lines 604 and 612 are unchanged.

**Step 3. Change the live call at line 898.** The line becomes:

```python
        ignore_patterns=['*.safetensors', '*.bin', '*.pth', 'original/*'])
```

Edit this live line only. Line 897 (a `#` comment) and line 917 (inside the `'''` string at 912 to 922) also contain `ignore_patterns` or `allow_patterns` text and stay as they are.

**Step 4. Run the checks.**
- `T tests/test_split_index_order.py`: AC1 to AC3 pass.
- AC4: `T tests/test_split_single_file.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py` (the four files of the criterion in one run).

**Step 5. Check the diff and the tree.**
- `wc -l air_llm/airllm/utils.py` prints `931`.
- `git diff --numstat -- air_llm/airllm/utils.py` shows the same number of insertions and deletions, and `git diff -U0 -- air_llm/airllm/utils.py` shows hunks only at lines 605 to 611 and 898.
- `git status --short` shows exactly:

```
 M air_llm/airllm/utils.py
?? air_llm/tests/test_split_index_order.py
```

The implementer does not commit. The orchestrator commits by path.

## 5. One test for each acceptance criterion

Every test is `linux-local`. The file is `air_llm/tests/test_split_index_order.py`.

Shared setup:
- The autouse fixture of LMX-07 (`test_split_single_file.py` lines 28 to 31): `monkeypatch.setattr(_persister_mod, "model_persister", SafetensorModelPersister())`, with the same two imports (D7).
- `_tensors()`: the seeded float32 tensors of `test_split_single_file.py` lines 34 to 48 (the six prefixes `model.embed_tokens.`, `model.layers.0.` to `model.layers.2.`, `model.norm.`, `lm_head.`). The new file copies this helper; it does not import from the LMX-07 test file, so each test file stands alone.
- `_write_index(path, name, source, shard)`: writes `{"metadata": {}, "weight_map": {k: shard for k in source}}` as `path / name`.
- The safetensors checkpoint is one shard, `model-00001-of-00001.safetensors`, holding every tensor (`save_file`). The name has a `-`, so the sharded branch is used (lines 770 to 800), not the single-file branch.
- Calls use `split_and_save_layers(str(root))` with the default arguments. The result is `root / "splitted_model"`.

| AC | Tag | Test | Before the change | After the change |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_split_index_order.py::test_safetensors_index_wins` | Fails | Passes |
| AC2 | `linux-local` | `T tests/test_split_index_order.py::test_bin_index_still_works_alone` | Passes | Passes |
| AC3 | `linux-local` | `T tests/test_split_index_order.py::test_ignore_patterns` | Fails | Passes |
| AC4 | `linux-local` | `T tests/test_split_single_file.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_qwen38_flash_next_split.py` | Passes | Passes |

Details:

- **AC1 `test_safetensors_index_wins`.** Write the safetensors checkpoint above, its `model.safetensors.index.json` (every key to `model-00001-of-00001.safetensors`), and a `pytorch_model.bin.index.json` that maps every key to `pytorch_model-00001-of-00001.bin`. That `.bin` file is not written. Define `loads = []` and replace `torch.load` with `monkeypatch.setattr(torch, "load", boom)`, where `boom(*a, **k)` appends `a` to `loads` and raises `AssertionError("torch.load called")` (`utils.py` reads `torch.load` from the module at call time). Run the split. Assert that the call returns, that `loads == []` (so a caught exception cannot hide a call), and that the six `<P>safetensors` files exist under `root / "splitted_model"`. The one shard holds every layer, so no layer is a passthrough link (lines 697 to 706) and every layer goes through `load_file` at line 796. Before the change the `.bin` index is read and its shard is missing, so the sharded branch fails at its download check (lines 787 to 791).
- **AC2 `test_bin_index_still_works_alone`.** Write `pytorch_model.bin.index.json` and the one shard `pytorch_model-00001-of-00001.bin` (`torch.save`), with no safetensors file. Run the split. Assert that the six shards exist and that each shard's tensors equal the source (`load_file`, then `torch.equal`). Passes before and after, because the `.bin` index is the only index.
- **AC3 `test_ignore_patterns`.** Call `monkeypatch.chdir(tmp_path)`. Write a complete safetensors checkpoint into `cache = tmp_path / "cache"`: the shard, and the safetensors index. Define `calls = []` and `fake(*args, **kwargs)`, which appends `(args, kwargs)` and returns `str(cache)`. Install it with `monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)`. Call `find_or_create_local_splitted_path("org/name")`. Assert that `calls[0][0][0] == "org/name"` and that `set(['*.safetensors', '*.bin', '*.pth', 'original/*'])` is a subset of `set(calls[0][1]["ignore_patterns"])`. Also assert `len(calls) == 1` (the cache is complete, so no second download happens) and that `cache / "splitted_model" / "model.embed_tokens.safetensors"` exists. Before the change the list has only two patterns, so the test fails.

## 6. Where the unit file is silent, stale or easy to misread

### 6.1 Line numbers (C-1)

| Item | The unit (before LMX-07) | Now (`4648ae3`) |
|---|---|---|
| The two index checks (L6) | 591 to 597 | 605 to 611 |
| Single-file branches | 598 to 609 | 612 to 623 |
| `ignore_patterns` of the first download (L7) | 876 to 878, line 878 | line 898 |
| `has_index` | 882 and 883 | 902 and 903 |
| Second `snapshot_download` | 885 to 887 | 905 to 907 |

The implementer locates the code by content as well: the `.bin` index check in the `if` at line 605, and the live call `ignore_patterns=['*.safetensors', '*.bin'])` at line 898. The commented copy at line 917 reads `ignore_patterns=['pytorch_model.bin.index.json', '*.bin']` and must not be edited.

### 6.2 `original/*` (C-6)

The unit says `original/*` "matches files directly in `original/`". The installed filter matches any path under `original/`, at any depth. Nothing the split reads is in `original/` (A-5), so the decision stands.

### 6.3 What "a repository that has both" covers

Only a repository with both index files changes. A repository with one index is split from that index, as before. A repository with a single `model.safetensors` and a `pytorch_model.bin.index.json` (no safetensors index) is still split from the `.bin` index, because the single-file checks come after both index checks (C-3). That is the simplest option, and the unit's wording covers only the two indexes (OP-a).

### 6.4 The `.bin` index is still downloaded

`*.bin` does not match `pytorch_model.bin.index.json` (C-6), so the first download still fetches it. It is small and unused after the change, which is harmless.

### 6.5 An existing split is reused (C-8)

L6 applies to new splits only. A repository whose `splitted_model` directory already exists keeps the `.bin`-based split (OP-b).

### 6.6 Tokenizer and config (C-7)

`original/*` does not remove them, because they are read from the cache root.

## 7. Review parts

One part, P1, because the plan is small (two files, one part of `utils.py` each).

- **P1** holds every step and every test: steps 1 to 5 of section 4, and the tests of AC1 to AC4 of section 5. The reviewer checks that the diff changes only the two files of section 3; that lines 605 to 611 read the safetensors index first and the `.bin` index second, with no other change in the block; that line 898 has exactly the four patterns, and that the commented copies at 897 and 917 are unchanged; that the new file's tests give the results of section 5 (AC1 and AC3 fail before the change, AC2 passes before and after); that `wc -l` prints 931; and that the AC4 command, with all four files of the criterion, passes.

## 8. Agreement with the other units that touch `utils.py` or its lines

- **LMX-07 (done, `534703b`, same file).** LMX-07 added the helper `load_single_file_tensors` at 454 to 465, the declaration `single_bin` at 738, and the single-file `else` branch at 802 to 823 (its `torch.load` at 815 and `load_single_file_tensors` at 820). LMX-08 changes lines 605 to 611 and 898. The hunks do not overlap, and LMX-08 is line-neutral (D10). **Both merge orders are correct:**
  - The LMX-08 tests build checkpoints with an index file, so they use the sharded branch (lines 770 to 800), not LMX-07's single-file `else` branch.
  - The LMX-07 tests build no index file, so the L6 choice never reaches them. The LMX-07 AC5 files have a safetensors index only, so the swap does not change their branch (C-9).
  - L6 decides only `index` and `safetensors_format`. LMX-07's code reads those values as given, so one checkpoint takes the same branch in either order.
  - LMX-08's edit shifts no line number, so every line number in this plan holds for the file after LMX-07, and the line numbers of LMX-07's merged code hold after LMX-08 in either order. The citations in MTC-09 (664 to 816) predate LMX-07 and are already stale; LMX-08 does not change them further (C-10).
  - The `units/README.md` row for `utils.py` says "Different functions". That wording is wrong for L6 (both changes are in `split_and_save_layers`), but the hunks do not overlap, so the order LMX-07 then LMX-08 holds (OP-c).
- **DAM-07 (deferred; blocked by DAM-01 and LMX-08).** Step 1 splits `meta-llama/Llama-3.3-70B-Instruct`, which has a safetensors index and no `.bin` index (A-4). L6 does not change that split. The L7 ignore list does: it keeps `original/` and `*.pth` out of the first download, so LMX-08 is the right blocker. DAM-07's "Why" ("LMX-08 the index order") is inaccurate for its repository (OP-d). Its citation 781 (the sharded `load_file`) is now line 796, and its citation 799 (the single-file `load_file`) is now the single-file path at line 820 (`load_single_file_tensors`, LMX-07). LMX-08 does not move them. Not changed here: DAM-07 is not in this plan's Files.
- **DAM-01 (`blocked_by` lists LMX-08 as part of its closure rule).** No content dependency.
- **LMX-01 and LMX-02 (wave 1, parallel).** LMX-01's checkpoint has no index (C-16). LMX-02 changes no file that LMX-08 changes (C-10).
- **MTC-01, MTC-04 and MTC-09.** They change `persist/model_persister.py`, `airllm_base.py` and `airllm_llama_mlx.py`, not `utils.py` (C-10). Their citations of `utils.py` lines stay valid because LMX-08 is line-neutral.
- **BMX units.** None depends on LMX-08 or changes `utils.py` (`units/README.md` line 185; OP2). `bonsai_mlx/source.py` calls `snapshot_download` itself (line 12) and is not affected. The BMX-17 unit text cites `utils.py` lines 876 to 887; that text is historical and is not changed.
- **MXP-06 and MXP-07 (CI).** They run the whole suite on Linux and on macOS. The new test file imports `airllm` at the top, the same as LMX-07's file. MXP-01's darwin rule ignores such files on a Mac without `mlx`, which is consistent with MXP-01.

## 9. Open points

- **OP-a (decided, simplest option).** L6 is a swap of the two blocks. A repository with a single `model.safetensors` and a `.bin` index still uses the `.bin` index (6.3). Changing that needs a unit change, not this one.
- **OP-b (for the owner).** Existing `splitted_model` directories are reused without a check of their source (C-8). After this change a split made from `.bin` shards before it stays so. No migration is planned; deleting the old split forces a new one.
- **OP-c (orchestrator).** The `units/README.md` row for `air_llm/airllm/utils.py` says "Different functions" (LMX-07 OP-a asked for the same fix). Not changed here.
- **OP-d (orchestrator).** DAM-07's "Why" names LMX-08 as changing "the index order" and cites lines 781 and 799, which are stale (section 8). The blocker is right; the text is not.
- **OP-e (for the owner).** `original/*` also keeps `original/tokenizer.model` and `original/params.json` out of the download. Tokenizer and config are read from the root (C-7), so a repository that keeps its tokenizer only under `original/` would lose it. No known Hub layout of that kind is in scope (A-4). The pattern is kept because the unit and the acceptance criterion name it.
- **OP-f (not run).** The real `snapshot_download` with the two new patterns is not exercised here (no network; C-6 is read from the installed hub). DAM-07 step 1 measures it on a Mac.
- **OP-g (not changed).** `torch.load` at lines 794 and 815 still uses the default `weights_only`, as LMX-07 OP-f notes. L6 reduces exposure only for a repository with both index kinds, which now load safetensors.
- **OP-h (not run).** No test was run (A-1); the sharded key check of A-2 is left to the tests of section 5.

## 10. Summary of checked and assumed

Checked by reading at `b20bb75`, re-checked by the reviser at `4648ae3`: the unit and its module, `units/README.md`, `plans/DECISIONS.md`, `plans/LMX-07.md` (done), the merged `utils.py` (lines 454 to 465, 583 to 627, 673 to 684, 738, 770 to 830, 854 to 931), `test_split_single_file.py`, the two limitations and review docs, DAM-07, the planned and draft plans that change or cite `utils.py` (MTC-01, LMX-02), and the installed `huggingface_hub` filter (C-1 to C-17). Not run: no test, probe or command beyond reads and greps. Assumed: section 2.2, A-1 to A-7.
