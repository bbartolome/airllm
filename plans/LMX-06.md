---
id: LMX-06
unit: units/LMX-06-constructor-checks-cleanup.md
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
based_on: 4fbdd0f
status: done
---

# LMX-06 — Plan: constructor checks and cleanup

This plan implements `units/LMX-06-constructor-checks-cleanup.md`. It changes three files: `air_llm/airllm/airllm_llama_mlx.py` (the import on line 17, a helper before the class, the constructor's default and checks, and the two `['layers']` sites in `model_generate`), `air_llm/tests/test_mlx_llama_generate.py` (one comment, five tests appended) and `air_llm/tests/test_mlx_import_regression.py` (one test appended). No other file changes. The plan is `linux-local` only. Its blocker LMX-05 is done (`plans/LMX-05.md`, `status: done`), and the tree was clean at planning time (HEAD `4fbdd0f`). At revision (HEAD `2273193`, which adds only this plan) `git diff 4fbdd0f HEAD -- air_llm` is empty, so every line number below is still current.

Main findings:

1. The unit's line numbers predate LMX-02 to LMX-05. The constructor is now at lines 314 to 317, the import at line 17, the layer sites at lines 434 and 524, the `find_or_create_local_splitted_path` call at lines 328 to 333. This plan uses the current lines, and the edits are anchored on content (section 2.1, C-5 and OP-1).
2. The unit's citation for the `sentencepiece` dependency is wrong. `air_llm/airllm/__init__.py` lines 17 to 20 do not mention it. The real other user is `air_llm/airllm/tokenization_baichuan.py` line 26. The decision to keep `setup.py` as it is still holds (section 1, D4).
3. A probe (C-9) confirms that `mlx` pads the list built by `tree_unflatten` with `{}` up to the index, so today `['layers'][il]` already returns the right layer for every shard the split writes. L10 is therefore a change of access with no change of result for real shards. The plan adds one test that pins this (section 5, extra test X1).
4. Compression is already refused on the Mac by the Bonsai class (`bonsai_mlx/model.py` lines 36 and 37) and the README says so (line 216). LMX-06 gives the Llama class the same behaviour and the same warning format.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | `device` defaults to `None`. A non-`None` `device` gives one `UserWarning` and has no effect. The default and the call with `device` keep working on a Mac. | Unit LMX-06, Scope L8 and Decisions bullet 1; `docs/apple-silicon-limitations.md` row L8 (line 131, "Reject or warn ... Set the MLX device default to `None`"); the device is used nowhere else in the class (grep, C-15) |
| D2 | `dtype` gives one `UserWarning` when not `None` and has no effect. The class keeps the stored dtype (float16, `mlx_model_persister.py` line 79). | Unit LMX-06, Scope L8; same as D1; `dtype` is accepted and unused (doc section 5.4, line 107; C-15) |
| D3 | `compression is not None` raises `ValueError` at the top of `__init__`, before any persister call, before `find_or_create_local_splitted_path`, and before the download. | Unit LMX-06, Scope P14 and Decisions bullet 2; `docs/apple-silicon-limitations.md` row P14 (line 260); `plans/DECISIONS.md` line 51 (MTC-OP3: compression on a Mac is rejected with a clear error); `units/MTC-04-compression-guard.md` line 24 (defers the MLX class to LMX-06) |
| D4 | The `sentencepiece` import (line 17) is removed. The dependency stays in `air_llm/setup.py` (line 38) and `requirements.txt` (line 8), because `air_llm/airllm/tokenization_baichuan.py` line 26 imports it. Neither file is changed. | Unit LMX-06, Decisions bullet 4 (the conclusion; its cited source is corrected here); `docs/apple-silicon-limitations.md` row L9 (line 132); `air_llm/tests/test_setup_requirements.py` line 16 lists the package (grep) |
| D5 | L10: a helper `_layer_weights(loaded, layer_index)` at module level, used at both `['layers']` sites. It returns the entry at `layer_index` when the list is long enough and that entry is non-empty; else the only non-empty entry (error if there is not exactly one); a dict keyed by `str(layer_index)` is read by key. | Unit LMX-06, Scope L10 (the rule), Decisions bullet 3 (L10 included although OPTIONAL in the doc); `docs/apple-silicon-limitations.md` row L10 (line 133); the `tree_unflatten` padding (probe C-9) |
| D6 | The two warning texts and the error text follow the Bonsai class: prefix `AirLLMLlamaMlx ignores <name>: ...` for the warnings, so a test can count them exactly. | Planner choice, to match `bonsai_mlx/model.py` line 45 (`AirLLMBonsaiMlx ignores {name}: the argument has no effect here`) and `tests/test_bonsai_model_init.py` lines 67 to 80 (the same filter by prefix) |
| D7 | Warnings use `stacklevel=2`, so the warning points at the caller. The compression check runs first, so a call with both `compression` and `device` raises without warning. | Planner choice |
| D8 | Not changed: `max_seq_len` and `prefetching` (accepted and unused); the decode-loop log lines 516 and 534 (`{il}` inside `for i in ...`, a stale index; these are the unit's "lines 430 and 448", doc section 5.5); the `record_memory` variable at line 312 (the unit's "line 231"). Lines 430 and 448 today are the prefill-loop logs, whose `{il}` is correct; they are not touched either. The L10 edits touch lines 432 to 435 and 523 to 524 only, so no out-of-scope line is edited. | Unit LMX-06, Out of scope; `docs/apple-silicon-limitations.md` sections 5.4 and 5.5 (no change ID); planner choice (simplest: no edit where the unit does not require one) |
| D9 | Behaviour changes are limited to the listed IDs. Greedy decoding, `temperature` unused, no EOS stop, the return type of `generate` (decoded `str`, OP7) and all tensor dtypes stay as they are. | `modules/llama-mlx.md`, "Cross-cutting decisions" bullet 3; `plans/DECISIONS.md` line 28 (OP7) |
| D10 | The helper and every new line use no `mlx` attribute at import time or outside the constructor and `model_generate`, so the mock path of `tests/test_mlx_rope_theta.py` still works. The rope test is run with `--noconftest`. | `modules/llama-mlx.md`, "Cross-cutting decisions" bullet 2; `air_llm/tests/test_mlx_rope_theta.py` lines 20 to 52 (mock) |
| D11 | The persister is chosen by platform. LMX-06 does not change how it is chosen. | `modules/llama-mlx.md`, "Cross-cutting decisions" bullet 1; `air_llm/airllm/persist/model_persister.py` lines 22 to 41 (read) |
| D12 | Every fix has a test that fails before the change, uses `build_tiny_llama` and `use_mlx_persister` when it builds a model, does not use the network, and writes only under `tmp_path`. Every new test that constructs `AirLLMLlamaMlx` does so through the `tiny_dir` fixture, which sets the persister global with `monkeypatch`; MTC-09's Decisions bullet 5 relies on this ("Tests of LMX-01 to LMX-06 already do"), because after MTC-09 the constructor calls `ModelPersister.require("mlx")`. | `modules/llama-mlx.md`, "Testing principles"; `units/MTC-09-mlx-llama-requires-mlx-persister.md`, Decisions bullet 5 |
| D16 | The names and the order of the `__init__` parameters do not change; only the default of `device` changes. `air_llm/tests/test_bonsai_model_init.py::test_signature_matches_llama_class` (line 103) compares the parameter names of the two classes and must stay green (Step 4). | `plans/BMX-13.md` lines 21 and 30 (the Bonsai signature copies the Llama names; "later changes to Llama defaults (LMX-06) do not affect it") |
| D13 | Chain order for the shared files: `airllm_llama_mlx.py` is LMX-05 (done), LMX-06, then MTC-09. `test_mlx_llama_generate.py` is LMX-01, 03, 04, 05 (all done), then LMX-06. `test_mlx_import_regression.py` is LMX-06 only. | `units/README.md` "Files that more than one unit changes" (lines 176, 179 and 180) |
| D14 | Test environment `linux-local`: command `T` from `air_llm/` with the venv `$HOME/.venvs/airllm-bonsai` (mlx 0.32.5). Nothing is installed. Output is kept out of the tree with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. | `units/README.md` "Test environments" and "The Linux venv"; probe and baseline run (C-9, C-10) |
| D15 | Helper placement: module level, after `_coerce_to_mlx_array` and before `class AirLLMLlamaMlx:`. The new tests import the helper inside the test function, so the module still imports in the red state of step 1 (no collection error). | Planner choice; the same local-import pattern as `_block0_output` (`tests/test_mlx_llama_generate.py` line 187) and the LMX-04 tests |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit file, read in full.** Front matter: `blocked_by: [LMX-05]`, `parallel_with` BMX-14, BMX-16, BMX-17 (wave 5, `units/README.md` line 152), `unblocks` DAM-01, DAM-06, MTC-09. Scope (L8, P14, L9, L10, tests), Out of scope, Decisions (4 bullets), 6 acceptance criteria, Files (3 entries). History (`git log -p`): three commits changed only `parallel_with` and `unblocks` (`26ba761`, `0dc4a50`, `a2a4339`). No revision note in the unit. Its Scope and criteria are unchanged since creation (`e725026`).
- **C-2 `modules/llama-mlx.md`, read in full** (70 lines): ordering, graph, J1, cross-cutting decisions (4 bullets), testing principles, out of scope.
- **C-3 `units/README.md`, read in full** (317 lines): modules, milestones, unit format, blocker notation, test environments, venv, phases, waves (lines 147 to 159; LMX-06 in wave 5, MTC-09 in wave 6), shared-file table (lines 161 to 181), critical path, verified facts V1 to V19, assumed facts, open points, traceability (L8, L9, L10, P14 to LMX-06, line 295).
- **C-4 `plans/DECISIONS.md`, read in full** (133 lines). No entry decides or changes an LMX-06 question. Entries used: OP2 (line 8, LMX off the critical path), OP7 (line 28), MTC-OP1 (line 49, one persister per process; the change touches the LMX file and fixes the order of MTC-09 after LMX-06), MTC-OP2 and MTC-OP3 (line 51). Line 68 records a link update in LMX-05 (to BMX-24's `parallel_with`), not in LMX-06.
- **C-5 `air_llm/airllm/airllm_llama_mlx.py`, read in full** (562 lines, HEAD `4fbdd0f`). Lines used by this plan:
  - line 6 `import inspect`; line 9 `import warnings`; line 17 `from sentencepiece import SentencePieceProcessor` (the only use of the name in the repository, grep, C-15); line 18 `from .persist import ModelPersister`.
  - lines 267 to 286 `_coerce_to_mlx_array` (line 286 is `return x`); line 289 `class AirLLMLlamaMlx:`.
  - lines 314 to 317 the `__init__` signature with `device="cuda:0"` at line 314 and `delete_original=False):` at line 317; line 318 blank; line 319 `self.hf_token = hf_token`.
  - lines 319 to 324 the attribute setup (`self.hf_token`, `set_layer_names_dict`, `test_nonlayered`, `show_memory_util`, `least_available`, `initial_available`); lines 325 to 327 blank.
  - lines 328 to 333 `self.model_local_path, self.checkpoint_path = find_or_create_local_splitted_path(` (the call MTC-09 precedes).
  - line 312 the `record_memory` print with the wrong variable (not changed).
  - lines 432 to 435 the prefill `l.update(...)`, with `['layers'][il]` at line 434; lines 522 to 524 the decode `l.update(...)`, with `['layers'][i]` at line 524.
  - lines 430, 448, 516, 534: the `{il}` log lines (not changed).
  - line 408 the comment and line 409 the mask cast (LMX-05, not changed).
- **C-6 Tests, read in full:** `air_llm/tests/test_mlx_llama_generate.py` (327 lines, 20 test functions; the last is `test_invalid_max_new_tokens` at lines 320 to 327; line 191 holds a comment that says the LMX-06 helper "does not exist yet", which this plan changes), `air_llm/tests/mlx_llama_fixtures.py` (89 lines; `build_tiny_llama` and `use_mlx_persister`; HF tensor names at lines 50 to 63), `air_llm/tests/test_mlx_input_types.py` (59 lines; 4 test methods), `air_llm/tests/test_mlx_import_regression.py` (12 lines, one test that reads `SOURCE` and checks lines starting with `from transformers import`). `air_llm/tests/test_mlx_rope_theta.py`: lines 8 to 12 and 20 to 52 (the mock) read; the rest not read, but its pass count (14) is recorded by the LMX-05 plan and reproduced in C-10.
- **C-7 Persister code, read in full:** `air_llm/airllm/persist/model_persister.py` (65 lines; `get_model_persister` lines 37 to 41; `require` lines 43 to 56; `_new_persister` lines 22 to 30), `air_llm/airllm/persist/mlx_model_persister.py` (113 lines; `persist_model` casts to float16 at line 79; `load_model` lines 91 to 110; `map_torch_to_mlx` lines 16 to 55, which strips `model.`; `tree_unflatten` at line 102).
- **C-8 `air_llm/airllm/utils.py`, read at these ranges:** lines 30 to 36 (`bitsandbytes_installed` flag); lines 487 to 530 (`check_space`, compression helpers; `.cuda()` at lines 527 and 537, so the `F3` failure is there); lines 583 to 600 (`split_and_save_layers`: the `assert bitsandbytes_installed` at line 590, the directory name `splitted_model.4bit` at line 591, `saving_path` at line 596); lines 822 to 842 (the layer state dict is the entries of the HF state dict whose owner is the layer, saved with their full names); lines 854 to 870 (`find_or_create_local_splitted_path` signature); lines 920 to 945 (the local path goes straight to `split_and_save_layers`).
- **C-9 Probe, mlx 0.32.5 `tree_unflatten` (ran).** From `/tmp` with `$HOME/.venvs/airllm-bonsai/bin/python -I -B`:
  - `tree_unflatten([('layers.5.attention.wq.weight', 1)])` gives `{'layers': [{}, {}, {}, {}, {}, {'attention': {'wq': {'weight': 1}}}]}`.
  - `tree_unflatten([('layers.1.attention.wq.weight', 1), ('layers.0.attention.wq.weight', 2)])` gives a list of two entries in index order.
  - The source is `mlx/utils.py` lines 226 to 243: the list branch pads with `{}` (`items.extend([{} for _ in range(i - len(items))])`), and a dict is returned only when some key is not an integer.
  - Consequence: for a shard written by the split (keys `model.layers.<i>.*`, C-8 lines 822 to 842; renamed by `map_torch_to_mlx`), `loaded["layers"][i]` is the layer. L10 changes access, not results.
- **C-10 Baseline run (ran, nothing written to the tree).** From `air_llm/`, `PYTHONDONTWRITEBYTECODE=1 $VENV/bin/python -m pytest -q -p no:cacheprovider` on `tests/test_mlx_llama_generate.py tests/test_mlx_input_types.py tests/test_mlx_import_regression.py`: 25 passed (20 + 4 + 1) in 20.18 s. On `tests/test_mlx_rope_theta.py --noconftest`: 14 passed, 1 warning. `git status --short` empty afterwards.
- **C-11 Docs, read:** `docs/apple-silicon-limitations.md` row F3 (line 46), section 5.4 (lines 100 to 108; `device`, `dtype`, `max_seq_len`, `prefetching` accepted but not used, line 107), section 5.5 (lines 110 to 115), section 6 rows L8 to L10 (lines 131 to 133), row P14 (line 260), section 9 item 4 (line 270). `README.md` line 216 says compression is not supported on the MLX backend. `docs/apple-silicon-review.md`: grep for `device`, `compression`, `sentencepiece` and the layer index; no LMX-06 content.
- **C-12 Downstream units, read:** `units/MTC-09-mlx-llama-requires-mlx-persister.md` in full (its `blocked_by` includes LMX-06; its Scope puts `ModelPersister.require("mlx")` before the split call, "line 247 today", and after the argument checks that LMX-06 adds). `units/DAM-06-llama-section-10-points.md` lines 1 to 40 (blocked by DAM-01 and LMX-06; Scope step 1 reads the cache dtypes after the prefill loop; step 3 builds through `AutoModel` with no `device`). `units/DAM-01-apple-host-and-suite.md` line 8 and line 20 (closure includes LMX-06). `units/DAM-07-llama-70b-split.md` (grep only: no LMX-06 dependency beyond LMX-08). `units/MTC-04-compression-guard.md` lines 19 to 39 (grep; the MLX class is LMX-06's). `units/MTC-05-*.md` and `plans/MTC-05.md` (grep: no compression wording in the unit).
- **C-13 Sibling class, read:** `air_llm/airllm/bonsai_mlx/model.py` lines 36 to 45 (compression `ValueError`; `UserWarning` with the prefix text) and `plans/BMX-13.md` line 21 (`device=None` for the Bonsai class, the same L8 rule). `air_llm/tests/test_bonsai_model_init.py` lines 53 to 80 (the exact-count filter by prefix).
- **C-14 `sentencepiece` users, checked:** `air_llm/setup.py` line 38 and `requirements.txt` line 8 (pin `sentencepiece==0.1.99`). `air_llm/airllm/tokenization_baichuan.py` line 26 (`import sentencepiece as spm`). `air_llm/airllm/__init__.py` lines 12 to 24 (read): no `sentencepiece` there, so the unit's citation of lines 17 to 20 is wrong. grep over `air_llm/airllm` finds only `tokenization_baichuan.py` and `airllm_llama_mlx.py`.
- **C-15 Uses of the names, grep over `air_llm/`:** `device` appears in `airllm_llama_mlx.py` only in the signature (line 314); `dtype` only in the signature (line 314); `SentencePieceProcessor` only at line 17; `['layers']` at lines 434 and 524 only; `bitsandbytes_installed` at `utils.py` lines 34 and 36 and the assert at line 590.
- **C-16 `bitsandbytes` in the venv:** `ls $HOME/.venvs/airllm-bonsai/lib/python3.12/site-packages | grep -i bitsandbytes` finds nothing. So on Linux the compression path reaches the assert at `utils.py` line 590 (see A-1).
- **C-17 Call site of the MLX class:** `air_llm/airllm/auto_model.py` line 134 `return AirLLMLlamaMlx(pretrained_model_name_or_path, *inputs, **kwargs)`: user keyword arguments pass through unchanged (so a `device=` or `compression=` given to `AutoModel` on a Mac reaches the new checks).
- **C-18 Other plans and statuses.** `plans/*.md` status (grep): every plan is `status: done`, except `plans/DECISIONS.md` and `plans/QUEUE.md` (not unit plans). There is no plan for MTC-09 and no draft or planned plan that touches `airllm_llama_mlx.py` or `test_mlx_llama_generate.py`. The plans of LMX-02, LMX-03, LMX-04 (headings), LMX-05 (read in full, the structure example) were checked for what they say about these files. `plans/QUEUE.md` line 37 (LMX-06, wave 5) and line 54 (MTC-09 needs LMX-06).

### 2.2 Assumed (not run)

- **A-1** Step 1 red state of AC 1: with `compression="4bit"` and no bitsandbytes, the constructor reaches `split_and_save_layers` and fails at the assert of `utils.py` line 590 (`AssertionError`), so `pytest.raises(ValueError)` fails. Read from C-8 and C-16; not run.
- **A-2** `warnings.catch_warnings(record=True)` with `simplefilter("always")` records the warnings raised in `__init__` (standard behaviour; not run).
- **A-3** No warning from transformers or the tokenizer starts with `AirLLMLlamaMlx ignores`, so the prefix filter counts only this class's warnings. By construction of the text; not run.
- **A-4** `AirLLMLlamaMlx(str(tiny_dir), device=...)` on the tiny checkpoint takes seconds (one small split, then cached by the `.mlx.done` markers). Not timed.
- **A-5** The hunks of LMX-06 and the statement MTC-09 adds do not overlap (section 7). Only one order occurs (MTC-09 is blocked by LMX-06), so this matters only for the anchor MTC-09's planner uses. Argued from the hunk positions (C-5), not run.
- **A-6** The whole-suite count of the tree (`T tests --deselect tests/test_automodel.py`) is not known to the planner; step 0 of the implementer records it.

## 3. Files to change

Exactly three files. The implementer changes no other file. The orchestrator commits by path.

1. `air_llm/airllm/airllm_llama_mlx.py` (changed, four hunks, all anchored on content; line numbers as at HEAD `4fbdd0f`):
   - H1: delete line 17 `from sentencepiece import SentencePieceProcessor`.
   - H2: insert the helper `_layer_weights` after line 288 (the two blank lines that follow `return x` of `_coerce_to_mlx_array` on line 286), followed by two blank lines and then `class AirLLMLlamaMlx:` (line 289).
   - H3: line 314 `device="cuda:0"` becomes `device=None`; insert the three checks after line 317 (`delete_original=False):`), before `self.hf_token = hf_token` (line 319).
   - H4: line 434 `...self.checkpoint_path)['layers'][il]` and line 524 `...self.checkpoint_path)['layers'][i])` are replaced by calls to the helper.
   - Not changed: lines 312, 328 to 333 (the `find_or_create` call, where MTC-09 will add its statement), 430, 448, 516, 534, `Attention`, `TransformerBlock`, `RMSNorm`, `sample`, the `generate` body, and every other line.
2. `air_llm/tests/test_mlx_llama_generate.py` (changed):
   - the comment at line 191 (`# ["layers"][0] is written directly, not through the LMX-06 helper, which does not exist yet`) becomes `# ["layers"][0] is read directly here, not through _layer_weights`; the code of `_block0_output` is unchanged;
   - five test functions appended after line 327: `test_compression_raises_before_split`, `test_device_and_dtype_warn`, `test_default_device_is_none`, `test_layer_weights_helper`, `test_layer_weights_matches_loaded_shard` (the last one is a plan addition, X1 in section 5).
3. `air_llm/tests/test_mlx_import_regression.py` (changed): one test function appended after line 12: `test_mlx_module_does_not_import_sentencepiece`. The existing test is unchanged.

## 4. Procedure

**Step 0. Start state.** `git status --short` prints nothing (other agents' files excepted; they are not touched). HEAD is the commit that holds this plan; `git diff 4fbdd0f HEAD -- air_llm` must print nothing (otherwise re-check the line numbers against the content anchors before editing). Set `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Record the baseline counts of C-10 (25 passed for the three files; 14 passed for `--noconftest`) and the whole-suite count `T tests --deselect tests/test_automodel.py`. Do not install anything.

**Step 1. Tests first.** Make the test edits, run them before the code change, and record the observed error text of each new test.

(a) In `air_llm/tests/test_mlx_llama_generate.py`, replace the comment on line 191 as in section 3, item 2.

(b) Append to `air_llm/tests/test_mlx_llama_generate.py`, after line 327:

```python
def test_compression_raises_before_split(tiny_dir):
    # P14: compression needs CUDA; the class refuses it before any split writes a shard
    with pytest.raises(ValueError):
        AirLLMLlamaMlx(str(tiny_dir), compression="4bit")
    assert not (tiny_dir / "splitted_model.4bit").exists()
    assert not (tiny_dir / "splitted_model").exists()


def test_device_and_dtype_warn(tiny_dir):
    # L8: device and dtype have no effect; each given argument gives one UserWarning, the defaults none
    import warnings

    def ignored_warnings(**kwargs):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            AirLLMLlamaMlx(str(tiny_dir), **kwargs)
        return [str(w.message) for w in caught
                if issubclass(w.category, UserWarning) and str(w.message).startswith("AirLLMLlamaMlx ignores")]

    device = ignored_warnings(device="cuda:0")
    assert len(device) == 1 and device[0].startswith("AirLLMLlamaMlx ignores device")
    dtype = ignored_warnings(dtype="float16")
    assert len(dtype) == 1 and dtype[0].startswith("AirLLMLlamaMlx ignores dtype")
    assert ignored_warnings() == []


def test_default_device_is_none():
    import inspect
    assert inspect.signature(AirLLMLlamaMlx.__init__).parameters["device"].default is None


def test_layer_weights_helper():
    from ..airllm.airllm_llama_mlx import _layer_weights
    assert _layer_weights({"layers": [{}, {"w": "B"}]}, 1) == {"w": "B"}
    assert _layer_weights({"layers": [{"w": "S"}]}, 5) == {"w": "S"}
    assert _layer_weights({"layers": {"3": {"w": "D"}}}, 3) == {"w": "D"}
    # an empty entry at the index falls back to the only non-empty entry
    assert _layer_weights({"layers": [{"w": "A"}, {}]}, 1) == {"w": "A"}


def test_layer_weights_matches_loaded_shard(tiny_dir):
    # X1 (plan addition): for a shard written by the split, the helper returns the entry that ["layers"][1] gives
    from ..airllm.airllm_llama_mlx import _layer_weights
    from ..airllm.persist import ModelPersister
    model = AirLLMLlamaMlx(str(tiny_dir))
    loaded = ModelPersister.get_model_persister().load_model("model.layers.1", model.checkpoint_path)
    assert _layer_weights(loaded, 1) is loaded["layers"][1]
```

(c) Append to `air_llm/tests/test_mlx_import_regression.py`, after line 12:

```python


def test_mlx_module_does_not_import_sentencepiece():
    # L9: the MLX module does not import SentencePieceProcessor
    source = SOURCE.read_text(encoding="utf-8")
    assert not [line for line in source.splitlines() if line.startswith("from sentencepiece import")]
```

Run `T tests/test_mlx_llama_generate.py tests/test_mlx_import_regression.py`. Expected red: `test_compression_raises_before_split` (AssertionError from `utils.py` line 590, A-1, or another exception that is not `ValueError`); `test_device_and_dtype_warn` (`assert 0 == 1`); `test_default_device_is_none` (`'cuda:0'` is not `None`); `test_layer_weights_helper` and `test_layer_weights_matches_loaded_shard` (`ImportError`: no `_layer_weights`); `test_mlx_module_does_not_import_sentencepiece` (the line 17 import is found). The 20 existing generate tests and the existing import test stay green.

**Step 2. Code.** In `air_llm/airllm/airllm_llama_mlx.py`:

(H1) Delete line 17, `from sentencepiece import SentencePieceProcessor`.

(H2) After `_coerce_to_mlx_array` (its `return x` is line 286; insert after the blank lines 287 and 288), insert the helper followed by two blank lines:

```python
def _layer_weights(loaded, layer_index):
    """The weights of one decoder layer from what load_model returned for its shard (L10).

    tree_unflatten makes a list padded with {} up to the largest index, so entry layer_index is
    the layer when the shard was written with the global layer index, as the split does. A dict
    keyed by the index as a string is read by key. Otherwise the list's only non-empty entry is used.
    """
    layers = loaded["layers"]
    if isinstance(layers, dict):
        return layers[str(layer_index)]
    if len(layers) > layer_index and layers[layer_index]:
        return layers[layer_index]
    non_empty = [entry for entry in layers if entry]
    if len(non_empty) != 1:
        raise ValueError(f"expected the weights of layer {layer_index}, found {len(non_empty)} non-empty entries")
    return non_empty[0]
```

(H3) In `AirLLMLlamaMlx.__init__`, change the default on line 314 from `device="cuda:0"` to `device=None`. Then insert, between line 317 and `self.hf_token = hf_token`:

```python
        # P14: the split calls .cuda() for compression, so refuse before any download or split
        if compression is not None:
            raise ValueError("AirLLMLlamaMlx does not support compression: the split needs CUDA (.cuda()). "
                             "Pass compression=None.")
        # L8: MLX chooses the device and keeps the stored dtype, so these arguments have no effect
        if device is not None:
            warnings.warn("AirLLMLlamaMlx ignores device: MLX chooses the device; the argument has no effect here",
                          UserWarning, stacklevel=2)
        if dtype is not None:
            warnings.warn("AirLLMLlamaMlx ignores dtype: the weights keep the dtype they were stored with; "
                          "the argument has no effect here", UserWarning, stacklevel=2)

```

(H4) In `model_generate`, the prefill loop (lines 432 to 435) becomes:

```python
            l.update(
                _layer_weights(ModelPersister.get_model_persister().load_model(f'{self.layer_names_dict["layer_prefix"]}.{il}',
                                                                     self.checkpoint_path), il)
            )
```

and the decode loop line 523 to 524 becomes:

```python
                    l.update(_layer_weights(ModelPersister.get_model_persister().load_model(f'{self.layer_names_dict["layer_prefix"]}.{i}',
                                                                             self.checkpoint_path), i))
```

The two `['layers']` subscripts are the only uses of that form. Nothing else in `model_generate` changes.

**Step 3. Green and the demo.** From `air_llm/`:
- `T tests/test_mlx_llama_generate.py` gives 25 passed.
- `T tests/test_mlx_import_regression.py` gives 2 passed.
- `T tests/test_mlx_input_types.py` gives 4 passed.
- `T tests/test_mlx_rope_theta.py --noconftest` gives 14 passed.
- The demo of the unit, `T tests/test_mlx_llama_generate.py tests/test_mlx_rope_theta.py tests/test_mlx_input_types.py -q`, passes with no failure and no skip.

**Step 4. Regression.** `T tests --deselect tests/test_automodel.py` gives the Step 0 result plus 6 new passing tests (5 appended to the generate file, 1 appended to the import file); no new failure. In particular `tests/test_bonsai_model_init.py::test_signature_matches_llama_class` still passes (D16). The generate file goes from 20 to 25 tests, the import file from 1 to 2.

**Step 5. Mutation (optional, as LMX-03 to LMX-05 did).** Each must make one test fail, then be reverted:
- remove the `compression` raise: `test_compression_raises_before_split` fails;
- make the device check unconditional (`if True:`): `test_device_and_dtype_warn` fails at the empty default call;
- replace `layers[layer_index]` in the helper by `layers[0]`: `test_layer_weights_helper` fails;
- restore the `from sentencepiece import` line: `test_mlx_module_does_not_import_sentencepiece` fails.

**Step 6. Tree.** `git status --short` lists exactly these three lines, and nothing else from this unit:

```
 M air_llm/airllm/airllm_llama_mlx.py
 M air_llm/tests/test_mlx_import_regression.py
 M air_llm/tests/test_mlx_llama_generate.py
```

No `__pycache__` or `.pytest_cache` may appear. The implementer does not commit.

## 5. One test for each acceptance criterion

All tests are `linux-local`. AC 2 counts the warnings whose text starts with `AirLLMLlamaMlx ignores`, all of category `UserWarning`: the constructor also runs `AutoConfig` and the split, whose libraries may emit their own `UserWarning`s, sometimes only on the first call; a count over all warnings would depend on them. The prefix count is exact for this class's warnings, and the test also asserts which argument each warning names. Counts: `test_mlx_llama_generate.py` 20 before, 25 after; `test_mlx_import_regression.py` 1 and 2; `test_mlx_input_types.py` 4 and 4; `test_mlx_rope_theta.py` 14 and 14.

| AC | Test | Before Step 2 | After Step 2 |
|---|---|---|---|
| 1 | `T tests/test_mlx_llama_generate.py::test_compression_raises_before_split` | fails: `AssertionError` from `utils.py` line 590 (A-1), not `ValueError` | passes: `ValueError` at the top of `__init__`; neither `splitted_model.4bit` nor `splitted_model` exists |
| 2 | `::test_device_and_dtype_warn` | fails: no warning, so the count is 0 | passes: one `device` warning, one `dtype` warning, none for the defaults |
| 3 | `::test_default_device_is_none` | fails: the default is `'cuda:0'` | passes: the default is `None` |
| 4 | `::test_layer_weights_helper` | fails: `ImportError` (no helper) | passes: the three cases of the criterion (list of 2 with index 1; list of 1 with index 5; dict `"3"` with index 3) and the empty-entry fallback |
| 5 | `T tests/test_mlx_import_regression.py::test_mlx_module_does_not_import_sentencepiece`, and the existing test of that file | new test fails (line 17 is present); the existing test passes | new test passes; the existing test still passes |
| 6 | `T tests/test_mlx_llama_generate.py` as a whole, and `T tests/test_mlx_rope_theta.py --noconftest` | 20 passed; 14 passed (C-10) | 25 passed; 14 passed |
| X1 (plan addition) | `::test_layer_weights_matches_loaded_shard` | fails: `ImportError` | passes: for the shard `model.layers.1` the helper returns the same object as `["layers"][1]` (C-9) |

## 6. Review parts

The change is small, so it has one part.

**Part 1: constructor checks, helper and cleanup.**
- Steps: Step 0 (baseline), Step 1 (tests and red run), Step 2 (code), Step 3 (green and demo), Step 4 (regression), Step 5 (mutation, optional), Step 6 (tree).
- Tests: AC 1 to AC 6 and X1 of section 5.
- The reviewer checks:
  - The diff of `airllm_llama_mlx.py` has the four hunks H1 to H4 and nothing else; line 312, the `find_or_create` call (328 to 333) and the log lines 430, 448, 516, 534 are unchanged.
  - The compression check comes before any other statement of the constructor body, and no `require`, split or download runs before it.
  - The device and dtype warnings carry the prefix `AirLLMLlamaMlx ignores`, and no warning is raised for the defaults.
  - `_layer_weights` uses no `mlx` attribute and adds no import; the mock path of `test_mlx_rope_theta.py --noconftest` passes.
  - The new tests import the helper inside their functions, and no test writes outside `tmp_path`. Every new test that constructs `AirLLMLlamaMlx` uses the `tiny_dir` fixture (D12, needed by MTC-09).
  - The `__init__` signature differs only in the default of `device` (D16).
  - `git status --short` shows exactly the three files.

## 7. Agreement with the other units

**Shared file `air_llm/airllm/airllm_llama_mlx.py`: the chain is LMX-05 (done), LMX-06 (this plan), MTC-09 (unit only).** `units/README.md` line 176 and MTC-09's `blocked_by` make LMX-06 a blocker of MTC-09, so only one order occurs: MTC-09 edits the file as LMX-06 leaves it. The hunks do not overlap:

- LMX-06 changes: line 17 (H1); the helper after line 288 (H2); line 314 and the checks inserted after line 317 (H3); lines 434 and 524 (H4).
- MTC-09 changes: one statement `ModelPersister.require("mlx")` inserted after the `initial_available` line (324) and the blank lines 325 to 327, before the `find_or_create_local_splitted_path` call (line 328). Its test is a new file.
- Between H3 and MTC-09 lie the unchanged lines 319 to 324 (`self.hf_token` to `self.initial_available`). Between H2 and H3 lie the unchanged lines 289 to 317 (the class header, the methods up to the signature). (A-5). After both units the constructor runs the compression check first, then the two warnings, then the attribute setup, then `require("mlx")`, then the split. This is the order MTC-09's Scope asks for ("before `find_or_create_local_splitted_path` ... and after the argument checks that LMX-06 adds"). MTC-09's tests construct `AirLLMLlamaMlx("x")` with every default, so they meet neither the `ValueError` nor a warning.
- MTC-09's Decisions bullet 5 says the tests of LMX-01 to LMX-06 set the persister global with `monkeypatch` before they construct the class. This plan keeps that true: each new constructing test uses `tiny_dir` (D12), and `test_default_device_is_none` and `test_layer_weights_helper` construct nothing.
- For MTC-09's future planner: its unit's "line 247 today" is stale (the call is at line 328 now, and LMX-06 moves it). Anchor on the text of the call, not on the number.

**Shared file `air_llm/tests/test_mlx_llama_generate.py`: the chain is LMX-01, 03, 04, 05 (all done), then LMX-06.** LMX-06 changes one comment (line 191, in `_block0_output`) and appends five tests after line 327. Both edits are at the end or in a comment that no other unit touches, so either order merges cleanly. The tests of LMX-01 to LMX-05 compare ids, shapes and dtypes and do not depend on the default device or the helper; `_block0_output` keeps its own `["layers"][0]` read, so it does not test the code it would use.

**Shared file `air_llm/tests/test_mlx_import_regression.py`: LMX-06 only** (`units/README.md` line 179). Nothing else to agree on.

**MTC-04 (done) and the MLX class.** `units/MTC-04-compression-guard.md` line 24 says the MLX class is LMX-06's (P14). MTC-04 changes `airllm_base.py` only, so the two checks do not meet.

**MTC-05 (done) and `AutoModel`.** `air_llm/airllm/auto_model.py` line 134 passes user keyword arguments to `AirLLMLlamaMlx` unchanged (C-17). With LMX-06, a `device=` argument on a Mac gives the warning and a `compression=` argument gives the `ValueError` before any download. MTC-05's unit names neither, so nothing in it has to change.

**BMX-13 (done, same rule for the Bonsai class).** `plans/BMX-13.md` line 21 and `bonsai_mlx/model.py` lines 36 to 45 use the same rules: `device=None`, compression `ValueError`, one warning per ignored argument, prefix text. LMX-06 uses the same wording pattern, so the two classes read alike. No file is shared (`units/README.md` line 185). `tests/test_bonsai_model_init.py::test_signature_matches_llama_class` reads the Llama signature; LMX-06 keeps its names and order (D16).

**DAM-06 (deferred, after LMX-06).** Its Scope step 1 reads the cache dtypes after the prefill loop of `model_generate`, which LMX-06 does not change; its step 3 calls `AutoModel` without `device`. DAM-06 needs no edit.

**DAM-01 (deferred closure).** It lists LMX-06 among the terminal units (`units/DAM-01-apple-host-and-suite.md` lines 8 and 20). Nothing to change.

**Docs.** `docs/apple-silicon-limitations.md` and `README.md` are not in the Files list. The README line 216 already says compression is not supported on MLX. The doc rows L8, L9, L10 and P14 stay as the requirement list (they are not edited by any unit).

**`plans/DECISIONS.md`.** No change. The decisions of this plan come from the unit, the doc rows, the module, MTC-OP3 and the done units; none needed a new Navigator decision.

## 8. Open points

- **OP-1. Stale line numbers in the unit.** The unit's constructor lines 233 to 236 (now 314 to 317), `find_or_create` at line 247 (now 328), compression at line 249 (now 330), import at line 13 (now 17), `record_memory` at line 231 (now 312), layer sites at lines 348 and 438 (now 434 and 524) all predate LMX-02 to LMX-05. This plan uses the current lines (C-5). The planner does not edit units; the orchestrator may correct the unit's numbers, as it did for LMX-05 (`plans/LMX-05.md` OP-1). The unit's `persist/mlx_model_persister.py` line 102 is still correct.
- **OP-2. Wrong citation of the `sentencepiece` users.** The unit cites `air_llm/airllm/__init__.py` lines 17 to 20 (C-14). The decision (keep the dependency, D4) stands, with the correct source `air_llm/airllm/tokenization_baichuan.py` line 26. The orchestrator may correct the unit's sentence; the implementer must not touch `setup.py` or `requirements.txt`, which are not in the Files list.
- **OP-3. Log lines and `record_memory` left as they are.** The stale `{il}` in the decode-loop log lines 516 and 534 and the wrong variable at line 312 are doc section 5.5 items with no change ID. The unit's "lines 430 and 448" are today's 516 and 534 (today's 430 and 448 are the correct prefill logs). The unit allows fixing them only if the L10 edit touches them; it does not (H4 touches 432 to 435 and 523 to 524). Decided: not changed (D8). The owner may ask for them in a later unit.
- **OP-4. L10 changes no result for real shards.** The probe (C-9) shows the list padding, so the old access already returned the right layer. The unit's Why says "picks a layer ... by list position" as a fault; the fault is in the access rule, not in a result that a test can show. Decided: the helper is implemented as the unit asks, its red state is `ImportError`, and X1 pins that the helper returns the same object as the old access on a real shard (D5, X1).
- **OP-5. Exact wording of the messages.** The unit gives no text. The plan uses the Bonsai pattern (D6). A later unit may change the text; the tests count by prefix (`AirLLMLlamaMlx ignores device`, `AirLLMLlamaMlx ignores dtype`), so the wording after the prefix is free.
- **OP-6. The `dtype` message says the weights keep their stored dtype.** Checked: the class never uses `dtype` (C-15), and the split stores float16 (`mlx_model_persister.py` line 79). If the class ever reads `dtype`, the text must change with it.
- **OP-7. Extra assertion in AC 1.** The plan also asserts that `splitted_model` (without the suffix) does not exist. The unit names only `splitted_model.4bit`. Added because the constructor refusing compression must refuse before any split, whatever the directory name. Harmless if the implementer disagrees; then drop the one line.
- **OP-8. Whole-suite count.** Not run by the planner (A-6). Step 0 records it; the orchestrator checks that Step 4 shows no new failure.

## 9. Summary of checked and assumed

Checked by reading: the unit (C-1), the module (C-2), the units README in full (C-3), DECISIONS in full (C-4), `airllm_llama_mlx.py` in full (C-5), the four test files and the fixtures (C-6), the persister files (C-7), the `utils.py` ranges of C-8, the downstream and sibling units (C-12, C-13), the docs (C-11), the `sentencepiece` users (C-14), the name uses by grep (C-15), the venv check for bitsandbytes (C-16), the `AutoModel` call (C-17), the plan statuses (C-18).

Checked by running: the `tree_unflatten` behaviour of mlx 0.32.5 from `/tmp` with `-I -B` (C-9, nothing written to the tree); the baseline of the three generate, input and import test files (25 passed) and of the rope file with `--noconftest` (14 passed) from `air_llm/` with `-p no:cacheprovider` and `PYTHONDONTWRITEBYTECODE=1` (C-10); `git status` clean after each run.

Assumed: A-1 to A-6 (section 2.2).

## 10. Revision (Opus, 2026-12-01)

Each statement was compared with the unit, the module, `plans/DECISIONS.md` and the code at HEAD `2273193` (code identical to `4fbdd0f`). The line numbers of C-5 and the `tree_unflatten` padding of C-9 were re-checked (the probe was re-run from `/tmp` with `-I -B`). Corrections: D8 and OP-3 (which `{il}` log lines are stale: 516 and 534, not 430 and 448); Step 0 (HEAD); D12 and section 7 (the `tiny_dir` rule that MTC-09 relies on); D16, Step 4 and section 7 (the Bonsai signature test); A-5 and section 7 (one merge order only); section 5 (why AC 2 counts by prefix). No unit was changed.

## Review result

Sonnet reviewer, Part 1: APPROVED (patch id c479bacfe63bc372ad9ca0649782515c9b2b452c, code commit 2fc810d). Generate 25, import 2, input types 4, rope --noconftest 14 passed; whole suite `tests --deselect tests/test_automodel.py`: 327 passed, 10 skipped, 3 deselected. Mutation step 5 not run (optional).
