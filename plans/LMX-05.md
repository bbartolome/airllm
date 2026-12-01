---
id: LMX-05
unit: units/LMX-05-generate-input-handling.md
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
based_on: 6855574
status: draft
---

# LMX-05 — Plan: mask dtype, 1-D input, max_new_tokens default

This plan implements `units/LMX-05-generate-input-handling.md`. It changes three files: `air_llm/airllm/airllm_llama_mlx.py` (one import, `_coerce_to_mlx_array`, the head of `generate`, one line moved in `model_generate`), `air_llm/tests/test_mlx_llama_generate.py` (one test replaced in place, five tests and three helpers appended) and `air_llm/tests/test_mlx_input_types.py` (one test added to the class). No other file changes. The plan is `linux-local` only. Its blocker LMX-04 is done (`plans/LMX-04.md`, `status: done`), and the tree is clean at planning time.

Main findings:

1. The unit's line numbers predate LMX-01 to LMX-04. The three faults are now at: the mask creation on line 383 (unchanged), the mask cast on line 391 (moved to after the embedding update on line 397), `_coerce_to_mlx_array` on lines 266 to 279, and `generate` on lines 364 to 376. The edits below are anchored on content.
2. A probe on copies of the package outside the repository confirms L3 and the fix (section 2.1, C-8). Today the prefill mask is float32 in both layers, and layer 1 receives a float32 residual and a float32 cache. With the cast moved after the update, the mask, the residual and the cache keys of both layers are float16.
3. The unit's 1-D check compares generated strings. With this vocabulary every decoded string is `""` (LMX-01 plan, C-8), so that equality alone proves nothing. The test also compares the token ids that `model_generate` yields, as the LMX-01 plan asks (its D10 and its note on LMX-05).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | L3 is solved by the order of two statements. The mask creation (line 383) stays. The cast `mask = mask.astype(self.tok_embeddings.weight.dtype)` (line 391) moves to directly after `self.tok_embeddings.update(update_weights['tok_embeddings'])` (line 397). No weight is stored differently. | Unit LMX-05, Decisions bullet 1 and Scope L3; `modules/llama-mlx.md`, "Cross-cutting decisions" bullet 4 (weights stay float16) |
| D2 | L4 is fixed in `_coerce_to_mlx_array`, after the conversion: a one-dimensional array gets a leading batch axis. Any rank other than 1 and 2 raises `ValueError`. The 0-D case is not named by the unit; it is the same fault class (it would fail later with an `IndexError` at `x.shape[1]`), and one condition covers it. | Unit LMX-05, Scope L4 and Decisions bullet 3 ("fix site"); planner choice for the 0-D case |
| D3 | The early `return x` for an `mx.array` is removed, so a one-dimensional `mx.array` also gets the axis. A two-dimensional `mx.array` is returned as the same object, which keeps `test_existing_mlx_array_is_reused` true. | Unit LMX-05, Scope L4 ("after the conversion"); `air_llm/tests/test_mlx_input_types.py` lines 29 to 36 (read) |
| D4 | The default is `max_new_tokens=20`. It is the value the README quick start passes. | Unit LMX-05, Decisions bullet 2; `README.md` line 134 (CHECKED, `max_new_tokens=20,`) |
| D5 | The check is `isinstance(v, numbers.Integral) and not isinstance(v, bool) and v >= 1`, with the message wording of the Bonsai class. A numpy integer is accepted; `True`, `0`, `-1`, `None`, `2.5` and `"3"` are refused. | Unit LMX-05, Scope L11 ("a value that is not an int >= 1"); `air_llm/airllm/bonsai_mlx/model.py` lines 121 to 123 (read, the same rule in the other class) |
| D6 | The check runs first in `generate`, before any coercion and before the loop. `model_generate` is a generator (`def` on line 378, first `yield` on line 473), so no persister call runs before the first `next()`. The `ValueError` therefore comes before any shard is read. | Unit LMX-05, AC 6 ("no shard was read"); reading of `airllm_llama_mlx.py` lines 364 to 378 and 473 |
| D7 | Batch size above 1 gets a one-line guard in `generate`, after the coercion: `if x.shape[0] != 1: raise ValueError`. The unit allows it "only if that costs one line in generate", and it does. Without it, batch 2 runs the whole prefill and the first decode and fails only at `t.item()` in the final decode step. | Unit LMX-05, Out of scope bullet 1; planner choice (the simpler option that the unit allows) |
| D8 | The one-dimensional test compares the generated text (as AC 3 says) and also the token ids and the shape of `x` that reach `model_generate`. | Unit LMX-05, AC 3; `plans/LMX-01.md`, D10 and its downstream note on LMX-05 (line 188) |
| D9 | The mask and residual tests wrap `TransformerBlock.__call__` on the class with `monkeypatch`. The wrapper records the dtype of `x`, the dtype of the mask, the dtype of the cache keys, and whether the output is finite. The cache check implements the expectation of DAM-06 step 1 on Linux. | Unit LMX-05, Decisions bullet 4 (the wrapper); `units/DAM-06-llama-section-10-points.md` line 20 ("expected after LMX-05: both float16"); probe C-8 (the wrapper records the values) |
| D10 | `test_missing_max_new_tokens_raises_today` is replaced in place by `test_default_max_new_tokens`, by name, as LMX-01 planned. | `plans/LMX-01.md`, D8; `units/README.md` line 180 |
| D11 | Not changed: greedy decoding (`temperature` stays unused), no EOS stop, the unused `max_new_tokens=None` parameter of `model_generate`, the return type (`generate` still returns the decoded `str`). | `modules/llama-mlx.md`, "Cross-cutting decisions" bullet 2; `plans/DECISIONS.md`, OP7 (line 28) |
| D12 | The `numbers` import goes after `import math` (line 7). No other unit adds it. | Planner choice; `air_llm/airllm/airllm_llama_mlx.py` lines 2 to 8 (read) |
| D13 | Test environment `linux-local`, command T from `air_llm/` with the venv `$HOME/.venvs/airllm-bonsai`. Nothing is installed. The mock path of `tests/test_mlx_rope_theta.py` is not touched: no new `mlx` attribute is used at import time, and the rope test never calls `_coerce_to_mlx_array` or `generate`. | `units/README.md`, "Test environments" and "The Linux venv"; `modules/llama-mlx.md`, "Cross-cutting decisions" bullet 2 |
| D14 | Chain order: `airllm_llama_mlx.py` is LMX-04 (done), LMX-05, LMX-06, MTC-09. `test_mlx_input_types.py` is MXP-01 (done), then LMX-05. `test_mlx_llama_generate.py` is LMX-01, LMX-03, LMX-04 (all done), LMX-05, LMX-06. | `units/README.md` lines 176, 178 and 180 |
| D15 | The unit's `parallel_with` (BMX-11, BMX-13, BMX-24) shares no file with this unit. Each of the three lists LMX-05 back. | `units/README.md` line 151 (wave 4); `units/BMX-11-decoder-layer-and-cache.md` line 9, `units/BMX-13-model-class-constructor.md` line 9, `units/BMX-24-package-exports-resolve.md` line 9 (read by grep) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit file, read in full.** Front matter: `blocked_by: [LMX-04]`, `unblocks: [LMX-06]`, `parallel_with` BMX-11, BMX-13 and BMX-24. Scope (L3, L4, L11), Out of scope (batch size, EOS stop, temperature), Decisions (4 bullets), 7 acceptance criteria, Files (3 entries). The unit's line numbers (L3 "lines 315 to 317" and "line 323"; L4 "lines 192 to 205"; L11 "lines 290 and 297") are stale (OP-1). The unit's history has three commits (`e725026`, `a2a4339`, `cd47bf9`). `a2a4339` and `cd47bf9` change only `parallel_with` (`git show`). The unit has no revision note.
- **C-2 `modules/llama-mlx.md`, read in full.** Ordering and graph (lines 5 to 21), J1 (lines 30 to 49), cross-cutting decisions (lines 53 to 57), testing principles (lines 59 to 63), out of scope (lines 65 to 69).
- **C-3 `units/README.md`, read.** Wave 4 (line 151), phase `phase:llama-fixes` (line 133), the shared-file rows for the three files (lines 176, 178, 180), the traceability row for L3, L4 and L11 (line 294), the test environments and the venv (lines 74 to 115).
- **C-4 `plans/DECISIONS.md`, searched for LMX-05, LMX-04, S2, OP1, OP2, OP7, OP10 and "Unit changes".** No entry decides a question of LMX-05. OP2 (lines 8 and 9) names the one shared file with MXP-01, `test_mlx_input_types.py`, in waves 0 and 4. OP7 (line 28) says `generate` returns the decoded `str`. OP10 (line 23) is the batch rule of the Bonsai class. Line 68 records the link update of the LMX-05 unit (BMX-24, commit `cd47bf9`).
- **C-5 `air_llm/airllm/airllm_llama_mlx.py`, current state, read in full (HEAD `6855574`).** `import math` line 7; `from sentencepiece import SentencePieceProcessor` line 16 (LMX-06 removes it); `ModelArgs` lines 25 to 39; `llama3_rope_inv_freqs` and `_rope_scaling_from_config` lines 59 to 101 (LMX-03); `get_model_args_from_config` lines 103 to 139; `Attention.__init__` lines 156 to 183; `_coerce_to_mlx_array` lines 266 to 279; `AirLLMLlamaMlx.__init__` starts line 307 (LMX-06 changes it; MTC-09 adds one line); `generate` lines 364 to 376; `model_generate` starts line 378; mask creation line 383; the cast line 391; `self.tok_embeddings.update(...)` line 397; the layer loads `['layers'][il]` line 422 and `['layers'][i]` line 512 (LMX-06 changes both). No caller of `_coerce_to_mlx_array` exists in the repository outside this file and its test (grep over the whole repository).
- **C-6 Test files, read in full.** `air_llm/tests/test_mlx_llama_generate.py` (240 lines, 16 tests: six from LMX-01 at lines 40 to 82, with `test_missing_max_new_tokens_raises_today` at lines 70 to 74; six from LMX-03 at lines 85 to 162; four from LMX-04 at lines 165 to 240). `air_llm/tests/test_mlx_input_types.py` (51 lines, class at line 15 with 3 tests, `if __name__` at line 49). `air_llm/tests/mlx_llama_fixtures.py` (read; `build_tiny_llama`, `use_mlx_persister`; not changed by this unit).
- **C-7 Baseline run (ran, nothing written to the repository).** From `air_llm/`, `T tests/test_mlx_llama_generate.py tests/test_mlx_input_types.py tests/test_mlx_rope_theta.py`: 33 passed (16 + 3 + 14), 2 subtests passed. `T tests/test_mlx_rope_theta.py --noconftest`: 14 passed. `git status --short` empty afterwards.
- **C-8 Probe of the L3 fault and the fix (ran in `/tmp`, copies of the `airllm/` package, removed afterwards).** A tiny checkpoint built with `build_tiny_llama`, the MLX persister set on the module global, one prefill token (`model_generate` with `mx.array([[1, 3, 4]])`, `islice(..., 1)`), a wrapper on `TransformerBlock.__call__`. Unmodified copy: the mask is `float32` in both layers; `x` entering layer 0 is `float16`; `x` entering layer 1 is `float32`; the layer-1 cache keys are `float32`. Copy with the cast moved after the update: the mask is `float16` in both layers; `x` is `float16` in both layers; the cache keys are `float16` in both layers. The wrapper works when assigned on the class. It runs with the real `airllm` package, not a mock.
- **C-9 mlx facts (ran).** `nn.MultiHeadAttention.create_additive_causal_mask(3)` returns `float32`. A fresh `nn.Embedding(128, 64).weight` is `float32`. `mx.array(np.array([1, 3, 4]))` is one-dimensional and `int64`.
- **C-10 Persister, read.** `air_llm/airllm/persist/mlx_model_persister.py` line 79: `persist_model` casts every tensor to `float16`, so the loaded embedding is `float16`. `air_llm/airllm/persist/model_persister.py` line 3 holds the global `model_persister`, and `get_model_persister` returns it when it is set (lines 1 to 40, read).
- **C-11 Bonsai validation, read.** `air_llm/airllm/bonsai_mlx/model.py` lines 121 to 123: `numbers.Integral`, `bool` refused, `>= 1`, message `max_new_tokens must be an int >= 1, found {max_new_tokens!r}`. The rule of D5 is the same.
- **C-12 Quick start, read.** `README.md` lines 134 to 139: `max_new_tokens=20,` in the example.
- **C-13 Downstream units, read.** `units/LMX-06-constructor-checks-cleanup.md` in full (constructor, `sentencepiece` import, `_layer_weights` at the two `['layers']` sites, its Demo on line 43 asks for "a 1-D prompt and without `max_new_tokens`"). `units/MTC-09-mlx-llama-requires-mlx-persister.md` in full (one `require("mlx")` in the constructor, before the split). `units/DAM-06-llama-section-10-points.md` lines 1 to 30 (step 1: cache dtypes, "expected after LMX-05: both float16"). `parallel_with` lines of BMX-11, BMX-13 and BMX-24 (read by grep, D15).
- **C-14 Other plans.** `plans/*.md` with a status other than `done`: only `plans/BMX-22.md` (`blocked`), which names none of the three files (grep). No draft or planned plan of another unit changes them. The plans of LMX-01 (D8 line 27, D10 line 29, the note on LMX-05 at line 188), LMX-02 (line 221), LMX-03 (line 303), LMX-04 (section 7, line 182) and MXP-08 (line 205) were read for what they say about LMX-05. `plans/MXP-01.md` (D9 and D10, line 260) names LMX-05 for `test_mlx_input_types.py`.
- **C-15 Tree.** HEAD `6855574`; `git status --short` is empty at planning time.

### 2.2 Assumed (not run)

- **A-1** The implementer's run gives the red states of section 5 for AC 3, AC 4, AC 5 (the default case), AC 6 and the batch test. Only the mask and residual failures were probed (C-8), and the others are read from the code (the `IndexError` at line 383, the `TypeError` at line 371 that the existing test pins, and the `.item()` failure of batch 2).
- **A-2** `mx.isfinite` exists in mlx 0.32.5 (used by the residual test). Not probed.
- **A-3** The whole-suite counts of Step 0 are not known to the planner. Step 0 records them.
- **A-4** `numbers.Integral` accepts numpy integers (numpy registers them). Not probed.
- **A-5** The batch-2 input fails only at `t.item()` after the full decode. Read from the code, not run.

## 3. Files to change

Exactly three files. The implementer changes no other file. The orchestrator commits by path.

1. `air_llm/airllm/airllm_llama_mlx.py` (changed, four places):
   - (a) `import numbers` after `import math` (line 7).
   - (b) `_coerce_to_mlx_array` (lines 266 to 279) gets the body of step 2 (b).
   - (c) The head of `generate` (lines 364 to 366) gets the default, the check and the batch guard. The loop and the `return` are unchanged.
   - (d) In `model_generate`, the line `mask = mask.astype(self.tok_embeddings.weight.dtype)` (line 391) is deleted and re-inserted after `self.tok_embeddings.update(update_weights['tok_embeddings'])` (line 397).
   - Not changed: the mask creation (line 383), the constructor (lines 307 to 339), the `['layers']` sites (lines 422 and 512), `TransformerBlock`, `Attention`, `FeedForward`, `RMSNorm`, `sample`.
2. `air_llm/tests/test_mlx_llama_generate.py` (changed):
   - (a) In place, lines 70 to 74: `test_missing_max_new_tokens_raises_today` is replaced by `test_default_max_new_tokens` (step 1).
   - (b) Appended after line 240: three helpers `_counted_loads`, `_recorded_generate` and `_prefill_records`, and five tests `test_mask_has_weight_dtype`, `test_residual_stream_stays_float16`, `test_one_dimensional_input`, `test_invalid_max_new_tokens`, `test_batch_above_one_raises`.
   - The file's top lines (imports, `PROMPT`, `SPLIT_FILES`, `LLAMA3_SCALING`, `tiny_dir`, `_ids`, the LMX-03 and LMX-04 helpers) are not changed.
3. `air_llm/tests/test_mlx_input_types.py` (changed): one method `test_rank_one_gets_batch_axis_and_other_ranks_raise` added to `TestMlxInputTypes`, after `test_python_sequence_is_converted` (lines 38 to 46) and before `if __name__` (line 49). The skip condition of MXP-01 is not changed.

## 4. Procedure

**Step 0. Start state.** `git status --short` prints nothing except other agents' files, which are not touched. `plans/LMX-04.md` says `status: done`. Set `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Record the three baseline counts of C-7 (33 passed for the three files, 14 passed for `--noconftest`) and the whole-suite count `T tests --deselect tests/test_automodel.py` (not run by the planner). Do not install anything.

**Step 1. Tests first.** Make the test edits, then run them before the code change. Expect the failures of section 5. Record the observed error text of each.

(a) In `test_mlx_llama_generate.py`, replace lines 70 to 74 (the `test_missing_max_new_tokens_raises_today` function and its comment) with:

```python
def test_default_max_new_tokens(tiny_dir):
    # L11: without max_new_tokens the default is 20, the README quick-start value
    model = AirLLMLlamaMlx(str(tiny_dir))
    calls = _recorded_generate(model)
    assert isinstance(model.generate(PROMPT), str)
    assert len(calls[0][1]) == 20
```

(b) Append to `test_mlx_llama_generate.py`, after `test_tiny_model_with_bias_generates` (line 240):

```python
def _counted_loads(monkeypatch):
    """Count the calls to the persister's load_model from now on (a shard read)."""
    from ..airllm.persist import ModelPersister
    persister = ModelPersister.get_model_persister()
    loads = []
    original = persister.load_model

    def counting(*args, **kwargs):
        loads.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(persister, "load_model", counting)
    return loads


def _recorded_generate(model):
    """Wrap model.model_generate. Each call appends (shape of x, token ids yielded) to the list returned."""
    calls = []
    original = model.model_generate

    def wrapper(x, **kwargs):
        ids = []
        calls.append((tuple(x.shape), ids))
        for tok in original(x, **kwargs):
            ids.append(int(tok.item()))
            yield tok

    model.model_generate = wrapper
    return calls


def _prefill_records(model, monkeypatch):
    """One prefill token. Per layer call: dtype of x, dtype of the mask, dtype of the cache keys, finiteness."""
    from ..airllm.airllm_llama_mlx import TransformerBlock
    records = []
    original = TransformerBlock.__call__

    def wrapper(self, x, mask=None, cache=None):
        out, c = original(self, x, mask=mask, cache=cache)
        records.append({"x": x.dtype, "mask": None if mask is None else mask.dtype,
                        "cache": c[0].dtype, "finite": bool(mx.isfinite(out).all().item())})
        return out, c

    monkeypatch.setattr(TransformerBlock, "__call__", wrapper)
    list(itertools.islice(model.model_generate(mx.array([[1, 3, 4]])), 1))
    return records


def test_mask_has_weight_dtype(tiny_dir, monkeypatch):
    # L3: the prefill mask has the dtype of the loaded embedding (float16), not the default float32
    records = _prefill_records(AirLLMLlamaMlx(str(tiny_dir)), monkeypatch)
    masks = [r["mask"] for r in records if r["mask"] is not None]
    assert len(masks) == 2
    assert all(m == mx.float16 for m in masks)


def test_residual_stream_stays_float16(tiny_dir, monkeypatch):
    # L3: x entering layer 1 is float16; the cache of every layer is float16 (DAM-06 step 1)
    records = _prefill_records(AirLLMLlamaMlx(str(tiny_dir)), monkeypatch)
    assert records[1]["x"] == mx.float16
    assert [r["cache"] for r in records] == [mx.float16, mx.float16]
    assert all(r["finite"] for r in records)


def test_one_dimensional_input(tiny_dir):
    # L4: a 1-D prompt is one row; the text and the ids equal those of the 2-D prompt
    model = AirLLMLlamaMlx(str(tiny_dir))
    calls = _recorded_generate(model)
    text_1d = model.generate(np.array([1, 3, 4]), max_new_tokens=3)
    text_2d = model.generate(np.array([[1, 3, 4]]), max_new_tokens=3)
    assert text_1d == text_2d
    (shape_1d, ids_1d), (shape_2d, ids_2d) = calls
    assert shape_1d == shape_2d == (1, 3)
    assert ids_1d == ids_2d and len(ids_1d) == 3


def test_invalid_max_new_tokens(tiny_dir, monkeypatch):
    # L11: a value that is not an int >= 1 raises ValueError before any shard is read
    model = AirLLMLlamaMlx(str(tiny_dir))
    loads = _counted_loads(monkeypatch)
    for bad in (0, -1, None, True, 2.5, "3"):
        with pytest.raises(ValueError):
            model.generate(PROMPT, max_new_tokens=bad)
    assert loads == []


def test_batch_above_one_raises(tiny_dir, monkeypatch):
    # Batch size 1 only (unit Out of scope): the ValueError comes before any shard is read
    model = AirLLMLlamaMlx(str(tiny_dir))
    loads = _counted_loads(monkeypatch)
    with pytest.raises(ValueError):
        model.generate(np.array([[1, 3, 4], [1, 3, 4]]), max_new_tokens=2)
    assert loads == []
```

(c) Add to `test_mlx_input_types.py`, in `TestMlxInputTypes`, after `test_python_sequence_is_converted`:

```python
    def test_rank_one_gets_batch_axis_and_other_ranks_raise(self):
        from ..airllm.airllm_llama_mlx import _coerce_to_mlx_array

        self.assertEqual(_coerce_to_mlx_array([1, 2, 3]).shape, (1, 3))
        with self.assertRaises(ValueError):
            _coerce_to_mlx_array([[[1, 2, 3]]])
        with self.assertRaises(ValueError):
            _coerce_to_mlx_array(5)
```

Run `T tests/test_mlx_llama_generate.py` and `T tests/test_mlx_input_types.py`. The red states are in section 5. The guard tests stay green before the change: the other LMX-01, LMX-03 and LMX-04 tests, and the three existing input tests.

**Step 2. Code.** In `air_llm/airllm/airllm_llama_mlx.py`:

(a) After the line `import math`, add `import numbers`.

(b) Replace the whole function `_coerce_to_mlx_array` with:

```python
def _coerce_to_mlx_array(x):
    """Convert common tokenizer outputs to an MLX array of shape (batch, length) for embedding lookup.

    A one-dimensional prompt gets a leading batch axis (L4). Any other rank than 2 raises ValueError.
    """
    if not isinstance(x, mx.array):
        try:
            import torch
        except ImportError:
            torch = None

        if torch is not None and isinstance(x, torch.Tensor):
            x = x.detach().cpu().numpy()

        x = mx.array(x)
    if x.ndim == 1:
        x = mx.expand_dims(x, 0)
    elif x.ndim != 2:
        raise ValueError(f"the prompt must have shape (length,) or (1, length), found {x.shape}")
    return x
```

(c) In `generate`, replace the signature line and the first lines up to `tokens = []`. The loop and the return stay as they are:

```python
    def generate(self, x, temperature=0, max_new_tokens=20, **kwargs):
        # L11: checked before any shard is read (model_generate reads only when it is iterated)
        if (not isinstance(max_new_tokens, numbers.Integral) or isinstance(max_new_tokens, bool)
                or max_new_tokens < 1):
            raise ValueError(f"max_new_tokens must be an int >= 1, found {max_new_tokens!r}")
        x = _coerce_to_mlx_array(x)
        if x.shape[0] != 1:
            raise ValueError(f"batch size must be 1, found {x.shape[0]}")
        tokens = []
```

(d) In `model_generate`, delete the line `        mask = mask.astype(self.tok_embeddings.weight.dtype)` (line 391). Then add these two lines directly after `        self.tok_embeddings.update(update_weights['tok_embeddings'])` (line 397):

```python
        # L3: the mask takes the dtype of the loaded embedding (float16), so it does not promote the residual stream
        mask = mask.astype(self.tok_embeddings.weight.dtype)
```

The creation `mask = nn.MultiHeadAttention.create_additive_causal_mask(x.shape[1])` (line 383) and the comment lines around it stay.

**Step 3. Green.** From `air_llm/`: `T tests/test_mlx_llama_generate.py` gives `21 passed`; `T tests/test_mlx_input_types.py` gives `4 passed`; `T tests/test_mlx_rope_theta.py --noconftest` and `T tests/test_mlx_rope_theta.py` each give `14 passed`. No skip.

**Step 4. Regression.** `T tests --deselect tests/test_automodel.py` gives the Step 0 result plus 6 new passing tests: 5 appended to the generate file and 1 added to the input file. The generate file goes from 16 tests to 21 (one replaced in place, five appended). No new failure.

**Step 5. Mutation (optional, as LMX-03 and LMX-04 did).** Put the cast back before the update: `test_mask_has_weight_dtype` and `test_residual_stream_stays_float16` fail. Remove the `mx.expand_dims` line: `test_one_dimensional_input` and `test_rank_one_gets_batch_axis_and_other_ranks_raise` fail. Remove the batch guard: `test_batch_above_one_raises` fails. Revert each.

**Step 6. Tree.** `git status --short` lists exactly these three lines, and nothing else from this unit:

```
 M air_llm/airllm/airllm_llama_mlx.py
 M air_llm/tests/test_mlx_input_types.py
 M air_llm/tests/test_mlx_llama_generate.py
```

No `__pycache__` or `.pytest_cache` may appear (`PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` are in T). The implementer does not commit.

## 5. One test for each acceptance criterion

All tests are `linux-local`. Counts: `test_mlx_llama_generate.py` has 16 tests before this unit and 21 after; `test_mlx_input_types.py` has 3 and 4; `test_mlx_rope_theta.py` has 14 and 14.

| AC | Test | Before Step 2 | After Step 2 |
|---|---|---|---|
| 1 | `T tests/test_mlx_llama_generate.py::test_mask_has_weight_dtype` | fails: the mask is `float32` in both layers (probe C-8) | passes: both masks are `float16` |
| 2 | `::test_residual_stream_stays_float16` | fails: `x` entering layer 1 is `float32` (probe C-8). The cache check and the finiteness check are extra assertions of the same test | passes |
| 3 | `::test_one_dimensional_input` | fails: `IndexError` at `x.shape[1]` (line 383, read) | passes: equal text, equal ids, shape `(1, 3)` |
| 4 | `T tests/test_mlx_input_types.py::TestMlxInputTypes::test_rank_one_gets_batch_axis_and_other_ranks_raise`, and the three existing tests | fails: the shape of `[1, 2, 3]` is `(3,)` (read); the three existing tests pass | the new test passes; the three existing tests still pass |
| 5 | `T tests/test_mlx_llama_generate.py::test_default_max_new_tokens` | fails: `TypeError` at `len(tokens) >= None`, the behaviour that the existing `test_missing_max_new_tokens_raises_today` pins and that passes at baseline (C-7) | passes: a `str`, and 20 tokens |
| 6 | `::test_invalid_max_new_tokens` | fails: `0` returns a `str` and `None` raises `TypeError`; loads are counted (read) | passes: `ValueError` for each bad value, no load |
| 7 | `T tests/test_mlx_rope_theta.py --noconftest` | 14 passed (C-7) | 14 passed |
| extra | `::test_batch_above_one_raises` (D7) | fails: the batch runs and loads shards before the `.item()` error (read) | passes: `ValueError`, no load |

## 6. Review parts

The plan is small, so it has one part.

**Part 1: input handling, mask dtype and the default.**
- Steps: Step 0 (baseline), Step 1 (tests and red run), Step 2 (code), Step 3 (green), Step 4 (regression), Step 5 (mutation, optional), Step 6 (tree).
- Tests: AC 1 to AC 7 of section 5 and the batch test.
- The reviewer checks:
  - The diff of `airllm_llama_mlx.py` has four hunks: the import, `_coerce_to_mlx_array`, the head of `generate`, and the moved cast. The mask creation line (383) and the `['layers']` lines (422 and 512) do not change.
  - The cast now comes after `self.tok_embeddings.update(...)` and before the first use of `mask`.
  - The validation of `max_new_tokens` runs before `_coerce_to_mlx_array` and before the loop, so no load happens on a bad value.
  - The two test files only gain lines, except the replacement at lines 70 to 74 (one function).
  - Each new test fails with the code change reverted (Step 1) and passes with it applied (Step 3).
  - `test_mlx_rope_theta.py --noconftest` passes: the new code uses no `mlx` attribute at import time.
  - No test writes inside the repository (`tmp_path` only).

## 7. Agreement with the other units

**Shared file `air_llm/airllm/airllm_llama_mlx.py`.** The chain is LMX-04 (done), LMX-05 (this plan), LMX-06, MTC-09 (`units/README.md` line 176). Each is a blocker of the next. The edits of this plan are anchored on content, so the result is correct in either order of LMX-05 and LMX-06:

- **LMX-06 (`blocked_by` LMX-05).** Its changes: the constructor (`device=None`, the `compression` check at the top of `__init__`, one `UserWarning` each for `device` and `dtype`), removal of the `sentencepiece` import (line 16), the `_layer_weights` helper at the two `['layers']` sites (lines 422 and 512), and the tests appended to `test_mlx_llama_generate.py`, plus one in `test_mlx_import_regression.py`. Its line ranges do not overlap with this plan's (import line 7; lines 266 to 279; 364 to 366; 391 and 397). The import of this plan goes after `import math`, so the removal of line 16 does not touch it. If LMX-06 lands first, the anchors of this plan are still unique. Its Demo asks for "a 1-D prompt and without `max_new_tokens`", which this plan provides. Both sides append tests at the end of `test_mlx_llama_generate.py`: keep both blocks, this plan's first, as the LMX-04 plan did.
- **MTC-09 (after LMX-06).** One `ModelPersister.require("mlx")` call in the constructor. This plan does not change the constructor. Its tests call `use_mlx_persister` before they construct the model, as the tests of this plan do.
- **LMX-04 (done).** Its plan's section 7 says that LMX-05 changes "the two mask lines in `model_generate` (about lines 379 and 387)". That is corrected here: the mask creation (line 383) stays, and only the cast (line 391) moves. LMX-04's `_block0_output` calls `block(x)` with no mask, so the move does not reach it. Its `test_tiny_model_with_bias_generates` passes `max_new_tokens=3`, so it does not depend on the default. Its replacement target, `test_missing_max_new_tokens_raises_today` at lines 70 to 74, is still there.

**Shared file `air_llm/tests/test_mlx_llama_generate.py`.** The chain is LMX-01 (done), LMX-03 (done), LMX-04 (done), LMX-05, LMX-06. LMX-05 replaces one test in place and appends. LMX-01 planned this (D8). LMX-01's test `test_generation_is_deterministic` and the other LMX-01 tests compare ids and shapes, not values (LMX-01 plan, D10), so the change of numerics does not break them. LMX-03's `test_llama3_rope_keeps_input_dtype` tests the rope alone and is unaffected.

**Shared file `air_llm/tests/test_mlx_input_types.py`.** MXP-01 (done) changed the skip condition and the top lines (`plans/MXP-01.md`, lines 85 and 260). This plan adds a method at the end of the class, after `test_python_sequence_is_converted`. `test_existing_mlx_array_is_reused` stays green because a two-dimensional `mx.array` is returned as the same object (D3).

**Downstream: DAM-06 (deferred, `apple-manual`, after LMX-06).** Step 1 expects both cache dtypes float16 after LMX-05 (`units/DAM-06-llama-section-10-points.md` line 20). This plan makes them float16, and the residual test checks the same on Linux (D9). DAM-06 needs no edit.

**Parallel units (wave 4): BMX-11, BMX-13, BMX-24.** Each lists LMX-05 in `parallel_with` and shares no file with it (D15). The Bonsai class has its own validation (`bonsai_mlx/model.py` lines 121 to 123), which this plan follows in D5. No file is shared.

**Docs.** `README.md` line 134 passes `max_new_tokens=20` explicitly, and the README text does not say the argument is required, so the README stays right before and after this unit (`plans/MXP-08.md` line 205). No file under `docs/` changes.

**LMX-01 and LMX-02 (done).** LMX-01's downstream note (line 188) asks that the 1-D test compare ids; D8 does that. LMX-02's tests and `import warnings` are not touched.

## 8. Open points

- **OP-1. Stale line numbers in the unit.** The unit's L3, L4 and L11 line numbers (C-1) predate LMX-01 to LMX-04. This plan uses the current lines (C-5). The planner does not edit the unit; the orchestrator may correct its line numbers. The same applies to `plans/LMX-04.md` section 7 (corrected in section 7 above).
- **OP-2. The file header of `test_mlx_llama_generate.py`.** Its docstring says the tests "never" pin generated strings. The new 1-D test compares two generated strings, as AC 3 asks, and pins no value. The docstring is left unchanged.
- **OP-3. Unused parameter of `model_generate`.** `model_generate(self, x, temperature=0, max_new_tokens=None)` ignores `max_new_tokens`. It is out of scope (D11) and no unit names it, so it stays.
- **OP-4. Finiteness of the float16 causal mask.** The residual test asserts that every layer output is finite (D9). That is the only check of the float16 `-inf` mask path. Its result is decided by the implementer's run (A-2 for `mx.isfinite`).

## 9. Summary of checked and assumed

Checked by reading: the unit (C-1), the module (C-2), the units README (C-3), DECISIONS by search (C-4), `airllm_llama_mlx.py` in full (C-5), the three test files and the fixture (C-6), the persister (C-10), the Bonsai validation (C-11), the README quick start (C-12), the downstream units LMX-06, MTC-09 and DAM-06 (C-13), the other plans (C-14).

Checked by running: the baseline of the three test files and the `--noconftest` rope run (C-7, nothing written to the repository); a probe of the mask and residual dtypes before and after the move, on copies of the package in `/tmp` that were removed afterwards (C-8); the mlx dtype facts (C-9).

Assumed: A-1 to A-5 (section 2.2).
