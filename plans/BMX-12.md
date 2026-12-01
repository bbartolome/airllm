---
id: BMX-12
title: "Sampler (greedy, temperature, top-k, top-p) and generation defaults with the EOS set"
unit: units/BMX-12-sampler-and-eos-defaults.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: 3057b8d
status: planned
---

# BMX-12 — Plan: sampler and generation defaults

This plan implements `units/BMX-12-sampler-and-eos-defaults.md`. It creates exactly two new files: `air_llm/airllm/bonsai_mlx/sampling.py` (interface I7 of `modules/bonsai-mlx.md`) and `air_llm/tests/test_bonsai_sampling.py` (eight tests, one per criterion). No other file changes. `air_llm/airllm/bonsai_mlx/__init__.py` already maps `GenerationDefaults`, `load_generation_defaults` and `sample_next` to `sampling` (BMX-23, lines 40 to 43), so no export is added.

The planning host is aarch64 Linux with `mlx` 0.32.5 in `$HOME/.venvs/airllm-bonsai`. Every criterion is `linux-local`. No criterion needs Apple silicon, so nothing here waits for `DAM`.

Eight findings come first. Section 8 records each open point and the choice made.

1. **The unit changed in a2a4339.** `blocked_by` gained BMX-23, `parallel_with` was reset, and the line `air_llm/airllm/bonsai_mlx/__init__.py (new if missing; fixed content)` was removed from **Files** (`git diff e725026 HEAD -- units/BMX-12-sampler-and-eos-defaults.md`). The body has no revision note. Consequence: BMX-12 must not edit `__init__.py`. This matches the Navigator decision that BMX-23 is its only owner (`plans/DECISIONS.md`, "Shared file").
2. **The unit gives no defaults for a missing file.** The field defaults (`do_sample` False, `temperature` 1.0, `top_k` 0, `top_p` 1.0) are stated for an existing file only. Decided: a missing file gives the same field defaults (OP-A).
3. **The validation order is not stated, and criterion 7 needs one.** The unit lists the greedy branch as step 1 of `sample_next`. Criterion 7 asserts `ValueError` for `top_p=0` and `top_p=1.5`, and the call leaves `temperature` at its default `0.0`. Under the greedy-first order those two calls would return an argmax and not raise. Decided: all three arguments are validated before step 1 (OP-B).
4. **Criterion 5, as worded, is a subset check, and a subset check cannot see the rule that matters.** "Only tokens 0, 1 and 2 occur" passes when token 2 never occurs. The cumulative rule with the wrong order (inclusive instead of exclusive) keeps only tokens 0 and 1, and a subset check passes it. Decided: the test asserts that the set of observed tokens equals `{0, 1, 2}` (OP-D). Under the correct rule the chance that token 2 is missing from 300 draws is about 4e-23 (`(1 - 0.15 / 0.95) ** 300`, computed on the planning host), so the stricter test is not flaky.
5. **An empty `eos_token_id` list in the file.** The unit says "keep the order of the file" and applies the fallback only when the file has no `eos_token_id`. Decided: an empty list counts as no `eos_token_id`, so the default stop set is never empty (OP-C). An empty stop set stays available only as the caller's explicit `eos_token_id=[]` in BMX-15.
6. **BMX-15 tests compare by identity and by tuple.** BMX-15's `test_pack_do_sample_is_not_a_default` asserts `generation_defaults.do_sample is True`, and its default-EOS test asserts `eos_token_ids == (248046, 248044)`. The loader must store `bool(...)` and a tuple of `int`. The code in section 4 does.
7. **OP1 is OPEN in `plans/DECISIONS.md`** (entry "2026-12-01 (implementation run, start)", line 42). This plan follows its recorded position: nothing in `sampling.py` reads the file's `do_sample` as a default. `sample_next` defaults to greedy (`temperature=0.0`), and BMX-15 decides whether sampling is on. The file's `do_sample: true` is returned as data only.
8. **The reference differs for a text config without an EOS.** mlx-vlm `resolve_qwen_eos_token_id` returns `None` in that case (`qwen3_5/config.py` lines 32 to 33). The unit returns `(248046,)`. The unit governs; the difference is recorded here (OP-J).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Greedy is the default of `sample_next` (`temperature=0.0`). `do_sample` from `generation_config.json` is data only; no code in `sampling.py` uses it as a default. | OP1 (`plans/DECISIONS.md` line 25 and the OPEN entry, line 42; line 53 states the same behaviour); module I7 (line 258 to 271) and "Cross-cutting decisions" (line 300); BMX-15 Decisions (OP1) | OP1 is OPEN in DECISIONS; this plan neither settles it nor depends on its settlement (OP-M) |
| D2 | Names, fields and signatures exactly as I7: `GenerationDefaults` (frozen dataclass with `eos_token_ids`, `do_sample`, `temperature`, `top_k`, `top_p`), `load_generation_defaults(pack_dir, config_eos_token_id=None)`, `sample_next(logits, *, temperature=0.0, top_k=0, top_p=1.0)`. | `modules/bonsai-mlx.md` lines 258 to 271 (I7); unit Scope | CHECKED (read) |
| D3 | EOS: an existing `eos_token_id` (int or list) is kept in file order; otherwise start from `config_eos_token_id` and append 248046 when absent; otherwise `(248046,)`. | Unit Scope; reference `qwen3_5/config.py` line 8 (`QWEN_CHAT_EOS_TOKEN_ID = 248046`) and lines 23 to 43 | CHECKED (C-5); unit wins on the `None` case (OP-J) |
| D4 | Sampler order: validate; `temperature == 0` gives `argmax`; otherwise divide in float32, then top-k, then top-p (Hugging Face order), then `mx.random.categorical`. | Unit Scope steps 1 to 5; unit Decisions (HF order) | CHECKED by probe P-2 |
| D5 | Seeding is the caller's job; `sample_next` takes no key. | Unit Decisions; I7 | Unit text |
| D6 | `GenerationDefaults`, `load_generation_defaults` and `sample_next` are module-level names of `sampling.py`. | BMX-24 unit lines 28 and 33 (identity check against the submodule); I7 | CHECKED (C-9) |
| D7 | `sampling.py` imports `mlx.core`, `json`, `dataclasses` and `pathlib`, and nothing else of this package. | Module "Package layout" (`config.py`, `keymap.py`, `source.py` import no `mlx`; this file imports it); unit Decisions (last bullet) | Unit text |
| D8 | The pack's file content is a literal in the test, written to `tmp_path`. No test reads the real pack, and no test writes into the repository. | Unit Decisions (third bullet); module "Testing principles" (lines 313 and 314) | CHECKED (C-4) |
| D9 | Errors are plain `ValueError` with the field named in the message. | Module "Cross-cutting decisions" (line 305) | Unit text |
| D10 | Consumers use exactly I7: `load_generation_defaults(model_local_path, config.eos_token_id)`, `generation_defaults.eos_token_ids`, `do_sample`, `temperature`, `top_k`, `top_p`, and `sample_next(logits, ...)` with `logits` of shape `(1, V)` giving `(1,)`. | I7; BMX-15 Scope steps 6 and 7 | CHECKED (C-8) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Unit history.** `git log -- units/BMX-12-sampler-and-eos-defaults.md` gives e725026 (created), 26ba761 (`parallel_with` changed) and a2a4339 (`blocked_by` gained BMX-23; `parallel_with` now has LMX-03 and MTC-04 in place of LMX-01 and LMX-02; the `__init__.py` line of **Files** removed). `git show a2a4339` shows these three edits. No revision note in the body. Finding 1.
- **C-2 Blockers.** `status: done` in `plans/BMX-23.md` (line 9) and `plans/MXP-01.md` (line 9). `air_llm/tests/conftest.py` loads the real `mlx.core` and `mlx.nn` in a `try` block at lines 9 to 14, which the tests need.
- **C-3 Tree at 3057b8d** (revision; the draft was written at 8cb658d, and the only commits since are BMX-11's code and docs, which add `block.py`, `cache.py` and `test_bonsai_block.py`). `air_llm/airllm/bonsai_mlx/` has no `sampling.py`. `air_llm/tests/` has no `test_bonsai_sampling.py`. `__init__.py` maps the three names to `"sampling"` (lines 40 to 43, comment `# sampling.py (BMX-12)`).
- **C-4 The real pack's generation file.** `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/generation_config.json` (178 bytes) was read: `bos_token_id` 248044, `do_sample` true, `eos_token_id` `[248046, 248044]`, `pad_token_id` 248044, `temperature` 1.0, `top_k` 20, `top_p` 0.95. This equals the unit's literal. `model.safetensors` (8.6 GB) was not opened; `ls -la` gave its size only.
- **C-5 Reference.** `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/models/qwen3_5/config.py`: line 8 `QWEN_CHAT_EOS_TOKEN_ID = 248046`; lines 23 to 43 `resolve_qwen_eos_token_id`. An explicit argument is returned as given (lines 24 and 25). A text `eos_token_id` of `None` returns `None` (lines 32 and 33). A list is kept in order and 248046 is appended when absent (lines 35 to 43).
- **C-6 The Llama class.** `air_llm/airllm/airllm_llama_mlx.py` lines 185 to 189: `sample(logits, temperature=0)` returns `argmax` at 0 and `categorical(logits * (1 / temperature))` otherwise; `top_k` and `top_p` are not used. Lines 290 to 302: `generate(self, x, temperature=0, max_new_tokens=None, **kwargs)` runs to `max_new_tokens` with no EOS test and returns the decoded string (line 302). This is the "greedy by default" the unit describes.
- **C-7 Docs.** `docs/apple-silicon-limitations.md` section 5.3 (lines 89 to 99), section 7.7 rows B14 (line 240) and B15 (line 241). `docs/apple-silicon-review.md` has no sampling or EOS content (grep).
- **C-8 Downstream text.** BMX-15 (blocked by BMX-12 and BMX-14): Scope lines 20 to 30 (the `__init__` line, the EOS rule, the sampling defaults, `tok = int(sample_next(logits, ...).item())`); its tests at lines 49 to 58 (default EOS tuple, `do_sample is True`, `sample_next` called with `temperature=1.0, top_k=20, top_p=0.95`). BMX-20 line 40 takes the EOS set from `generation_defaults.eos_token_ids`. BMX-22 line 23 states greedy by default and the pack values for `do_sample=True`. DAM-02 compares greedy output. BMX-18 line 39 lists `tests/test_bonsai_sampling.py` in its closure.
- **C-9 BMX-24.** `units/BMX-24-package-exports-resolve.md` line 28 (identity with `is`) and line 33 (for each submodule file that exists, `getattr(airllm.bonsai_mlx, name)` is `getattr(<submodule>, name)`). No plan for BMX-24 exists yet.
- **C-10 Symmetry of `parallel_with`.** BMX-01, BMX-03, BMX-05, BMX-07 and BMX-09 each list BMX-12 (line 9). LMX-03 (line 9) and MTC-04 (line 9) list "Bonsai MLX sampler and generation defaults (BMX-12)". BMX-12 lists exactly these seven, which is wave 2 in `units/README.md` line 149. BMX-23 lists BMX-12 in `unblocks` (line 10); BMX-15 lists it in `blocked_by`.
- **C-11 Other plans and units that could touch the same files.** `grep -rn` over `units/`, `modules/`, `plans/` and `air_llm/` for `sampling`, `sample_next`, `GenerationDefaults`, `generation_defaults`, `load_generation_defaults` and `generation_config` finds, besides BMX-12 and this module, only: BMX-01, BMX-02, BMX-05, BMX-13 (their plans and notes), BMX-15, BMX-17 (`PACK_FILES`, line 19), BMX-20, BMX-23 (the mapping), BMX-24 (its test file, `tests/test_bonsai_package_init.py`) and the fixtures. No unit other than BMX-12 creates or changes `sampling.py` or `test_bonsai_sampling.py`. At 3057b8d no plan other than this one has `status: draft` or `status: planned` (BMX-11 is now done; its three files `block.py`, `cache.py`, `test_bonsai_block.py` do not overlap with this unit). No plan exists yet for any downstream unit (BMX-15, BMX-17, BMX-20, BMX-22, BMX-24, DAM-02). The table "Files that more than one unit changes" of `units/README.md` (lines 161 to 185) lists neither `sampling.py` nor `test_bonsai_sampling.py`, and states that `bonsai_mlx/__init__.py` is changed by BMX-23 only.
- **C-12 The Linux venv (probe P-1).** `mlx` 0.32.5, device `cpu`, `metal` False. `mx.argmax(x, axis=-1)` and `mx.random.categorical(x)` on `(1, V)` both give shape `(1,)` and dtype `uint32`. A categorical draw from logits that are `-inf` except the maximum picked only the maximum in 200 draws. Sorting with `argsort(-x)` and un-sorting with `argsort(order)` gives a round-trip error of 0.0. Two runs of 20 categorical draws after `mx.random.seed(123)` are equal. `argsort` and `softmax` over `(1, 248320)` took 0.028 s. The exclusive cumulative sum of `(0.5, 0.3, 0.15, 0.05)` is `(0, 0.5, 0.8, 0.95)`. Run with `python -I` and `PYTHONDONTWRITEBYTECODE=1`, no file written under the repository.
- **C-13 A scratch copy of the step 1 code (probe P-2).** The code of section 4, step 1 was written to a temporary directory under `/tmp`, and a probe script in the same directory ran with `python -I` against the criteria as written. The probe checked 21 items, and all returned True: the pack literal; the three fallback cases, the file `eos_token_id` 7 case and the empty-list case; the missing-file defaults; `do_sample is True` as a bool; greedy at `temperature=0`, `top_k=1` and the default call; the `(1,)` shape; top-k support; top-p support at 0.85 (subset form) and at 1e-6; seed reproducibility; the four `ValueError` cases with the default temperature for the top-p ones; and the large-vocabulary call (0.035 s). The directory was deleted. The repository was not touched.

### 2.2 Assumed (not run)

- **A-1** The equality form of criterion 5 (finding 4) fails for the inclusive rule. Derived by hand: the inclusive cumulative sums are `(0.5, 0.8, 0.95, 1.0)`, so only tokens 0 and 1 are kept at `top_p=0.85`. Not run.
- **A-2** `mx.random.categorical` with `-inf` entries picks the maximum for every seed. Probed for 200 draws with one seed only (P-1).
- **A-3** Draws are identical across processes after the same seed. Only the same-process repeat was checked (P-1).
- **A-4** Ties at the top-k boundary, and rounding of the exclusive cumulative sum at a `top_p` boundary, behave as described in section 8. Not run; no criterion depends on them.
- **A-5** The full suite (`T tests -rs`) runs in the stated time. Not run here; the implementer records the baseline in step 0.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/sampling.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_sampling.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it and already maps the three names), `air_llm/airllm/bonsai_mlx/model.py` (BMX-13 created it; BMX-15 consumes the names), `air_llm/tests/conftest.py` (no fixture is needed; the tests use `tmp_path` and the real `mlx` that MXP-01 provides), `air_llm/tests/bonsai_fixtures.py` (BMX-02; this unit does not use `tiny_pack_dir` and does not import the fixture module), every other file of `bonsai_mlx/`, everything outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/` and `plans/` (except this plan, which the orchestrator commits).

### 3.1 Files that other units touch, and both merge orders

No unit other than BMX-12 changes `sampling.py` or `test_bonsai_sampling.py` (C-11; they are not in the shared-file table of `units/README.md`). No other draft or planned plan exists. The shared points are these.

- **`air_llm/airllm/bonsai_mlx/__init__.py`.** Owner BMX-23 (done). BMX-12 adds nothing. The three names resolve to `sampling` before and after `sampling.py` exists.
- **`air_llm/tests/test_bonsai_package_init.py`.** BMX-24 appends one test (unit line 33; no plan yet). If BMX-12 merges first, BMX-24's identity check runs for the three names and passes, because D6 makes them module-level objects. If BMX-24 merges first, the check skips these names until `sampling.py` exists. The existing tests do not import the real `sampling` module: line 27 lists the names and lines 59 to 64 monkeypatch a fake `sampling` module into `sys.modules`. That test still passes once the real file exists, because `__getattr__` resolves through `importlib.import_module`, which returns the `sys.modules` entry, and never stores the name on the package (`__init__.py` lines 53 to 59). Both orders pass.
- **`air_llm/airllm/bonsai_mlx/model.py`.** BMX-15 imports the names of I7 and sets `generation_defaults` (line 20 of its unit). BMX-15 is blocked by BMX-12, so the order is fixed. BMX-12 does not touch `model.py`.

## 4. Procedure

The implementer works in the tree of `unit/BMX-12`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs`. Record passed, failed and skipped, and the names of any failures.

**Step 1. `air_llm/airllm/bonsai_mlx/sampling.py`.** The code below is the code of probe P-2 (C-13). The implementer may rename private helpers only; behaviour and signatures stay.

```python
"""Sampler and generation defaults for the Bonsai pack (interface I7)."""
import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

DEFAULT_EOS_TOKEN_ID = 248046  # mlx-vlm qwen3_5/config.py line 8 (QWEN_CHAT_EOS_TOKEN_ID)


@dataclass(frozen=True)
class GenerationDefaults:
    eos_token_ids: tuple
    do_sample: bool      # data from the file; never a default of sample_next (OP1)
    temperature: float
    top_k: int
    top_p: float


def _as_ids(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    return [int(value)]


def load_generation_defaults(pack_dir, config_eos_token_id=None):
    path = Path(pack_dir) / "generation_config.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    eos = _as_ids(raw.get("eos_token_id"))
    if not eos:  # missing or empty in the file (OP-C)
        eos = _as_ids(config_eos_token_id)
        if DEFAULT_EOS_TOKEN_ID not in eos:
            eos.append(DEFAULT_EOS_TOKEN_ID)
    return GenerationDefaults(
        eos_token_ids=tuple(eos),
        do_sample=bool(raw.get("do_sample", False)),
        temperature=float(raw.get("temperature", 1.0)),
        top_k=int(raw.get("top_k", 0)),
        top_p=float(raw.get("top_p", 1.0)),
    )


def _check(temperature, top_k, top_p):
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k < 0:
        raise ValueError(f"top_k must be >= 0, got {top_k}")
    if not (0 < top_p <= 1):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")


def sample_next(logits, *, temperature=0.0, top_k=0, top_p=1.0):
    _check(temperature, top_k, top_p)  # validated before the greedy branch (OP-B)
    if temperature == 0:
        return mx.argmax(logits, axis=-1)
    x = logits.astype(mx.float32) / temperature
    vocab = x.shape[-1]
    if 0 < top_k < vocab:
        kth = mx.sort(x, axis=-1)[..., vocab - top_k]  # k-th largest
        x = mx.where(x < kth[..., None], -mx.inf, x)  # ties at the boundary are kept (OP-E)
    if top_p < 1:
        order = mx.argsort(-x, axis=-1)  # descending
        sorted_x = mx.take_along_axis(x, order, axis=-1)
        probs = mx.softmax(sorted_x, axis=-1)
        before = mx.cumsum(probs, axis=-1) - probs  # exclusive: mass before each token
        drop_sorted = before >= top_p  # the first token has before == 0 < top_p, so it is kept
        inv = mx.argsort(order, axis=-1)  # inverse permutation
        x = mx.where(mx.take_along_axis(drop_sorted, inv, axis=-1), -mx.inf, x)
    return mx.random.categorical(x)  # shape (1,)
```

Rules for the file: it imports nothing of this package (D7); it has no `mx.compile`, no Metal call and no `mlx_vlm` import; errors are `ValueError` (D9).

**Step 2. `air_llm/tests/test_bonsai_sampling.py`.** Imports: `json`, `time`, `pytest`, `mlx.core as mx`, `from airllm.bonsai_mlx.sampling import GenerationDefaults, load_generation_defaults, sample_next`. No fixture from `bonsai_fixtures`, no `tiny_pack_dir`, no pack, no network. The pack literal is a dict inside the test (D8). Each test takes its own seed, so no test depends on another. The eight tests, one per criterion:

1. `test_pack_generation_config(tmp_path)`: write the literal with `json.dumps` to `tmp_path / "generation_config.json"`; assert `load_generation_defaults(tmp_path) == GenerationDefaults(eos_token_ids=(248046, 248044), do_sample=True, temperature=1.0, top_k=20, top_p=0.95)`.
2. `test_eos_fallback(tmp_path)`: an empty directory with `config_eos_token_id=248044` gives `(248044, 248046)`; with `None` gives `(248046,)`; with `None`, the other four fields equal `(False, 1.0, 0, 1.0)` (OP-A); a file with `{"eos_token_id": 7}` gives `(7,)`; a file with `{"eos_token_id": []}` and `config_eos_token_id=248044` gives `(248044, 248046)` (OP-C).
3. `test_greedy`: `mx.random.seed(0)`, `x = mx.random.normal((1, 50))`; `sample_next(x, temperature=0)` has shape `(1,)` and its `.item()` equals `mx.argmax(x, axis=-1).item()`; `sample_next(x, temperature=1, top_k=1).item()` equals the same argmax in each of 50 calls.
4. `test_top_k_support`: `mx.random.seed(0)`, `x = mx.random.normal((1, 50))`; `top5` is the set of the five largest indices; 300 draws with `temperature=1, top_k=5`; assert every draw is in `top5` and at least two different tokens occur.
5. `test_top_p_support`: `p = mx.log(mx.array([[0.5, 0.3, 0.15, 0.05]]))`; `mx.random.seed(0)`; 300 draws with `temperature=1.0, top_p=0.85`; assert `set(draws) == {0, 1, 2}` (OP-D). Then 50 draws with `top_p=1e-6`; assert `set == {0}`.
6. `test_seed_is_reproducible`: `mx.random.seed(123)`, 20 draws with `temperature=1.0, top_k=20, top_p=0.95` on a seeded `(1, 1000)` logit array; reseed with 123 and repeat; the two lists are equal.
7. `test_invalid_arguments`: `pytest.raises(ValueError)` for `temperature=-1`; `top_k=-1`; `top_p=0` and `top_p=1.5`, each with the default temperature (OP-B).
8. `test_large_vocab`: `mx.random.seed(0)`, `x = mx.random.normal((1, 248320))`, then `mx.eval(x)` so the timer does not include building the input. Start `time.perf_counter()`, call `r = sample_next(x, temperature=1.0, top_k=20, top_p=0.95)` and `value = r.item()` **inside** the timed region (MLX is lazy: without `.item()` or `mx.eval` the call only builds the graph; measured on the planning host at revision: 0.0001 s for the call alone, 0.035 s with `.item()`). Assert `r.shape == (1,)`, `mx.issubdtype(r.dtype, mx.integer)`, `isinstance(value, int)`, `0 <= value < 248320`, and the elapsed time `< 2.0`.

**Step 3. Run the new file.** From `air_llm/`: `T tests/test_bonsai_sampling.py -rs`. Expect `8 passed` and no skip line.

**Step 4. Run the suite.** `T tests -rs`. Expect the baseline of step 0 plus 8 passed and no new failure.

**Step 5. Negative controls (not criteria).** Each in a scratch copy of `air_llm/` under a new empty directory outside the repository, deleted after its run. The repository is not edited.
(a) In step 4 of `sample_next`, use the inclusive cumulative sum (`before = mx.cumsum(probs, axis=-1)`). `test_top_p_support` must fail (finding 4).
(b) Move `_check` below the greedy branch. `test_invalid_arguments` must fail for `top_p=0` (finding 3).
(c) Skip the top-k mask. `test_top_k_support` must fail.

**Step 6. Check the tree.** `git status --short` shows, for this unit, only `?? air_llm/airllm/bonsai_mlx/sampling.py` and `?? air_llm/tests/test_bonsai_sampling.py`. `grep -n "mlx_vlm\|bonsai_fixtures\|tiny_pack_dir\|mx.metal\|compile" air_llm/airllm/bonsai_mlx/sampling.py` prints nothing.

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan, docs file or checkbox.

## 5. One test for each acceptance criterion

All eight carry the tag `linux-local`. None needs the pack, a fixture or the network.

| AC | Test (`T tests/test_bonsai_sampling.py::...`) | Expected | Notes |
|---|---|---|---|
| AC1 | `test_pack_generation_config` | `1 passed` | Literal of the unit; equality of the whole dataclass |
| AC2 | `test_eos_fallback` | `1 passed` | The three cases of the unit (no file with 248044, no file with `None`, file with 7); the missing-file fields and the empty list are added (OP-A, OP-C) |
| AC3 | `test_greedy` | `1 passed` | `temperature=0` and `top_k=1, temperature=1` both equal `argmax` |
| AC4 | `test_top_k_support` | `1 passed` | 300 draws inside the top five; at least two distinct tokens |
| AC5 | `test_top_p_support` | `1 passed` | Equality of the observed set with `{0, 1, 2}` (OP-D); `{0}` at `top_p=1e-6` |
| AC6 | `test_seed_is_reproducible` | `1 passed` | Two runs of 20 draws after seed 123 |
| AC7 | `test_invalid_arguments` | `1 passed` | Four `ValueError`s, with validation before the greedy branch (OP-B) |
| AC8 | `test_large_vocab` | `1 passed` | Vocabulary 248320; the timed region includes `.item()` (step 2, test 8); measured 0.035 s, limit 2 s |

## 6. Agreement with the downstream units and the shared files

**BMX-15 (blocked by BMX-12).** It calls `load_generation_defaults(model_local_path, config.eos_token_id)` (its line 20), reads `eos_token_ids`, `do_sample`, `temperature`, `top_k` and `top_p` (lines 26 and 27), and calls `sample_next(logits, ...)` with `logits` of shape `(1, V)` from `forward` (line 28), then `.item()`. This plan returns the names, the tuple, the bool and the `(1,)` shape that BMX-15 uses. Its test `test_pack_do_sample_is_not_a_default` (`do_sample is True` on the tiny pack) holds because `bool(...)` is stored and the tiny pack's file says `true` (`bonsai_fixtures.py` lines 150 to 159). Its test `test_default_eos_comes_from_generation_config` holds because the file's list wins. Its test `test_sampling_uses_pack_defaults` holds because the tiny pack's file has `temperature` 1.0, `top_k` 20 and `top_p` 0.95.

**BMX-14.** `forward` returns logits; `sample_next` casts them to float32 (D4), so the dtype of `lm_head` output does not matter here.

**BMX-20.** Takes `generation_defaults.eos_token_ids` (line 40) and runs a greedy reference loop. No sampling.

**BMX-22.** Its text (line 23) says greedy by default and the pack values for `do_sample=True`. That matches D1 and D3, and no change to BMX-22 is needed here.

**DAM-02.** Compares greedy output (`units/DAM-02-bonsai-output-vs-mlx-vlm.md` line 26). No sampling is compared.

**BMX-24.** Identity check of the three names (D6, C-9). Both merge orders pass (section 3.1).

**BMX-23.** Its mapping of the three names to `sampling` (`__init__.py` lines 40 to 43) is the only package-level change this unit depends on. Nothing changes.

**BMX-17 (Hub repo source, not yet started).** Its `PACK_FILES` (line 19) include `generation_config.json`, so a repo id gives this loader the same file as a local directory. Agreement holds; if that list ever dropped the file, a Hub pack would silently fall back to `(248046,)` with the neutral field defaults.

**BMX-01.** `BonsaiConfig.eos_token_id` (`config.py` line 66, read at line 150) is the `config_eos_token_id` that BMX-15 passes. BMX-12 reads the file itself; it does not import `config.py`.

**Docs.** `docs/apple-silicon-limitations.md` rows B14 (stop at both ids) and B15 (`top_k` 20, `top_p` 0.95, `temperature` 1.0) are the sources of D1 and D3 through the traceability table of `units/README.md`.

## 7. Review parts

One part: the plan is two new files and one module.

- **Part 1. Sampler, defaults and tests.** Steps 0 to 7 (including the controls of step 5) with the eight tests of AC1 to AC8. The reviewer checks that only the two files of section 3 changed; that `sampling.py` imports nothing of this package and no `mlx_vlm`; that `sample_next` validates before the greedy branch; that `load_generation_defaults` returns `bool`, `int`, `float` and a tuple; that the file's `do_sample` is never a default; that `test_top_p_support` asserts set equality; that `test_large_vocab` evaluates the result inside the timed region; that no test reads the pack or the network; and that the three controls of step 5 fail as stated.

## 8. Open points

All are decided by the planner with the simplest option that keeps the criteria and the downstream tests true. None needs a person.

- **OP-A. Missing file.** The unit gives field defaults only for an existing file. Decided: a missing file gives `do_sample` False, `temperature` 1.0, `top_k` 0 and `top_p` 1.0, as a missing field does. Reason: the same neutral values as the field rule; greedy when a caller passes nothing (OP1).
- **OP-B. Validation order.** Decided: all three arguments are validated before the greedy branch. Reason: criterion 7 passes `top_p=0` and `top_p=1.5` with the default temperature, and must raise.
- **OP-C. Empty list in the file.** Decided: `"eos_token_id": []` counts as missing, so the fallback applies and the default stop set is never empty. Reason: the unit's "keep the order" is about a non-empty list; an empty stop set is the caller's explicit choice in BMX-15.
- **OP-D. Criterion 5 form.** Decided: the test asserts the observed set equals `{0, 1, 2}`. Reason: the subset form cannot detect the inclusive rule (finding 4, A-1). The criterion text is unchanged.
- **OP-E. Ties at the top-k boundary.** Decided: `x < kth` is masked, so tied values at the boundary are kept, and more than `top_k` tokens can remain on an exact tie. Reason: the simplest rule; random logits have no ties and no criterion tests one.
- **OP-F. Rounding at a top-p boundary.** The exclusive cumulative sum is computed in float32, so a cumulative value exactly equal to `top_p` can round either way. Not tested. Reason: no criterion sits on a boundary (the test uses 0.85 against the cumulative values 0, 0.5, 0.8 and 0.95).
- **OP-G. Validation of the file's numbers.** `load_generation_defaults` stores the values as read; `sample_next` validates them at each call. Reason: keeps the loader free of range rules, and BMX-15 gets the error at the first use.
- **OP-H. Invalid JSON.** The `json` error propagates. Reason: the unit names no error for it; the message already names the file path through the traceback.
- **OP-I. Non-integer ids in the file.** Converted with `int()`. Reason: JSON numbers are ints in the pack; a string id would be a file error and is converted without a check.
- **OP-J. Reference difference for a missing text EOS.** The reference returns `None` (C-5, lines 32 and 33); the unit returns `(248046,)`. Decided: the unit governs. Reason: the unit states the rule, and BMX-15 needs a non-empty default.
- **OP-K. Path type.** `pack_dir` may be a `str` or a `Path`; the loader wraps it in `Path`. Reason: BMX-15 passes `model_local_path`, which is a `Path` (I8).
- **OP-L. No `linux-local (pack)` case.** The unit tags every criterion `linux-local`, so no test reads the real pack. The real file's content was checked by reading it (C-4). Reason: the criteria are as written; a pack test can be added later without changing the code.
- **OP-M. OP1 stays OPEN.** This plan does not close it and does not depend on how it is closed. `sample_next` has no `do_sample` argument; its default `temperature=0.0` is fixed by I7 in `modules/bonsai-mlx.md`, and the loader returns the file's `do_sample` as data. Whether a caller-less `generate` samples is decided only in BMX-15 (its Scope step 6), which reads `generation_defaults.do_sample` or not. Any settlement of OP1 changes BMX-15 at most, not `sampling.py` or its tests.

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit and its one committed change (C-1); the blockers (C-2); the tree at 3057b8d (C-3); the real pack's generation file, read and not the weights (C-4); the reference EOS function (C-5); the Llama class's greedy sampler and `generate` (C-6); the docs (C-7); the downstream text of BMX-15, BMX-20, BMX-22, DAM-02 and BMX-18 (C-8); the BMX-24 identity test (C-9); the symmetry of `parallel_with` (C-10); the other plans and units that name the same symbols (C-11); the MLX behaviour the sampler relies on (C-12, probe P-1); and a scratch copy of the step 1 code against the criteria, 21 items, all true (C-13, probe P-2).

Assumed or not run: the hand-derived inclusive-rule result (A-1); the `-inf` categorical behaviour for every seed and the cross-process seed behaviour (A-2, A-3); the boundary cases of section 8 (A-4); and the full-suite baseline (A-5).
