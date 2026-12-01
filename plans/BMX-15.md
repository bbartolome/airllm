---
id: BMX-15
title: "generate and generate_ids: input handling, EOS stop, greedy and sampled decoding"
unit: units/BMX-15-generate-eos-stop.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: 1ad3b02
status: planned
---

# BMX-15 — Plan: generate and generate_ids

This plan implements `units/BMX-15-generate-eos-stop.md`. It changes two files: `air_llm/airllm/bonsai_mlx/model.py` (one import line, one helper pair above the class, one statement at the end of `__init__`, and the two methods `generate_ids` and `generate` after `forward`) and creates `air_llm/tests/test_bonsai_generate.py`. No other file changes.

The plan was written on `1ad3b02` with BMX-01 to BMX-14 and BMX-23 done in the tree, and revised on `706c3e2` (no code change in between: `44df44b` set `plans/BMX-16.md` to `planned`, and BMX-16 is now being implemented on `unit/BMX-16`). This plan does not touch `plans/BMX-16.md` and has no file in common with it. The facts marked as probes were run with the Linux venv's Python on a tiny pack built in a temporary directory outside the repository. Nothing was written into the repository. No Navigator consultation was used (planning stage).

Section 1 lists the decisions and their sources. Section 2 lists the facts checked and assumed. Section 8 settles the open points, each with the simplest option.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | `generate_ids(self, input_ids, max_new_tokens=20, *, do_sample=False, temperature=None, top_k=None, top_p=None, eos_token_id=None, seed=None, **ignored) -> list[int]`. `generate(self, input_ids, max_new_tokens=20, **kwargs) -> str`. | Unit Scope (lines 21 to 30); I8 (`modules/bonsai-mlx.md` lines 288 and 289). The keyword-only sampling arguments are a refinement of I8, which allows `**kwargs` | CHECKED (unit text; I8) |
| D2 | Greedy unless the caller passes `do_sample=True`. The pack's `do_sample: true` is never read as a default. `generation_defaults.do_sample` is data only. | OP1 (`plans/DECISIONS.md` line 25); owner-delegated Navigator decision "Torch import and default decoding" (`plans/DECISIONS.md` line 53); `modules/bonsai-mlx.md` line 300; unit Decisions (lines 36 to 37) | CHECKED (decision text) |
| D3 | With `do_sample=True` and no other value given, `temperature`, `top_k`, `top_p` are the pack's values: 1.0, 20, 0.95. A caller's value overrides each. | OP1; B15 (`docs/apple-silicon-limitations.md` line 241); the real pack's `generation_config.json` (CHECKED: `temperature` 1.0, `top_k` 20, `top_p` 0.95) | CHECKED (file read) |
| D4 | The EOS set when `eos_token_id` is None is `self.generation_defaults.eos_token_ids`, which is `(248046, 248044)` in file order. An int or a list is taken as given. An empty list or tuple disables the stop. | Unit Scope step 5; B14 (`docs/apple-silicon-limitations.md` line 240); `plans/BMX-12.md` (`load_generation_defaults`); real pack `generation_config.json` `eos_token_id` = `[248046, 248044]` (CHECKED) | CHECKED |
| D5 | The EOS token ends the loop and is not appended. The returned list holds only the new tokens: no prompt, no EOS. | Unit Decisions (line 39); OP7 (`plans/DECISIONS.md` line 28); the stop rule that BMX-20 copies (`units/BMX-20-check-script.md` line 40) | CHECKED |
| D6 | `generate` returns the decoded text: `self.tokenizer.decode(ids, skip_special_tokens=True)`. | OP7; `airllm_llama_mlx.py` lines 301 and 302 (`s = self.tokenizer.decode(...)`, `return s`, CHECKED); README line 234 (macOS `generate()` "returns the decoded text", CHECKED) | CHECKED |
| D7 | Input: one `mx.array` conversion for `mx.array`, NumPy, nested list and any object with `detach` and `cpu` (a torch tensor: `.detach().cpu().numpy()`). Torch is not imported. A 1-D input gets a batch axis. | Unit Scope step 1 and Decisions (line 41); probes P-4, P-6 and P-7 (CHECKED) | CHECKED (probe) |
| D8 | A batch above 1, an empty prompt and any shape that is not `(L,)` or `(1, L)` raise `ValueError`. | Unit Scope step 2; OP10 (`plans/DECISIONS.md` line 23); `model.py` `forward` raises the same for `(1, L)` with `L >= 1` (CHECKED, read) | CHECKED |
| D9 | `max_new_tokens` must be an int `>= 1`, default 20. The default is the value of the README quick start. | Unit Scope step 3 and Decisions (line 40); README line 134 (`max_new_tokens=20`, CHECKED) | CHECKED |
| D10 | Unused keyword arguments (`**ignored`) raise one `UserWarning` listing their sorted names. | Unit Scope step 4; `docs/apple-silicon-limitations.md` section 5.3 (the Llama class ignores them silently, CHECKED lines 89 to 97) | CHECKED |
| D11 | The loop calls `forward` once for the prompt and once per fed token, and never after the last token. With no EOS, `max_new_tokens=6` makes 6 forward calls (1 prefill, 5 decode steps). | Unit Decisions (line 42); the loop of section 4, step 4 | CHECKED (by construction; test 13 counts) |
| D12 | Sampling is seeded: `seed` not None calls `mx.random.seed(seed)` before the prefill. | Unit Scope step 6 | CHECKED (`mx.random.seed` exists, P-6) |
| D13 | `sample_next` is called with keyword arguments `temperature`, `top_k`, `top_p` on every step. Greedy passes `temperature=0.0, top_k=0, top_p=1.0`. | I7 (`sample_next(logits, *, temperature, top_k, top_p)`, `modules/bonsai-mlx.md` line 270); `sampling.py` (read): greedy branch is `mx.argmax` | CHECKED (read) |
| D14 | `self.generation_defaults = load_generation_defaults(self.model_local_path, self.config.eos_token_id)` is the last statement of `__init__`. | Unit Scope (line 20); `plans/BMX-13.md` D11 (`generation_defaults` is not set in BMX-13); `plans/BMX-14.md` section 6.1 | CHECKED |
| D15 | `generate_ids` and `generate` are appended after `forward`. No line of BMX-13 or BMX-14 changes. | Unit Scope; `units/README.md` "Files that more than one unit changes" (`model.py`: BMX-13, then BMX-14, then BMX-15) | CHECKED |
| D16 | Batch size 1, one prefill per call, no padding, no mask (`attention_mask` is ignored with a warning, D10). | OP10; `modules/bonsai-mlx.md` line 301 | CHECKED |
| D17 | Extension, not in the unit text: a non-integer `input_ids` dtype raises `ValueError`. | Plan choice (open point OP-2). Reason: the unit's Why says the Llama class fails with unclear errors; without this check a float array fails inside the embedding indexing. BMX-14 OP-2 left the same case open | PLAN CHOICE |
| D18 | Extension, not in the unit text: `temperature`, `top_k` or `top_p` given while `do_sample` is False add their names to the one `UserWarning` of D10. | Plan choice (open point OP-3). Reason: the unit's Why names silent ignoring as the defect. Not in any criterion; one extra test (E1) | PLAN CHOICE |
| D19 | `max_new_tokens` accepts any `numbers.Integral` (so `np.int64` works) and rejects `bool`. | Plan choice (OP-4). Reason: `bool` is an `int` subclass; `np.int64` is not an `int` subclass but is `numbers.Integral` (P-6) | PLAN CHOICE |
| D20 | The test fixture is `tiny_pack_dir` (session, seed 0). The tests compute the greedy tokens `s` themselves and assert their precondition (8 distinct, none EOS). | `air_llm/tests/conftest.py` (CHECKED, read); BMX-14 criterion `test_greedy_tokens_are_distinct` (BMX-14 done); probe P-1 | CHECKED |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit and its blockers.** `units/BMX-15-generate-eos-stop.md` read in full. `blocked_by` is `[BMX-12, BMX-14]`; both have `status: done` (`plans/BMX-12.md` line 9, `plans/BMX-14.md` line 9). `unblocks` is `[BMX-18, BMX-20]`. `parallel_with` is `[BMX-19, MTC-02, MTC-09]`; each of the three names BMX-15 back (`units/BMX-19-parity-mlx-vlm-tiny.md` line 9, `units/MTC-02-export-torch-classes-on-macos.md` line 9, `units/MTC-09-mlx-llama-requires-mlx-persister.md` line 9). Wave 6 in `units/README.md` lists the same four units.
- **C-2 Who depends on BMX-15.** `grep` over `units/` finds `BMX-15` in `blocked_by` only in `units/BMX-18-demo-gate.md` (line 8) and `units/BMX-20-check-script.md` (line 8). No other unit names it as a blocker.
- **C-3 `model.py` at HEAD.** 93 lines. Imports: `warnings`, `mlx.core as mx`, `mlx.nn`, `AutoTokenizer`, and the names from `block`, `cache`, `config`, `hadamard`, `loader`, `source`. `__init__` ends with `self.tokenizer = AutoTokenizer.from_pretrained(...)`. The methods are `make_cache`, `_report`, `forward`; there is no `generation_defaults`, no `generate_ids` and no `generate`. Last changed by `52bbf43` (BMX-14), before it by `9973517` (BMX-13).
- **C-4 `sampling.py` (BMX-12, done).** `load_generation_defaults(pack_dir, config_eos_token_id=None)` returns a frozen `GenerationDefaults(eos_token_ids: tuple, do_sample: bool, temperature: float, top_k: int, top_p: float)`. `sample_next(logits, *, temperature=0.0, top_k=0, top_p=1.0)` validates the three values, returns `mx.argmax(logits, axis=-1)` when `temperature == 0`, else `mx.random.categorical(x)` after the top-k and top-p masks. For logits `(1, V)` both return shape `(1,)`. `do_sample` is read from the file and is not used as a default inside the module.
- **C-5 `forward`.** `model.py` `forward(input_ids, cache)` checks `ndim == 2`, `shape[0] == 1`, `shape[1] >= 1`; `cache.offset > 0 and L != 1` raises; `cache.offset + L > max_position_embeddings` raises. It returns float32 logits `(1, vocab)` and increments `cache.offset`. `make_cache()` returns `make_cache(self.config)` (`cache.py`, `BonsaiCache(layers=[None] * n, offset=0)`).
- **C-6 `tests/bonsai_fixtures.py`.** `EOS_IDS = (248046, 248044)`. `build_tiny_pack` writes `generation_config.json` with `do_sample: true`, `eos_token_id: [248046, 248044]`, `temperature: 1.0`, `top_k: 20`, `top_p: 0.95`, and a tokenizer with ids 248044 and 248046. `swap_lm_head_rows(src, dst, a, b)` copies every file of `src`, then swaps rows `a` and `b` of `language_model.lm_head.{weight,scales,biases}` and writes `model.safetensors` with the same metadata. The module imports no `mlx`.
- **C-7 `tests/conftest.py`.** `tiny_pack_dir` is a session fixture, `build_tiny_pack(..., seed=0)`, under `tmp_path_factory`.
- **C-8 `tests/test_bonsai_forward.py`.** Module fixture `model = AirLLMBonsaiMlx(tiny_pack_dir)`. `test_no_module_survives` (line 95) iterates `vars(model)` and `vars(model.weights)` and asserts that no value holds an `nn.Module`. `generation_defaults` is a frozen dataclass of tuple, bool, float and int, so it passes.
- **C-9 `tests/test_bonsai_model_init.py`.** `test_init_writes_nothing` copies the tiny pack, constructs `AirLLMBonsaiMlx(pack)` (line 48) and asserts the directory is unchanged. The new `__init__` line only reads JSON, so it writes nothing.
- **C-10 `hadamard.py` `HadamardQuantizedEmbedding.__call__`** (lines 50 to 66). It takes `indices`, calls `indices.reshape(-1)`, indexes `self.weight`, `self.scales` and `self.biases` with it, and returns float16 of shape `(*shape, hidden)`. No dtype check.
- **C-11 The Llama class.** `airllm_llama_mlx.py` line 290 `def generate(self, x, temperature=0, max_new_tokens=None, **kwargs)`; line 297 `if len(tokens) >= max_new_tokens:` (fails with `None`); line 301 `s = self.tokenizer.decode(...)`; line 302 `return s`. `docs/apple-silicon-limitations.md` section 5.3 (lines 89 to 97) lists the defects that the unit's Why names; B14 is line 240 and B15 is line 241.
- **C-12 README.** Line 134 `max_new_tokens=20` (quick start). Line 234: on macOS `generate()` takes the input ids positionally, ignores `streamer` and returns the decoded text.
- **C-13 The real pack, metadata only.** `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/generation_config.json` read: `do_sample: true`, `eos_token_id: [248046, 248044]`, `temperature: 1.0`, `top_k: 20`, `top_p: 0.95`, `bos_token_id` and `pad_token_id` 248044. `config.json` `text_config.eos_token_id` is 248044 (grep). The weight file was not opened.
- **C-14 `plans/DECISIONS.md`.** OP10 (line 23), OP1 (line 25), OP7 (line 28). Lines 42 and 86 say "OPEN" for OP1, and both are superseded by the Navigator decision of line 53 ("Torch import and default decoding": greedy unless `do_sample=True`, the pack's flag never a default), which the owner approved. Line 90 records the BMX-14 merge with "205 passed, 2 skipped".
- **C-15 Downstream units, read.**
  - BMX-18 (`units/BMX-18-demo-gate.md`): blocked by BMX-15 and BMX-16 (line 8); its closure criterion (the `linux-local` criterion that runs the test files of the closure) lists `tests/test_bonsai_generate.py`. Its criteria call `generate_ids(ids, max_new_tokens=6)` with `ids` from `apply_chat_template(..., return_tensors="np", return_dict=False)` (a NumPy array), and `s[4]` / `s[1]` swaps that expect `s[:4]` and `s[:1]`. Criterion 2 (line 33) tokenizes with `model.tokenizer(..., return_tensors="np")`; see OP-1.
  - BMX-20 (`units/BMX-20-check-script.md`): blocked by BMX-15 (line 8). Takes the EOS set from `model.generation_defaults.eos_token_ids` (line 40). Its `generated_ids` must equal `generate_ids` on the same input (its test `test_ids_equal_generate_ids` uses `[[1, 2, 3]]`, `max_new_tokens=4`).
  - BMX-22 (`units/BMX-22-readme-bonsai.md`): README example uses `apply_chat_template(..., return_dict=False)` and `model.generate(input_ids, max_new_tokens=64)` (line 32 states that `generate` takes token ids).
  - BMX-19: no `generate` call (grep of its unit and files). BMX-21 and DAM-02 call `scripts/bonsai_check.py` (BMX-20), not `generate` directly.
  - BMX-16 (`plans/BMX-16.md`, `planned` at `44df44b`, in implementation on `unit/BMX-16`): changes `auto_model.py`, `airllm/__init__.py` and `tests/test_bonsai_automodel.py`. It does not call `generate` (grep). Its AC1 replaces `hf_hub_download` with a fake that raises; the new `__init__` statement reads only the local `generation_config.json`, so AC1 still holds with BMX-15 in the tree.
  - BMX-17 (`units/BMX-17-hub-repo-source.md`): changes `source.py` and one test file. Its test `test_class_accepts_repo_id` constructs the class with a patched download that returns `tiny_pack_dir`.
- **C-16 Other plans that name `model.py`.** `plans/BMX-13.md` (done) section 6.1 and `plans/BMX-14.md` (done) section 6.1 both state the chain and the placement of BMX-15's lines. `plans/BMX-11.md` and `plans/BMX-12.md` name BMX-15 only as a consumer.
- **C-17 Docs.** `docs/apple-silicon-review.md` has no text on generation, EOS or sampling (grep empty).
- **C-18 Git.** At revision `HEAD` is `706c3e2` (`docs(BMX-15): draft plan`); `44df44b` committed BMX-16's plan as `planned`, and the branch `unit/BMX-16` exists. No code file changed after `1ad3b02`, so C-3 to C-10 hold. Neither file of this plan exists on any branch.

### 2.2 Probes (run in the Linux venv, outside the repository)

Interpreter `$HOME/.venvs/airllm-bonsai/bin/python` (Python 3.12.3, mlx 0.32.5, CPU device). The tiny pack was built by `build_tiny_pack(seed=0)` in a temporary directory and loaded by the current `AirLLMBonsaiMlx`. The probe ran for about 9 s.

- **P-1 Greedy tokens of the tiny pack.** Prompt `[[1, 2, 3]]`, prefill then 7 argmax feedbacks: `s = [101706, 113111, 86095, 133902, 136822, 12013, 218110, 108171]`. Pairwise distinct; none is 248044 or 248046. The precondition of the EOS tests holds for seed 0.
- **P-2 Swap at `s[3]` with 248046.** `swap_lm_head_rows(tiny, dst, s[3], 248046)`, then 8 greedy steps: `[101706, 113111, 86095, 248046, 18868, 155478, 135584, 84256]`. The first three are `s[:3]`, and the EOS is at step 3, so `generate_ids` with the default EOS set returns `s[:3]`.
- **P-3 Swap at `s[2]` with 248044.** `[101706, 113111, 248044, 151496, ...]`. The result is `s[:2]`.
- **P-4 Input dtypes.** `mx.array(np.array([[1, 2, 3]], dtype=np.int64))` has dtype `int64` and shape `(1, 3)`. `forward` on it gives logits equal to the `int32` input (maximum absolute difference 0.0; same argmax).
- **P-5 Empty input.** `mx.array([])` has shape `(0,)` and dtype `float32`. The empty-prompt check therefore has to look at the shape after the batch axis is added, not at the dtype.
- **P-6 MLX helpers.** `mx.array(mx.array)` works (dtype preserved). `mx.array([[1.0, 2.0]])` is float32. `mx.issubdtype(mx.int64, mx.integer)` and `mx.issubdtype(mx.int32, mx.integer)` are True; `mx.issubdtype(mx.float32, mx.integer)` is False. `hasattr(mx.array, "detach")` is False, and so is `hasattr(np.ndarray, "detach")`. `isinstance(np.int64(4), numbers.Integral)` is True, and so is `isinstance(True, numbers.Integral)`, which is why `bool` is excluded. `mx.random.seed` and `mx.random.categorical` are callable.
- **P-8 (reviser) Seeded sampling and inputs.** In the venv, outside the repository: `s` re-run equals P-1. Two runs of `mx.random.seed(7)`, prefill, then 4 steps of `sample_next(..., temperature=1.0, top_k=20, top_p=0.95)` with feedback both give `[159397, 222072, 233416, 238353]`. Assigning a counting wrapper to `mx.random.categorical` is seen by `sampling.py`'s `mx.random.categorical(...)` call (count 1). `model.tokenizer("a b c", return_tensors="np")` is a `BatchEncoding` with `["input_ids"] == [[1, 2, 3]]`; `apply_chat_template(..., return_tensors="np", return_dict=False)` is a `numpy.ndarray`.
- **P-7 Torch path.** `torch` 2.15.0+cpu imports in the venv. `mx.array(torch.tensor([[1, 2, 3]]).detach().cpu().numpy())` has dtype `int64` and shape `(1, 3)`.

### 2.3 Assumed (not run)

- **A-1** (now checked by the reviser, probe P-8) Two seeded sampled runs with `mx.random.seed(7)` give equal token lists on the CPU backend. Test 9 decides on the implementer's host.
- **A-2** The implementer's `s` equals P-1. The tests compute `s` themselves, so the value is not hard-coded; the precondition assert reports a change of seed.
- **A-3** The suite on `1ad3b02` plus this unit gives `220 passed, 2 skipped`: BMX-14's merge note (line 90 of `plans/DECISIONS.md`) reports 205 passed and 2 skipped, and this unit adds 15 tests. If BMX-16 is merged first, its 14 tests add to both numbers (`234 passed, 2 skipped`). Not re-run.
- **A-4** `pytest.warns` and `warnings.catch_warnings(record=True)` with `simplefilter("always")` record the warning once per call. Standard behaviour.
- **A-5** The real pack is not loaded by any test of this unit. Its `generate` behaviour is not run on this host; BMX-21 is the opt-in Linux smoke and DAM-02 the Mac comparison.
- **A-6** The `stacklevel` of the warning points at the caller of `generate_ids`. When called through `generate`, it points at `generate`. Not tested (OP-8).

## 3. Files to change

- `air_llm/airllm/bonsai_mlx/model.py` (modified): imports (step 1), two module-level helpers (step 2), one statement at the end of `__init__` (step 3), `generate_ids` and `generate` after `forward` (steps 4 and 5).
- `air_llm/tests/test_bonsai_generate.py` (new): the 13 criteria tests and two extra tests (step 6).

Not changed: `sampling.py` (BMX-12), `cache.py`, `hadamard.py`, `tests/conftest.py`, `tests/bonsai_fixtures.py` (BMX-02), `tests/test_bonsai_forward.py` (BMX-14), `source.py` and `airllm/__init__.py`. The three test files that BMX-14 and BMX-13 wrote are not edited.

## 4. Procedure

**Step 1. Imports of `model.py`.** Add `import numbers` above `import warnings`. Add `from airllm.bonsai_mlx.sampling import load_generation_defaults, sample_next` between the `loader` import and the `source` import. The block then reads, in order: `numbers`, `warnings`, the three third-party imports, then `block`, `cache`, `config`, `hadamard`, `loader`, `sampling`, `source`. Nothing else in the block changes.

**Step 2. Module-level helpers**, placed after the imports and before `class AirLLMBonsaiMlx`:

```python
def _as_mx_ids(input_ids) -> mx.array:
    if hasattr(input_ids, "detach") and hasattr(input_ids, "cpu"):  # a torch tensor; torch is not imported
        input_ids = input_ids.detach().cpu().numpy()
    return mx.array(input_ids)


def _eos_set(eos_token_id, default) -> set:
    if eos_token_id is None:
        return set(default)
    if isinstance(eos_token_id, (list, tuple)):
        return {int(t) for t in eos_token_id}
    return {int(eos_token_id)}
```

**Step 3. The last statement of `__init__`** (after the tokenizer line):

```python
        self.generation_defaults = load_generation_defaults(self.model_local_path, self.config.eos_token_id)
```

**Step 4. `generate_ids`**, after `forward`, indented as a method:

```python
    def generate_ids(self, input_ids, max_new_tokens=20, *, do_sample=False, temperature=None,
                     top_k=None, top_p=None, eos_token_id=None, seed=None, **ignored) -> list[int]:
        ids = _as_mx_ids(input_ids)
        if ids.ndim == 1:
            ids = ids.reshape(1, ids.shape[0])
        if ids.ndim != 2 or ids.shape[0] != 1 or ids.shape[1] < 1:
            raise ValueError(f"input_ids must have shape (L,) or (1, L) with L >= 1, found {tuple(ids.shape)}")
        if not mx.issubdtype(ids.dtype, mx.integer):
            raise ValueError(f"input_ids must hold integer token ids, found {ids.dtype}")
        if (not isinstance(max_new_tokens, numbers.Integral) or isinstance(max_new_tokens, bool)
                or max_new_tokens < 1):
            raise ValueError(f"max_new_tokens must be an int >= 1, found {max_new_tokens!r}")
        unused = list(ignored)
        if not do_sample:  # the sampling arguments do nothing in greedy decoding
            unused += [name for name, value in (("temperature", temperature), ("top_k", top_k),
                                                ("top_p", top_p)) if value is not None]
        if unused:
            warnings.warn(f"AirLLMBonsaiMlx.generate_ids ignores: {', '.join(sorted(unused))}",
                          UserWarning, stacklevel=2)
        eos = _eos_set(eos_token_id, self.generation_defaults.eos_token_ids)
        if seed is not None:
            mx.random.seed(seed)
        if do_sample:
            d = self.generation_defaults
            sampling = dict(temperature=d.temperature if temperature is None else temperature,
                            top_k=d.top_k if top_k is None else top_k,
                            top_p=d.top_p if top_p is None else top_p)
        else:
            sampling = dict(temperature=0.0, top_k=0, top_p=1.0)
        cache = self.make_cache()
        logits = self.forward(ids, cache)
        out = []
        for step in range(max_new_tokens):
            tok = int(sample_next(logits, **sampling).item())
            if tok in eos:
                break
            out.append(tok)
            if step + 1 < max_new_tokens:  # no forward after the last token
                logits = self.forward(mx.array([[tok]]), cache)
        return out
```

Order of the checks: shape, dtype, `max_new_tokens`, warnings, EOS set, seed, sampling arguments, then the prefill. Every invalid input fails before any prefill.

**Step 5. `generate`**, after `generate_ids`:

```python
    def generate(self, input_ids, max_new_tokens=20, **kwargs) -> str:
        return self.tokenizer.decode(self.generate_ids(input_ids, max_new_tokens, **kwargs),
                                     skip_special_tokens=True)
```

**Step 6. `air_llm/tests/test_bonsai_generate.py`** (new), with the tests of section 5. Imports: `warnings`, `mlx.core as mx`, `numpy as np`, `pytest`, `from airllm.bonsai_mlx import model as model_module`, `from airllm.bonsai_mlx.model import AirLLMBonsaiMlx`, `from .bonsai_fixtures import EOS_IDS, swap_lm_head_rows`. Helpers:

- `model` fixture (module scope): `AirLLMBonsaiMlx(tiny_pack_dir)`.
- `_forward_greedy(model, ids, n)`: calls `model.make_cache()` and `model.forward` directly, takes the argmax of the logits, feeds it back, and returns `n` tokens. It does not use `generate_ids`, so the tests compare two different paths.
- `_s(model)`: `s = _forward_greedy(model, [[1, 2, 3]], 8)`; asserts `len(set(s)) == 8` and no element is in `EOS_IDS`, with the message "precondition of BMX-14 and BMX-15 failed: change the seed of tiny_pack_dir".
- `_record_sample_next(monkeypatch)`: replaces `model_module.sample_next` with a recorder that stores the keyword arguments and calls the original; returns the list of recorded kwargs.

Step 7. Run `T tests/test_bonsai_generate.py` (expected `15 passed`, none skipped; the torch case runs because the venv has torch), then `T tests` (expected 0 failed; `220 passed, 2 skipped` on a base without BMX-16, `234 passed, 2 skipped` with BMX-16 merged, A-3). Then `git status --short` must show exactly `air_llm/airllm/bonsai_mlx/model.py` and `air_llm/tests/test_bonsai_generate.py`.

## 5. One test for each acceptance criterion

All tests are `linux-local` in `air_llm/tests/test_bonsai_generate.py`. `s` is `_s(model)`, and `tiny` is the `tiny_pack_dir` fixture.

| # | Criterion (unit) | Test | What it asserts |
|---|---|---|---|
| 1 | Runs to `max_new_tokens` without EOS | `test_runs_to_max_new_tokens_without_eos` | `generate_ids([[1,2,3]], max_new_tokens=6, eos_token_id=[])` is a list of 6 `int`, equal to `_forward_greedy(model, [[1,2,3]], 6)` |
| 2 | Stops at 248046 | `test_stops_at_eos_248046` | pack `swap_lm_head_rows(tiny, tmp_path/"eos246", s[3], 248046)`; `generate_ids([[1,2,3]], max_new_tokens=8) == s[:3]` |
| 3 | Stops at 248044 | `test_stops_at_eos_248044` | pack `swap_lm_head_rows(tiny, tmp_path/"eos244", s[2], 248044)`; the same call `== s[:2]` |
| 4 | Default EOS from `generation_config.json` | `test_default_eos_comes_from_generation_config` | `model.generation_defaults.eos_token_ids == (248046, 248044)` |
| 5 | Custom EOS | `test_custom_eos` | unswapped model, `generate_ids([[1,2,3]], max_new_tokens=8, eos_token_id=s[1]) == s[:1]` |
| 6 | Input forms | `test_input_forms` | `generate_ids(..., max_new_tokens=3, eos_token_id=[])` gives the same list for `[[1,2,3]]`, `[1,2,3]`, `np.array([[1,2,3]], dtype=np.int64)` and `mx.array([[1,2,3]])`. Then `torch = pytest.importorskip("torch")` and the same list for `torch.tensor([[1,2,3]])` (the four forms are asserted before the skip, see OP-10) |
| 7 | Invalid inputs | `test_invalid_inputs` | `ValueError` for `np.zeros((2,3), dtype=np.int64)`, for `[[1,2,3],[1,2,3]]`, for `[]`, for `[[]]`, and for `[[1,2,3]]` with `max_new_tokens=0` |
| 8 | Ignored kwargs warn | `test_ignored_kwargs_warn` | under `warnings.catch_warnings(record=True)` with `simplefilter("always")`, `generate_ids([[1,2,3]], max_new_tokens=2, attention_mask=[1,1,1], streamer=None)` records exactly one `UserWarning` whose text contains `attention_mask` and `streamer` |
| 9 | Sampling is seeded; greedy never calls `categorical` | `test_sampling_is_seeded` | `mx.random.categorical` is wrapped by a counter; two calls with `do_sample=True, seed=7, max_new_tokens=4, eos_token_id=[]` return equal lists of length 4, and the counter is > 0. Then a greedy call with the same `max_new_tokens` and `eos_token_id=[]` leaves the counter at 0, and every recorded `sample_next` call has `temperature == 0.0` |
| 10 | The pack's `do_sample` is not a default | `test_pack_do_sample_is_not_a_default` | `model.generation_defaults.do_sample is True`; with `_record_sample_next`, `generate_ids([[1,2,3]], max_new_tokens=2, eos_token_id=[])` records calls, all with `temperature == 0.0` |
| 11 | Sampling uses the pack defaults | `test_sampling_uses_pack_defaults` | with `_record_sample_next`, `generate_ids([[1,2,3]], max_new_tokens=3, do_sample=True, seed=7, eos_token_id=[])` records calls, every one equal to `{"temperature": 1.0, "top_k": 20, "top_p": 0.95}` |
| 12 | `generate` returns text | `test_generate_returns_text` | `isinstance(model.generate([[1,2,3]], max_new_tokens=3), str)` |
| 13 | No extra forward | `test_no_extra_forward` | `AirLLMBonsaiMlx.forward` is replaced at class level by a counting wrapper (`monkeypatch.setattr`); `generate_ids([[1,2,3]], max_new_tokens=6, eos_token_id=[])` makes exactly 6 calls |

Extra tests, not criteria, from D17 and D18:

- **E1** `test_sampling_args_without_do_sample_warn`: `generate_ids([[1,2,3]], max_new_tokens=2, eos_token_id=[], temperature=0.7)` records one `UserWarning` whose text contains `temperature`, and returns the same list as the call without it.
- **E2** `test_non_integer_ids_raise`: `generate_ids([[1.0, 2.0, 3.0]], max_new_tokens=2)` raises `ValueError`.

## 6. Agreement with the downstream units and the shared files

**6.1 `model.py`: BMX-13 (done), BMX-14 (done), BMX-15 (this plan).** `units/README.md` lists the chain BMX-13, BMX-14, BMX-15. `blocked_by` fixes it: BMX-15 is blocked by BMX-14, which is blocked by BMX-13. The two merge orders are therefore one order, and the check is that BMX-15's text does not touch BMX-13's or BMX-14's lines:

- **BMX-13's lines.** `__init__` as it is: BMX-15 adds one statement after its last line (the tokenizer). The import block: BMX-15 adds one line between `loader` and `source`; BMX-13's lines are unchanged.
- **BMX-14's lines.** `make_cache`, `_report` and `forward` are unchanged. The new methods sit after `forward`, the last method of the class. `forward` reads `cache.offset` and returns logits; `generate_ids` only calls `make_cache()` and `forward()`, as `plans/BMX-14.md` section 6.2 expects.
- **Without BMX-14** the new methods would call a missing `forward`; this is why the blocker is needed, not the file order (the same reasoning as `plans/BMX-14.md` section 6.1).
- **Tests of BMX-13 and BMX-14.** `test_bonsai_model_init.py` constructs the class and checks no write (`test_init_writes_nothing`); the new statement only reads JSON. `test_bonsai_forward.py` `test_no_module_survives` checks `vars(model)`; `generation_defaults` is not an `nn.Module` (C-8). Both pass with the new file in the tree.

**6.2 Shared files that BMX-15 does not change.** `tests/conftest.py` (MXP-01, BMX-02), `bonsai_mlx/sampling.py` (BMX-12), `tests/bonsai_fixtures.py` (BMX-02), `tests/test_bonsai_forward.py` (BMX-14). BMX-15 uses them and does not edit them.

**6.3 Units without a shared file but with the same class.** Their order against BMX-15 is free. Each passes in either order:

- **BMX-16** (`plans/BMX-16.md`, `planned`, in implementation on `unit/BMX-16`; blocked by BMX-13 and MXP-05). It changes `auto_model.py`, `airllm/__init__.py` and its own test file. Its tests construct the class on a local pack (or replace it with a stub) and never call `generate` (grep of the unit and the plan). With BMX-15 in the tree, the construction also reads the pack's local `generation_config.json`, which exists in the tiny pack and makes no hub call, so BMX-16's fakes that raise on `hf_hub_download` and `AutoConfig` stay unused. Either merge order passes; neither unit's text changes a line of the other's files.
- **BMX-17** (blocked by BMX-13). It changes `source.py` and one test file. Its test `test_class_accepts_repo_id` constructs the class with a download that returns `tiny_pack_dir`, so the file is there. If a download ever lacked `generation_config.json`, `load_generation_defaults` returns the fallback set and does not fail.
- **BMX-19** (blocked by BMX-14, parallel with BMX-15). It adds one test file and uses `forward` only.
- **MTC-02 and MTC-09**: no class use.

**6.4 Downstream consumers of `generate` and `generate_ids`.**

- **BMX-18** (demo gate; blocked by BMX-15 and BMX-16). Its demo script and its criteria use `generate_ids` on a NumPy array from `apply_chat_template(..., return_tensors="np", return_dict=False)` (D7, P-4), and `generate` returns a `str` (D6). Its swap criteria `s[4]` with 248046 and `s[1]` with 248044 expect `s[:4]` and `s[:1]`, which is the rule of P-2 and P-3. Criterion 2 of its unit (line 33) tokenizes with `model.tokenizer(..., return_tensors="np")` and passes a variable named `input_ids` to `generate`. The tokenizer returns a `BatchEncoding` (P-8), so `input_ids` is its `["input_ids"]` entry, a NumPy array of shape `(1, 3)`, which D7 accepts (OP-1). No unit text changes.
- **BMX-20** (check script; blocked by BMX-15). Its `generated_ids` must equal `generate_ids` for the same input (its line 40 and its test `test_ids_equal_generate_ids`). Its `reference_run` takes the EOS set from `generation_defaults.eos_token_ids` and stops at the first token of that set without returning it, which is the rule of D4 and D5. Its decoding is greedy, which matches D2. Its `--max-new-tokens` default of 20 matches D9.
- **BMX-22** (README). Its example applies the chat template to get an array, then calls `generate(input_ids, max_new_tokens=64)` and prints the text (D6, D7). Its options text ("greedy by default; `do_sample=True` uses 1.0, 20, 0.95 from the pack; stops at 248046 or 248044") is the behaviour of D2, D3 and D4.
- **BMX-21 and DAM-02** call `scripts/bonsai_check.py` (BMX-20), not `generate`. Nothing in this plan changes their inputs.
- **BMX-19**: no `generate` call.

## 7. Review parts

One part. The change is two methods and a statement in one file, and every test uses the same tiny pack and the same `model` fixture.

- **Part 1: generate and its tests.** Steps 1 to 7 (section 4). Tests: the 13 criteria of section 5 and the two extra tests E1 and E2.

## 8. Open points

All are settled by the planner with the simplest option. None needs a person.

- **OP-1. `generate_ids` takes no mapping.** This plan accepts `mx.array`, NumPy arrays, nested lists and tensors only, as the unit says (Scope step 1). BMX-18's criterion 2 names the value it passes `input_ids`; read with P-8, that is the `["input_ids"]` entry of the tokenizer's `BatchEncoding`, a NumPy array, so BMX-18 needs no change and no unit text is edited. Reason: accepting a mapping would add a second input form that no unit needs.
- **OP-2. Non-integer ids raise `ValueError` (D17).** Reason: the unit's Why describes unclear failures of the Llama class; without the check a float array fails inside the embedding. One line, tested by E2.
- **OP-3. Sampling arguments given without `do_sample` warn (D18).** The unit's Scope step 6 says the greedy step "uses temperature=0" and does not say what happens to the caller's value. Decided: the value is ignored and named in the same `UserWarning` as the `**ignored` names, so no value is ignored silently (the Why of the unit). Tested by E1 only; no criterion is changed.
- **OP-4. `max_new_tokens` type (D19).** Any `numbers.Integral` is accepted, which covers `np.int64`; `bool` is rejected. Reason: `isinstance(x, int)` would reject NumPy integers, and `bool` is a trap (`True` is 1).
- **OP-5. Sampling arguments are validated at the first `sample_next` call.** A negative temperature with `do_sample=True` raises `ValueError` after the prefill, not before it. Decided: rely on `sample_next` (I7 names it the validator). Reason: validating twice would duplicate the rules of `sampling.py`; the cost is one prefill on invalid input only.
- **OP-6. The context limit is checked by `forward`.** With a prompt of length `L`, the last feed is at position `L + max_new_tokens - 2`, so a `ValueError` from `forward` appears only when `L + max_new_tokens - 1 > max_position_embeddings`, during the decode loop. Decided: no upfront check (OP10 accepts a `ValueError` at that point).
- **OP-7. EOS given as a tuple or as NumPy integers.** Accepted and converted with `int()`. An empty tuple or list disables the stop.
- **OP-8. Warning location.** With `stacklevel=2`, the warning points to the caller of `generate_ids`; through `generate` it points to `generate`. Decided: keep `stacklevel=2`. Not tested.
- **OP-9. `seed` applies to greedy calls too.** `mx.random.seed` runs whenever `seed` is given (unit Scope step 6). No effect on greedy output; no change.
- **OP-10. The torch case inside `test_input_forms`.** The four non-torch forms are asserted first; `pytest.importorskip("torch")` then skips only the last step if torch is missing. Reason: the criterion names one test. The venv has torch (P-7), so the test runs in full.
- **OP-11. The real pack.** No test of this unit reads it; the unit has no `linux-local (pack)` criterion. BMX-21 is the opt-in Linux check, DAM-02 the Mac comparison (A-5).
- **OP-12. Unit criterion 9 combines two claims.** It is implemented as two checks in one test: two seeded sampled runs are equal, and a greedy run never calls `mx.random.categorical` and passes `temperature=0.0`. Reason: the criterion's wording asks for both in one test.

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit, its blockers and parallel units (C-1); the dependents of BMX-15 (C-2); the code of `model.py`, `sampling.py`, `cache.py`, `hadamard.py`, the fixtures, `conftest.py` and the tests of BMX-13 and BMX-14 (C-3 to C-9); the Llama class's line numbers, the README lines and the limitations doc (C-11, C-12); the real pack's `generation_config.json` and the `config.json` EOS, metadata only (C-13); the decisions file (C-14); the downstream units (C-15); the other plans naming `model.py` (C-16); git state (C-18). The probes P-1 to P-8 checked the greedy tokens, the EOS swaps, the input dtypes, the MLX and NumPy helpers and the torch path on the tiny pack.

Assumed, not run: that the implementer's tokens equal P-1 (A-2); the suite count (A-3); the warning counts (A-4); the real pack (A-5); the warning location (A-6). Each has a test, a later unit or an open point that decides it.
