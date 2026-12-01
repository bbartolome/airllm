---
id: LMX-01
title: "Tiny random Llama checkpoint that runs generate through the MLX class on Linux"
unit: units/LMX-01-tiny-llama-generate.md
module: llama-mlx
phase: phase:llama-harness
milestone: M6
based_on: b98d9f9f23875acc2e0ff89e2b75938e394cced9
status: planned
---

# LMX-01 — Plan: tiny Llama generate harness

This plan implements `units/LMX-01-tiny-llama-generate.md`. It adds two new files under `air_llm/tests/` and changes no other file. No code under `air_llm/airllm/` changes. The unit pins today's behaviour, including the `TypeError` of `generate` without `max_new_tokens`, which LMX-05 fixes.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Scope: two new files, no product code. The tests pin current behaviour. | Unit LMX-01, Scope and Out of scope; `modules/llama-mlx.md`, "Testing principles" |
| D2 | Interface J1 is exact: `TINY_LLAMA_CONFIG`, `build_tiny_llama(dst, *, seed=0, config_overrides=None, extra_tensors=None) -> Path`, `use_mlx_persister(monkeypatch) -> None`. Tensor names are the Hugging Face names that J1 lists. | `modules/llama-mlx.md`, J1 (lines 30 to 49); unit LMX-01, Scope bullet 1 |
| D3 | Weights: one `torch.manual_seed(seed)`; matrices `torch.randn(shape) * 0.05`; norm weights `1 + 0.05 * torch.randn(shape)`; float32; saved with `safetensors.torch.save_file` as `model.safetensors`. | Unit LMX-01, Scope bullet 3 |
| D4 | Tokenizer: `tokenizers` WordLevel with the vocabulary of the unit; `tokenizer_config.json` with `tokenizer_class` `PreTrainedTokenizerFast`. | Unit LMX-01, Scope bullet 4; `units/README.md`, V12 |
| D5 | The MLX persister is selected by patching the module global. No unit changes how the persister is chosen. | Unit LMX-01, Decisions 1; `modules/llama-mlx.md`, "Cross-cutting decisions" (line 53); `air_llm/airllm/persist/model_persister.py` lines 4 and 11 to 30 |
| D6 | The split writes to `<tmp>/splitted_model`. No test writes into the repository. | Unit LMX-01, Decisions 3; `modules/llama-mlx.md`, "Testing principles" |
| D7 | `AutoConfig` and `AutoTokenizer` read the local directory. No network. | Unit LMX-01, Decisions 5; `modules/llama-mlx.md`, "Testing principles" |
| D8 | The test that pins the `TypeError` keeps the name `test_missing_max_new_tokens_raises_today`, so LMX-05 can replace it by name. | Unit LMX-01, Decisions 4; `units/README.md`, "Files that more than one unit changes" (row `test_mlx_llama_generate.py`) |
| D9 | Check command T, tag `linux-local`. The test file starts with `pytest.importorskip("mlx.core")`. The conftest of MXP-01 loads the real MLX before collection. | `units/README.md`, "Test environments" and command T; `plans/MXP-01.md` D4; unit LMX-01, Scope bullet 2 |
| D10 | Tests assert types, shapes, ranges and equality of token ids. They assert no numeric token value and no generated string. Determinism compares ids. Reason: the six-word vocabulary decodes almost every id to `""` (2.1, C-8), and later units move the numerics (L1, L2, L3, L12). Decided in this plan, simplest option. | Unit LMX-01, AC 2 and 3 ("the same 3 tokens"); `modules/llama-mlx.md`, "Testing principles" (numeric fixes carry their own references) |
| D11 | Mock path: the test file needs the conftest, so the mock never loads it. The fixtures module imports `torch` and `safetensors` at top level and imports `mlx` only inside `use_mlx_persister`. This plan changes no function that the mock path runs. | `modules/llama-mlx.md`, "Cross-cutting decisions" (mock path, line 54); `air_llm/tests/test_mlx_rope_theta.py` lines 22 to 51 |
| D12 | `extra_tensors` consume no random numbers and replace a default tensor of the same name. The default tensors are drawn in a fixed order. `config_overrides` is a shallow merge into `TINY_LLAMA_CONFIG`, written verbatim to `config.json`. Two checkpoints with the same seed differ only by the extra tensors, which LMX-04 needs. Decided in this plan, simplest option. | Unit LMX-04, AC 4 (`test_bias_changes_output`); `modules/llama-mlx.md`, J1 comment ("let later units add ...") |
| D13 | The unit is blocked by MXP-01 only. It is the gate of `phase:llama-harness`. | Unit LMX-01 front matter; `units/README.md`, "Phases" (row `phase:llama-harness`); `plans/QUEUE.md` line 18 |
| D14 | `use_mlx_persister` patches `model_persister` in `air_llm.airllm.persist`, the package tree from which the tests import `AirLLMLlamaMlx`. It does not patch the top-level `airllm.persist`, which `test_kimi_k3_split.py` uses. | Decided in this plan from 2.1, C-6 (module identity, checked) |
| D15 | `generate` is greedy (`temperature` is unused) and returns `str`. The tests use the defaults and check the type. | `modules/llama-mlx.md`, "Cross-cutting decisions" (line 55: decoding stays greedy, `temperature` stays unused); `air_llm/airllm/airllm_llama_mlx.py` lines 290 to 302 (C-2). OP1 and OP10 of `plans/DECISIONS.md` are Bonsai decisions and do not apply here; OP7 only cites line 302 of this class as the model for Bonsai. |

`plans/DECISIONS.md` has no entry that names LMX-01 (searched). The entries that touch this module are OP2 (module kept, LMX units in the waves; lines 8 to 9) and the Navigator decisions on the persister (MTC-OP1; lines 49 to 51), which change nothing in this unit.

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** Read in full: the unit file, `modules/llama-mlx.md`, `units/README.md`, `plans/MXP-01.md` (structure), `plans/DECISIONS.md`, `plans/QUEUE.md`, the unit files of LMX-02 to LMX-06 and LMX-08, MTC-03 and MTC-09, and the first lines of `plans/BMX-02.md` (for the fixture path). Docs: see 2.2.
- **C-2** Current code, `air_llm/airllm/airllm_llama_mlx.py` (read): lines 233 to 236 (`device="cuda:0"`, `compression=None`); 247 to 252 (`find_or_create_local_splitted_path` with `layer_shards_saving_path=None`); 67 (`getattr(config, "rope_theta", None)`); 290 to 302 (`generate(self, x, temperature=0, max_new_tokens=None)`, `len(tokens) >= max_new_tokens`, decode); 309 and 315 to 317 (causal mask cast to the dtype of a fresh float32 embedding, L3); 320 and 323 (embedding load); 347 to 348 and 437 to 438 (`['layers'][il]`, `['layers'][i]`); 365 to 368 and 379 to 382 (norm and output load).
- **C-3** Persister (read): `persist/model_persister.py` line 4 (the global, `None` at import) and 11 to 30 (Linux gives `SafetensorModelPersister`, darwin `MlxModelPersister`). `persist/mlx_model_persister.py`: `persist_model` lines 77 to 88 (`np.savez(... layer_name + 'mlx')`, which gives `<layer>.mlx.npz` because the layer name ends with a dot; marker `<layer>.mlx.done`); `load_model` lines 91 to 113 (reads `<layer>.mlx.npz`, `map_torch_to_mlx`, `tree_unflatten` at line 102).
- **C-4** Split, `air_llm/airllm/utils.py` (read): line 596 (`<checkpoint>/splitted_model`); 612 to 617 (a single `model.safetensors` maps every key to one file); 646 (layer names get a trailing `.`); 651 to 667 (drop and sort); 740 to 836 (the loop); 817 to 820 (the single-file branch reads only the layer's keys, the LMX-07 change, merged in commit `534703b`); 854 to 931 (`find_or_create_local_splitted_path`; a local directory holding `model.safetensors` is split in place, lines 879 to 888).
- **C-5** `mlx` 0.32.5 `tree_unflatten` (`mlx/utils.py` in the venv, lines 232 to 245): an integer-keyed list is padded with `{}` up to its largest index. So `['layers'][il]` is valid for each layer's shard. CHECKED by reading and by probe C-8.
- **C-6** Module identity. `air_llm/tests/test_kimi_k3_split.py` lines 25 to 35 import and patch the top-level package `airllm` (a stub that skips `airllm/__init__.py`). `air_llm/tests/test_mlx_rope_theta.py` line 53 imports `..airllm.airllm_llama_mlx`, which is the `air_llm.airllm` tree. Probe in the venv (Python 3.12.3, `python -I`, run from `/tmp`): `airllm.persist.model_persister is air_llm.airllm.persist.model_persister` is `False`, and both have the same `__file__`. So a patch in one tree does not reach the other. The kimi module-level patch does not leak into the LMX-01 tests, and `use_mlx_persister` must patch the `air_llm.airllm` tree (D14).
- **C-7** `mlx` 0.32.5 with `mlx-cpu` 0.32.5 imports in the venv on this host (Linux, aarch64); the default device is `cpu`. Probe.
- **C-8** End-to-end probe, outside the repository (files under `/tmp/lmx01-probe-*`): a tiny checkpoint built with J1 and the unit's vocabulary; the global was `None` before the patch; then the global was set to `MlxModelPersister`. Results:
  - `generate(np.array([[1, 3, 4]]), max_new_tokens=3)` returns a `str`. The value is `""`: the ids it yields (67, 7, 118) are not in the six-word vocabulary.
  - `model_generate(mx.array([[1, 3, 4]]))` yields three `mx.array` of shape `(1,)` with values 67, 7 and 118, all in `[0, 128)`.
  - A second model object on the same directory yields the same three ids.
  - `generate(mx.array([[1, 3, 4]]))` raises `TypeError: '>=' not supported between instances of 'int' and 'NoneType'`.
  - The split directory holds `lm_head`, `model.embed_tokens`, `model.layers.0`, `model.layers.1` and `model.norm`, each with `.mlx.npz` and `.mlx.done`.

  So assumption A1 of `units/README.md` (`AirLLMLlamaMlx` runs on Linux with the persister patched) holds on this host. The probe used its own weight draws, so the implementer's ids will differ. No test pins them.
- **C-9** Transformers 5.24.1 config behaviour (probe, same venv, four configs). A top-level `rope_theta` is **not** an attribute of the config: `getattr(cfg, "rope_theta", None)` is absent for 10000.0, for 500000.0 and when the key is missing. The value is stored in `config.rope_parameters["rope_theta"]`, and 10000.0 is filled in when the key is missing (`transformers/modeling_rope_utils.py`, `standardize_rope_params`, around line 806). `config.rope_scaling` is a property that returns `rope_parameters` (`transformers/configuration_utils.py`, around line 723), so it is never `None`. A llama3 `rope_scaling` in the JSON becomes `rope_parameters` with `rope_type` `llama3`. No Python warning is raised. A `original_max_position_embeddings` (8192) above `max_position_embeddings` (256) is logged by transformers, not raised. Consequence: line 67 of `airllm_llama_mlx.py` gets `None` on every config of this version, so the class uses 10000 for every checkpoint, including Llama 3 (500000). See OP-a.
- **C-10** Consumers of `tests/mlx_llama_fixtures.py` (grep of `units/`, `modules/`, `plans/`): LMX-03, LMX-04, LMX-05 and LMX-06 use it; MTC-09 and the BMX-02 plan name it in text. No unit other than LMX-01 changes it. On HEAD, `air_llm/tests/` has no `mlx_llama_*` file and `plans/` has no `LMX-01.md`.
- **C-11** `units/MTC-03-base-class-requires-safetensors.md` line 31 says that LMX-01's `use_mlx_persister` puts an MLX persister in the global and undoes it. D5 (a monkeypatch, undone at teardown) matches that.
- **C-12** `air_llm/__init__.py` is empty. `air_llm/tests/__init__.py` exists, so pytest imports the test package as `air_llm.tests`, as MXP-01 C-n shows for the conftest.
- **C-13** LMX-07 is done (commit `534703b`, `plans/LMX-07.md`). The LMX-01 checkpoint takes its single-file branch (C-4). LMX-01 does not depend on that change's order: the shard names are the same before and after it, and AC 4 checks only names.
- **C-14** `git status --short` is empty at HEAD `b98d9f9`; neither new file exists.

### 2.2 Read from the docs, not run

- `docs/apple-silicon-limitations.md`: row P9 (line 255), rows L1 to L12 (lines 124 to 135), and the Mistral and head-dimension row P15 (line 261).
- `docs/apple-silicon-review.md`: the Llama rows (lines 28 to 35, read with grep). They say that `rope_scaling` is never read and that batch size above 1 fails. Neither changes LMX-01.

### 2.3 Assumed (not run)

- **A-1** The combined run `T tests/test_mlx_llama_generate.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py` passes with no leak. Based on C-6. Not run.
- **A-2** The same tests pass on Apple silicon with Metal (MXP-07 CI and DAM-01). They assert no numeric value (D10). Not run on a Mac.
- **A-3** pytest imports `air_llm/tests/mlx_llama_fixtures.py` as a sibling of the test module, so `from .mlx_llama_fixtures import ...` resolves. Same mechanism as MXP-01 C-n. Not run for this file.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/tests/mlx_llama_fixtures.py` (new). Step 1.
2. `air_llm/tests/test_mlx_llama_generate.py` (new). Step 2.

Not changed: everything under `air_llm/airllm/`, `air_llm/tests/conftest.py`, `test_mlx_rope_theta.py`, `test_mlx_input_types.py`, `test_kimi_k3_split.py`, `test_qwen3_8_split.py`, `README.md`, `docs/`, `units/`, `modules/`. This plan file is committed by the orchestrator.

## 4. Procedure

The implementer works in the worktree of `unit/LMX-01`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Create `air_llm/tests/mlx_llama_fixtures.py`.** Its content, in this order:

- A module docstring, `from __future__ import annotations`, and the imports `json`, `pathlib.Path`, `torch`, `safetensors.torch.save_file`, and `from tokenizers import Tokenizer, models, pre_tokenizers` (used in item 6 below). No `mlx` import at module level (D11).
- `TINY_LLAMA_CONFIG`, exactly the J1 dict of `modules/llama-mlx.md` (architectures `LlamaForCausalLM`, `model_type` `llama`, hidden 64, intermediate 128, 2 layers, 4 heads, 2 key/value heads, vocab 128, `rms_norm_eps` 1e-05, `rope_theta` 10000.0, `max_position_embeddings` 256, `tie_word_embeddings` False, `bos_token_id` 1, `eos_token_id` 2).
- `_VOCAB = {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "c": 5}`.
- `build_tiny_llama(dst, *, seed=0, config_overrides=None, extra_tensors=None) -> Path`:
  1. `dst = Path(dst)`; `mkdir(parents=True, exist_ok=True)`.
  2. `cfg = {**TINY_LLAMA_CONFIG, **(config_overrides or {})}`; write `config.json` from `cfg` (D12).
  3. Shapes come from `cfg`: `head_dim = hidden_size // num_attention_heads`; q and o use `heads * head_dim`; k and v use `kv_heads * head_dim`; MLP uses `intermediate_size`; the vocabulary is `vocab_size`.
  4. `torch.manual_seed(seed)`. Draw the tensors in this order, each once: `model.embed_tokens.weight`; for each layer `i`, `self_attn.{q,k,v,o}_proj.weight`, `mlp.{gate,up,down}_proj.weight`, `input_layernorm.weight`, `post_attention_layernorm.weight`; then `model.norm.weight`, `lm_head.weight`. Matrices are `torch.randn(shape) * 0.05`; norm weights are `1 + 0.05 * torch.randn(shape)` (D3).
  5. `tensors.update(extra_tensors or {})` (D12). Save with `save_file({k: v.float().contiguous() for k, v in tensors.items()}, str(dst / "model.safetensors"))`.
  6. Tokenizer: `tokenizers.Tokenizer(models.WordLevel(_VOCAB, unk_token="<unk>"))`, `pre_tokenizer = pre_tokenizers.Whitespace()`, `save(dst / "tokenizer.json")`. Then `tokenizer_config.json` with `tokenizer_class` `PreTrainedTokenizerFast`, `unk_token` `<unk>`, `bos_token` `<s>`, `eos_token` `</s>`. This is the probe of C-8.
  7. Return `dst`.
- `use_mlx_persister(monkeypatch) -> None`. A lazy import inside the function, so `mlx` is not imported at module import:
  ```python
  from ..airllm.persist import model_persister as persist_module
  from ..airllm.persist.mlx_model_persister import MlxModelPersister
  monkeypatch.setattr(persist_module, "model_persister", MlxModelPersister())
  ```
  D14 is why the import is relative to `air_llm.airllm`. `from ..airllm.persist import model_persister` gives the submodule, as `persist/__init__.py` line 1 binds it.

**Step 2. Create `air_llm/tests/test_mlx_llama_generate.py`.** Its content, in this order:

- A module docstring. Then `import numpy as np` and `import pytest`, then `pytest.importorskip("mlx.core")`, then `import mlx.core as mx` (D9). After that come the package imports, each marked `# noqa: E402`: `AirLLMLlamaMlx` from `..airllm.airllm_llama_mlx`; `model_persister as persist_module` from `..airllm.persist`; `MlxModelPersister` from `..airllm.persist.mlx_model_persister`; `build_tiny_llama` and `use_mlx_persister` from `.mlx_llama_fixtures`.
- `PROMPT = np.array([[1, 3, 4]])`, and `SPLIT_FILES = ["model.embed_tokens", "model.layers.0", "model.layers.1", "model.norm", "lm_head"]`.
- Fixture `tiny_dir(tmp_path, monkeypatch)`: `use_mlx_persister(monkeypatch)`, then `return build_tiny_llama(tmp_path / "tiny")`.
- Helper `_ids(model, n=3)`: the first `n` greedy ids from `model.model_generate(mx.array([[1, 3, 4]]))`, as Python ints (D10). `model_generate` is an unbounded generator, so the helper stops after `n` items (`itertools.islice`); test 2 below does the same.
- The six tests, each with one assertion group:
  1. `test_generate_returns_text(tiny_dir)`: `AirLLMLlamaMlx(str(tiny_dir)).generate(PROMPT, max_new_tokens=3)` is a `str`.
  2. `test_model_generate_yields_tokens(tiny_dir)`: take 3 items from `model_generate(mx.array([[1, 3, 4]]))`; each is an `mx.array` with `shape == (1,)` and `0 <= int(item.item()) < 128`.
  3. `test_generation_is_deterministic(tiny_dir)`: `_ids` of two `AirLLMLlamaMlx(str(tiny_dir))` objects are equal and have length 3.
  4. `test_split_files_exist(tiny_dir)`: construct the model; for each name in `SPLIT_FILES`, `splitted_model/<name>.mlx.npz` and `splitted_model/<name>.mlx.done` exist.
  5. `test_missing_max_new_tokens_raises_today(tiny_dir)`: `pytest.raises(TypeError)` around `generate(PROMPT)`. The comment names L11 and LMX-05 (D8).
  6. `test_persister_patch_is_undone()`: `before = persist_module.model_persister`; inside `with pytest.MonkeyPatch.context() as mp:` call `use_mlx_persister(mp)` and assert `isinstance(persist_module.model_persister, MlxModelPersister)`; after the block assert `persist_module.model_persister is before`. The context uses the same undo as the `monkeypatch` fixture (OP-c).

Each test builds its own checkpoint in its own `tmp_path`. No test uses state from another.

**Step 3. Run the checks** of section 5. Use `-rs`. A skip of the LMX-01 file is a failure, because `importorskip` must not fire in the venv. Then run the combined command of AC 7 in both orders.

**Step 4. Check the tree.** `git status --short` must show exactly:

```
?? air_llm/tests/mlx_llama_fixtures.py
?? air_llm/tests/test_mlx_llama_generate.py
```

No `splitted_model` directory and no `__pycache__` inside the repository (`PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` in T).

**Step 5. Report.** The implementer does not commit. The orchestrator commits the two files by path, on `unit/LMX-01`.

## 5. One test for each acceptance criterion

Each criterion has one test. The command T is `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -rs -p no:cacheprovider <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_mlx_llama_generate.py::test_generate_returns_text` | `1 passed` | new (Step 2, item 1) |
| AC2 | `linux-local` | `T tests/test_mlx_llama_generate.py::test_model_generate_yields_tokens` | `1 passed` | new (item 2) |
| AC3 | `linux-local` | `T tests/test_mlx_llama_generate.py::test_generation_is_deterministic` | `1 passed` | new (item 3) |
| AC4 | `linux-local` | `T tests/test_mlx_llama_generate.py::test_split_files_exist` | `1 passed` | new (item 4) |
| AC5 | `linux-local` | `T tests/test_mlx_llama_generate.py::test_missing_max_new_tokens_raises_today` | `1 passed` | new (item 5) |
| AC6 | `linux-local` | `T tests/test_mlx_llama_generate.py::test_persister_patch_is_undone` | `1 passed` | new (item 6) |
| AC7 | `linux-local` | `T tests/test_mlx_llama_generate.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py` | all pass, no skip | suite-level (A-1) |

Further checks that are not criteria:

- The demo command `T tests/test_mlx_llama_generate.py` gives `6 passed`.
- The reverse order `T tests/test_qwen3_8_split.py tests/test_kimi_k3_split.py tests/test_mlx_llama_generate.py` also passes. This shows that no order matters (D14).
- Negative control: replace `monkeypatch.setattr` in `use_mlx_persister` by a plain assignment. AC6 must then fail, because the global stays patched. The implementer records the result in the report only.
- Whole suite, `T tests --deselect tests/test_automodel.py`: 6 passed more than before this unit, and no new failure. The counts of earlier units decide the total.

## 6. Review parts

The plan is small, so it has one part.

**Part 1 — fixture module and generate tests.**
- Steps: Step 1 (`air_llm/tests/mlx_llama_fixtures.py`), Step 2 (`air_llm/tests/test_mlx_llama_generate.py`), Step 3 (run the checks), Step 4 (tree check), Step 5 (report).
- Tests: AC1 `::test_generate_returns_text`, AC2 `::test_model_generate_yields_tokens`, AC3 `::test_generation_is_deterministic`, AC4 `::test_split_files_exist`, AC5 `::test_missing_max_new_tokens_raises_today`, AC6 `::test_persister_patch_is_undone`, AC7 the combined run `T tests/test_mlx_llama_generate.py tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py`.
- The reviewer checks that the diff adds only the two files, that the fixture matches J1 exactly (config, signature, tensor names), that `use_mlx_persister` patches the `air_llm.airllm` tree through `monkeypatch` (D14), and that AC1 to AC7 are green with no skip.

## 7. Agreement with the downstream and parallel units

**Shared file `air_llm/tests/test_mlx_llama_generate.py`.** The units that change it, in the order that `units/README.md` gives:

- LMX-03 appends tests (`blocked_by` [LMX-01, LMX-02]).
- LMX-04 appends tests (`blocked_by` [LMX-03]).
- LMX-05 appends tests and replaces `test_missing_max_new_tokens_raises_today` by name (`blocked_by` [LMX-04]).
- LMX-06 appends tests (`blocked_by` [LMX-05]).

Each of these is a blocker of the next, so the orchestrator never merges them in another order. The file is correct alone and after each of them: its tests are self-contained, and the name of the `TypeError` test is the one LMX-05 replaces. The later units add imports to the top import block. They do not change the names or fixtures given here.

**Shared file `air_llm/tests/mlx_llama_fixtures.py`.** No other unit changes it (C-10). LMX-03, LMX-04, LMX-05 and LMX-06 only call it. They use `config_overrides` for `rope_scaling`, `attention_bias` and `mlp_bias`, and `extra_tensors` for the bias tensors. The keys are Hugging Face names and are written verbatim (D2, D12).

**`air_llm/airllm/airllm_llama_mlx.py`** (LMX-02 in parallel; LMX-03 to LMX-06 and MTC-09 after). LMX-01 does not change it. The LMX-01 tests stay green in each state of these units, in either merge order with LMX-02:

- The fixture writes `rope_theta` 10000.0. Before LMX-02 the class reads nothing and falls back to 10000 (C-9). After LMX-02 it reads `rope_parameters["rope_theta"]`, which is also 10000.0. The value is the same.
- LMX-04 and LMX-03 change only what the fixture does not set (no bias, no scaling by default).
- LMX-06 changes the default of `device` to `None`. LMX-01 uses the defaults, so it sees no warning.
- MTC-09 adds `ModelPersister.require("mlx")` to the constructor. The persister that `use_mlx_persister` sets satisfies it. MTC-09's unit expects that the global may already hold a safetensors persister when an LMX test starts (it names `test_kimi_k3_split.py` line 35). With D14 the kimi patch is in the other tree (C-6), but another test of the `air_llm.airllm` tree may still have filled the global lazily; `use_mlx_persister` overrides it in either case and restores it at teardown, which is what MTC-09 relies on.

**LMX-05 (downstream note).** Its test `test_one_dimensional_input` compares generated strings. With this vocabulary every string is `""` (C-8), so that equality passes whatever the ids are. Its planner should compare the ids from `model_generate`, as D10 does. This plan does not change LMX-05. LMX-05's L3 fix changes the numerics; no LMX-01 test pins a value, so it stays green (D10).

**LMX-03 (downstream note).** With C-9, `config.rope_scaling` is always a dict, including `rope_type` `default`. LMX-03 must branch on `rope_type` (absent or `default` means no scaling), not on presence. Its tiny config has `max_position_embeddings` 256; the llama3 `original_max_position_embeddings` of 8192 is only logged, so its planner decides whether to lower it.

**LMX-04 (downstream note).** Bias names are `model.layers.<i>.self_attn.{q,k,v,o}_proj.bias` and `model.layers.<i>.mlp.{gate,up,down}_proj.bias`. D12 keeps the two checkpoints equal except for the bias tensors.

**LMX-06.** Its `compression` test uses `build_tiny_llama` and the tiny directory, and expects no `splitted_model.4bit`. LMX-01 creates no such directory.

**LMX-02 and LMX-08 (parallel).** LMX-02 changes `airllm_llama_mlx.py` and `test_mlx_rope_theta.py`; LMX-08 changes `utils.py`. LMX-01 changes none of these, and the checkpoint has no index file, so LMX-08's index change does not reach it (C-13 covers LMX-07, which is merged).

**MTC-03 (parallel) and MTC-09.** MTC-03 (line 31 of its unit) relies on `use_mlx_persister` undoing its patch. D5 does that through `monkeypatch`.

**BMX-02 (parallel).** It appends `tiny_pack_dir` to `conftest.py`. LMX-01 uses only `tmp_path`, and the fixture file path matches the one `plans/BMX-02.md` line 304 names. No overlap.

**MXP-06 and MXP-07 (parallel).** The Linux CI runs `python -m pytest tests` with `mlx[cpu]`. The new tests need `torch`, `safetensors`, `tokenizers` and `transformers`, which are in the install list of `units/README.md`. On macOS (MXP-07) the same tests run on Metal (A-2).

## 8. Open points

- **OP-a. L1 is worse than the doc says, on this transformers version (C-9).** The attribute that `airllm_llama_mlx.py` line 67 reads does not exist in transformers 5.24.1. So every checkpoint gets 10000, including Llama 3 (500000). LMX-02's unit already reads `rope_parameters`, which fixes it. On this version `rope_parameters` always holds `rope_theta` (10000 by default), so LMX-02's "neither exists" warning is reachable only with objects that have no `rope_parameters` at all (for example the `SimpleNamespace` of its tests). This is for LMX-02's planner and for the orchestrator's record of L1. LMX-01 does not fix it.
- **OP-b. The vocabulary makes the string tests weak (C-8).** The unit fixes the vocabulary (J1 and Scope bullet 4), so the plan keeps it. The string-returning tests prove a type only. Ids are what the tests compare (D10). Simplest option kept.
- **OP-c. AC6 uses a nested `pytest.MonkeyPatch.context()`.** It uses the same undo as the fixture. A reviewer may prefer a fixture-based version; no criterion requires it.
- **OP-d. A-1 and A-2 are not run.** If AC7 shows a leak, the first candidate is a second persister tree (C-6). The fix is in the fixture (D14), not in product code.
- **OP-e. The unit's J1 says `airllm.persist.model_persister`.** This plan reads it as the `air_llm.airllm` tree the tests import (D14). The reviewer confirms this reading.
- **OP-f. Greedy decoding is a module decision (D15), not OP1 of `plans/DECISIONS.md`.** OP1 is about the Bonsai class. The LMX-01 tests do not pass `temperature` and assert no token value, so they hold whatever sampling decision a later unit makes.

## 9. Summary of checked and assumed

Checked: C-1 to C-14 (section 2.1), including the end-to-end probe C-8 of the unit's flow on this host, the transformers rope probe C-9, and the module identity probe C-6. Read: section 2.2. Assumed: A-1 to A-3 (section 2.3).
