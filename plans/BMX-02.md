---
id: BMX-02
title: "Tiny pack fixture: a synthetic Bonsai-shaped pack with the real vocabulary size and EOS ids"
unit: units/BMX-02-tiny-pack-fixture.md
module: bonsai-mlx
phase: phase:foundations
milestone: M2
based_on: 3b89e84
status: planned
---

# BMX-02 — Plan: tiny pack fixture

This plan implements `units/BMX-02-tiny-pack-fixture.md`. It changes exactly three files:

1. `air_llm/tests/bonsai_fixtures.py` (new): interface I3 of `modules/bonsai-mlx.md`.
2. `air_llm/tests/test_bonsai_fixtures.py` (new): nine tests, one per acceptance criterion.
3. `air_llm/tests/conftest.py` (append only): the session fixture `tiny_pack_dir`.

No file under `air_llm/airllm/` changes. No MLX code is written.

Two findings come first. Neither changes the unit text.

- The unit says the `tiny_pack_dir` fixture is appended to `conftest.py`, and the README row for that file says "only appends". The fixture needs `pytest`, which `conftest.py` does not import yet. The plan appends the import too, at the end of the file (section 8, OP-a).
- The unit's criterion 3 is named `test_config_json_shape`, but its last clause checks the `signs` values, and those live in `model.safetensors`, not in `config.json` (I1). The plan keeps the clause in that test and reads the safetensors file there (section 8, OP-c).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | The module exports exactly the I3 names: `EOS_IDS`, `TINY_TEXT_CONFIG`, `TINY_BLOCK`, `build_tiny_pack`, `swap_lm_head_rows`, `dequantize_np`, `real_pack_dir`. | `modules/bonsai-mlx.md` I3 (lines 145 to 172); unit Scope | Unit text |
| D2 | `bonsai_fixtures.py` imports only the standard library, `numpy`, `safetensors.numpy` (`save_file`) and `tokenizers`, plus `from safetensors import safe_open` for the metadata in `swap_lm_head_rows`; importing `safetensors.numpy` already imports the `safetensors` package, so this adds no dependency. It never imports `mlx` or `airllm`. | Unit Scope (first line); `modules/bonsai-mlx.md` "Package layout" paragraph (line 73) | Unit text |
| D3 | Keys: the I1 layout for the tiny sizes, 8 layers by default. 265 language keys (6 GDN layers × 32, 2 attention layers × 32, embed 4, norm 1, lm_head 4) plus 2 vision decoys, 267 in total. | `modules/bonsai-mlx.md` I1 (lines 83 to 96); unit criterion 1 | CHECKED: the arithmetic; the pack has 2057 language keys for 64 layers (`units/README.md` V15) |
| D4 | Tiny sizes: `TINY_TEXT_CONFIG` of I3, block 512, `Dk` 64 and `Dv` 256 (so a swapped state orientation fails), vocabulary 248320 (the real one, so the EOS ids are real). | Unit Decisions, bullets 1 and 2; I3 | Unit text; CHECKED (V10: the reference runs these sizes) |
| D5 | Real vocabulary size. | Unit Decisions, bullet 3 | CHECKED: the pack's `config.json` has `"vocab_size": 248320` (planning-host grep) |
| D6 | The tiny `config.json` has the fields of the unit Scope and no others. Pack-only keys are left out: top-level `requires_runtime`, `hadamard_config`, `vision_config`, the three token ids, and the `text_config` keys beyond I3 (`attn_output_gate`, `mtp_*`, `dtype`, and so on). | Simplest option. Nothing reads them: `units/BMX-01-config-reader.md` line 32 ("read by nobody"); the reference is built from its own namespace in BMX-19 (`units/BMX-19-parity-mlx-vlm-tiny.md` line 22); `attn_output_gate` is not read in `mlx_vlm/models/qwen3_5/*.py` (grep, empty) | Planner choice |
| D7 | `text_config.layer_types` is `"full_attention"` at index `i` when `(i + 1) % 4 == 0`, else `"linear_attention"`. This gives indices 3 and 7 for 8 layers. | Same pattern and strings in the pack's `text_config.layer_types` (CHECKED, planning-host read: `full_attention` at 3, 7, 11, ...); `units/BMX-01-config-reader.md` line 25 | CHECKED |
| D8 | `TINY_TEXT_CONFIG` is never mutated. The builder uses `copy.deepcopy(TINY_TEXT_CONFIG)` and then sets `num_hidden_layers` and `layer_types`. | Planner choice (the nested `rope_parameters` dict must not be shared) | Planner choice |
| D9 | `generation_config.json` has exactly the 7 fields of the unit: `bos_token_id` 248044, `do_sample` true, `eos_token_id` [248046, 248044], `pad_token_id` 248044, `temperature` 1.0, `top_k` 20, `top_p` 0.95. | Unit Scope; the pack's file | CHECKED: the pack's `generation_config.json` (Read) has the same values |
| D10 | `tokenizer.json` is a `WordLevel` model with the unit's vocabulary, `unk_token` `<unk>`, and a `Whitespace` pre-tokenizer. `tokenizer_config.json` sets `tokenizer_class` to `PreTrainedTokenizerFast`, not the pack's `Qwen2Tokenizer`. A Qwen2 tokenizer needs BPE merges that the tiny vocabulary does not have. | Unit Scope; V11 and V12 | CHECKED (V12, V19); the class choice is a planner choice |
| D11 | Tensor init uses `np.random.default_rng(seed)`, one draw per key, in `sorted()` order of the full key names. The draw per kind is the one of the unit (section 4, step 2). The vision decoys are not specified by the unit: they are F16 `(rng.standard_normal(size) * 0.02)`, drawn last, because `language_model.` sorts before `vision_tower.`. | Unit Scope, "Tensor init" bullets. The decoy rule is a planner choice | Unit text; planner choice for the decoys |
| D12 | The session fixture passes `seed=0` explicitly. This is the default, so the value is the same, but BMX-14 can change the seed by editing one token of that line. | Planner choice. `units/README.md` row for `conftest.py`; `units/BMX-14-streaming-forward.md` criterion 6 | Planner choice |
| D13 | `build_tiny_pack` creates `dst` with `mkdir(parents=True, exist_ok=True)`, writes the files, and returns `Path(dst)`. With `with_tokenizer=False` the two tokenizer files are not written. | I3 (`-> Path`); unit Scope | Planner choice for the mkdir |
| D14 | `swap_lm_head_rows` copies every file of `src_pack` with `shutil.copyfile`. It rewrites only `model.safetensors`: it loads the tensors with `safetensors.numpy.load_file`, swaps rows `a` and `b` of the three `language_model.lm_head.*` tensors (`weight`, `scales`, `biases`; `signs` is not touched), and saves with the source metadata (read with `safe_open(...).metadata()`). | Unit Scope; I3 | Unit text; metadata preservation is a planner choice |
| D15 | `dequantize_np` unpacks `32 // bits` codes per `uint32`, code `i` being `(w >> (bits * i)) & (2**bits - 1)`, and returns `code * scale + bias` per group of `group_size` inputs, in float32. | `units/README.md` V3 (layout); I3 signature | CHECKED (V3); the hand case of criterion 6 was reproduced by a probe (section 2.1, C-12) |
| D16 | Tests treat `tiny_pack_dir` as read-only. Every write goes to `tmp_path` or `tmp_path_factory`. | `modules/bonsai-mlx.md` "Testing principles" (no write inside the repository; read-only fixture) and I3 | Module text |
| D17 | No network. Every test uses local directories. | `modules/bonsai-mlx.md` "Testing principles" | Module text |
| D18 | The test file imports the fixtures module with a relative import, `from .bonsai_fixtures import ...`, as `test_conftest_guards.py` does with `from .conftest import ...`. | `plans/MXP-01.md` section 2.1, C-n (the relative import of a test-package module resolves) | CHECKED by MXP-01 (C-n) |
| D19 | `conftest.py` changes are append-only. The appended block starts with `import pytest  # noqa: E402`. The fixture imports `build_tiny_pack` inside its body, so importing the conftest does not import numpy, safetensors or tokenizers for the other tests. | `units/README.md` "Files that more than one unit changes" (BMX-02 "only appends"); planner choice for the placement | Planner choice (OP-a, OP-b) |
| D20 | `test_bonsai_fixtures.py` has no top-level `airllm` import. So MXP-01's ignore rule (regex `^(from\|import)\s+(\.\.)?airllm`) does not match it, and it is collected on macOS without MLX too. It needs no MLX. | `plans/MXP-01.md` D2 and section 2.1, C-f | CHECKED (regex read by MXP-01) |
| D21 | Shared-file order for `conftest.py`: MXP-01, then BMX-02, then BMX-14. | `units/README.md` "Files that more than one unit changes" | Module and README text |
| D22 | No change ID. The unit names none; the traceability table has no row for BMX-02; the `Why` cites no ID. The unit is test infrastructure for EOS 248046 and 248044 (B14, `docs/apple-silicon-limitations.md` line 240). | `units/README.md` "Traceability" (no BMX-02 row) | Planner choice (OP-j) |
| D23 | `DECISIONS.md` entries that touch the fixture: OP5 (no split: the fixture writes nothing under a real pack path), OP1 (the pack's `do_sample: true` is copied into the tiny file as information only; BMX-15 must not read it as a default), OP10 (not used here). No entry names BMX-02. | `plans/DECISIONS.md`, entries OP5, OP1 and OP10 (grep for BMX-02: no match) | CHECKED |

## 2. Facts checked and assumed

Planning-time state: `git status --short` was empty when the planning started. `HEAD` is `cd47bf9`. The session's status snapshot named `14ef970`; the branch moved during planning. This plan is based on `cd47bf9`.

### 2.1 Checked

- **C-1** `plans/MXP-01.md` has `status: done`. So the only blocker of BMX-02 (`blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]`) is satisfied. `plans/BMX-02.md` did not exist before this draft.
- **C-2** `air_llm/tests/conftest.py` is the MXP-01 version: imports `re`, `sys`, `Path`, and the `mlx` try block; defines `HAS_MLX`, `_TOP_LEVEL_AIRLLM`, `_MOCK_FILE`, `modules_to_ignore`, `collect_ignore`. The last line is `collect_ignore = modules_to_ignore(...)` followed by `\n` (checked with `od`), so an append lands on a new line. It has no `import pytest` and no `tiny_pack_dir`. `air_llm/tests/test_conftest_guards.py` exists (MXP-01).
- **C-3** (revised) BMX-23 is now done (`aeb86f9`, `3b89e84`): `air_llm/airllm/bonsai_mlx/__init__.py` and `air_llm/tests/test_bonsai_package_init.py` exist. Neither is changed or needed by this plan; the step 8 baseline includes the BMX-23 tests.
- **C-4** The `parallel_with` of BMX-02 is `[BMX-23, LMX-01, LMX-02, LMX-08, MTC-03, MXP-06, MXP-07]` (with the quoted names). Each of these lists BMX-02 back. This matches wave 1 of `units/README.md`.
- **C-5** `units/BMX-02-tiny-pack-fixture.md` has three commits: `e725026` (created), `26ba761` (the MTC units were added; the planner did not read its diff to this unit), and `a2a4339` (the Navigator decisions; it changed the `parallel_with` line only). The unit has no revision note. `blocked_by` is unchanged.
- **C-6** The pack's `config.json` (Read by the planner, parsed with `python3 -I`): `schema_version` 2, `model_type` `prism_hadamard_qwen35`, `base_model_type` `qwen3_5`, `tensor_namespace` `mlx-vlm-qwen3_5`, `gdn_activation_layout` `grouped`, `quantization` `{bits: 2, group_size: 128, mode: affine}`, `components` `{text: true, vision: true, mtp: false}`, `tie_word_embeddings` false, `text_config.model_type` `qwen3_5_text`, `text_config.vocab_size` 248320, `text_config.rope_parameters` `{mrope_interleaved, mrope_section [11, 11, 10], partial_rotary_factor 0.25, rope_theta 10000000, rope_type default}`, `text_config.layer_types` with `full_attention` at 3, 7, 11 and so on. `modules[0]` is `{path: lm_head, block: 1024, embedding: false, dtype: float16}`. Top-level keys include `requires_runtime`, `hadamard_config`, `vision_config` and the token ids.
- **C-7** The pack's `generation_config.json` has the values of D9 (Read). The pack's `tokenizer_config.json` has `eos_token` `<|im_end|>`, `pad_token` `<|endoftext|>` and `tokenizer_class` `Qwen2Tokenizer` (grep).
- **C-8** Downstream use of the fixture, from `grep` over `units/` and `modules/` for `tiny_pack`, `bonsai_fixtures`, `TINY_`, `build_tiny_pack`, `swap_lm_head_rows`, `dequantize_np`, `real_pack_dir`, `EOS_IDS` and `conftest`:
  - Direct (blocked by BMX-02): BMX-04 (`blocked_by: [BMX-02, BMX-03]`).
  - Transitive (through BMX-04): BMX-11, BMX-13, BMX-14, BMX-15, BMX-16, BMX-17, BMX-18, BMX-19, BMX-20, BMX-22, MTC-05.
  - Not blocked by BMX-02, and they do not use the fixture: BMX-01 (`units/BMX-01-config-reader.md` line 41: "it does not use `tests/bonsai_fixtures.py`, because BMX-02 is a parallel unit"), BMX-05, BMX-08, BMX-09, BMX-10, BMX-12, BMX-23.
  - `dequantize_np` and `EOS_IDS` have no user outside this unit's own test file (no match in any other unit).
  - Only BMX-14 names `conftest.py` (criterion 6, possible seed change). BMX-01 names no fixture and gets its values from I3 by copy.
- **C-9** The tiny sizes in I1 and I3 give the shapes used by downstream criteria: `layers.3.self_attn.q_proj.weight` `uint32 (1024, 32)` (out 1024, in 512); `layers.0.linear_attn.in_proj_qkv.scales` `float16 (1792, 4)`; the GDN state `(1, 6, 256, 64)` and conv window `(1, 3, 1792)` of BMX-14 criterion 1; the KV state `(1, 2, 5, 128)` (n_kv 2, head_dim 128). The arithmetic gives 32 keys for each GDN layer (24 packed + 8 dense) and 32 for each attention layer (28 packed + 4 dense).
- **C-10** The mlx-vlm reference reads the module record fields `path`, `embedding`, `dtype` and `block` (`mlx_vlm/models/prism_hadamard_qwen35/prism_hadamard_qwen35.py` lines 93 to 126). It accepts the block 512 that the tiny pack uses (`prism.py` line 33, as read by `units/BMX-02` Decisions). The record keys of D6 match.
- **C-11** `mlx_vlm/models/qwen3_5/*.py` contains no `attn_output_gate` (grep, empty). So the reference does not read the key that D6 leaves out.
- **C-12** Probe with the venv Python (`$HOME/.venvs/airllm-bonsai/bin/python -I -c`), in a temporary directory under `/tmp`:
  - `np.random.default_rng(0).integers(0, 2**32, (2, 3), dtype=np.uint32)` gives `uint32` values, and the maximum is below 2**32.
  - `safetensors.numpy.save_file` with the same tensors in two insertion orders gives byte-identical files (equal SHA-256). The metadata `{"format": "mlx"}` is read back by `safe_open(...).metadata()`.
  - The hand case of criterion 6 (one row, codes `0, 1, 2, 3` repeating, scale 0.5, bias -1.0), computed with the unpacking of D15, gives `-1.0, -0.5, 0.0, 0.5` repeating.
- **C-13** The EOS argument of `units/BMX-02` Decisions (bullet 5), checked by reasoning and not by a probe. Swapping two rows of the output head permutes the logits, so the maximum value moves only when the argmax is on row `a` or `b`. Before step `k`, the argmax is `s[j]` with `s[j]` different from `s[k]` and from 248046 (the precondition), so it does not move. At step `k` the old maximum is on row `a = s[k]`; after the swap it is on row `b = 248046`. The hidden states up to step `k` are unchanged, since the input tokens are unchanged and only the output rows move.
- **C-14** The venv (`$HOME/.venvs/airllm-bonsai`) and the local pack `.models/Ternary-Bonsai-2.5-27B-mlx-2bit` exist on the planning host. The repository has no `plans/BMX-02.md` before this draft.
- **C-15** V-facts used from `units/README.md`: V3 (packed layout), V7 (dtypes through safetensors), V8 (`strict=True` does not check dtypes), V10 (reference runs the tiny config), V11 (AutoConfig fails, AutoTokenizer works, EOS ids), V12 (sparse-id `WordLevel`, `decode` skips unknown ids, `eos_token_id` 248046), V15 (header facts), V19 (chat template gives `[[1 2 3]]` with `return_dict=False`).

### 2.2 Read from the documents, not run

- The text of the nine criteria, the Scope and the Decisions of the unit file (`units/BMX-02-tiny-pack-fixture.md`).
- The downstream criteria quoted in section 6 (`units/BMX-04`, `BMX-14`, `BMX-15`, `BMX-18`, `BMX-19`, `BMX-20`, and the others named there).
- `docs/apple-silicon-limitations.md` line 240 (B14) and line 255 (P9, which asks for a tiny Llama, not this fixture).

### 2.3 Assumed (not run)

- **A-1** `safetensors.numpy.save_file` writes a numpy `uint32` array as `U32` and reads it back. Probe C-12 covered `float16` and `float32` only. Criteria 1 and 2 (`test_key_set`, `test_dtypes_and_shapes`) check it.
- **A-2** `AutoTokenizer.from_pretrained` on a local directory makes no network call with transformers 5.24.1. The implementer runs the file with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (section 4, step 8) to check it.
- **A-3** The init of the unit gives finite logits and eight distinct greedy tokens (README A3). BMX-14 proves it. BMX-02 does not depend on it.
- **A-4** The built directory is about 80 MB, and the build takes well under 30 s. Arithmetic: `embed` and `lm_head` weights are 2 × 248320 × 32 × 4 bytes = 63.6 MB; their scales and biases are about 7.9 MB; the 8 layers are about 1.1 MB each. Not measured (criterion 8 measures it).
- **A-5** `rng.integers` over 7.9 million `uint32` values takes well under a second. Not timed.
- **A-6** The relative import `from .bonsai_fixtures import` works inside a fixture body of the conftest, as `from .conftest import` works in a test module (C-n of MXP-01). Not run; the first test run shows it.
- **A-7** No linter in the repository rejects the appended `import pytest` at the end of the file, so `# noqa: E402` is only a marker. Not checked.

## 3. Files to change

Exactly three files. The implementer changes no other file.

1. `air_llm/tests/bonsai_fixtures.py` (new). Section 4, steps 1 to 5.
2. `air_llm/tests/test_bonsai_fixtures.py` (new). Section 4, step 6.
3. `air_llm/tests/conftest.py` (append only: the `import pytest` line and the fixture after the last line). Section 4, step 7.

Not changed: `air_llm/tests/test_conftest_guards.py`, `air_llm/tests/test_mlx_*.py`, every file under `air_llm/airllm/`, `units/`, `modules/`, `plans/` (except this plan, which the orchestrator commits), `README.md`, `docs/`.

## 4. Procedure

The implementer works in the worktree of `unit/BMX-02`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`.

**Step 1. Constants.** `EOS_IDS = (248046, 248044)`; `TINY_TEXT_CONFIG` is the I3 dict, copied verbatim (`modules/bonsai-mlx.md` lines 151 to 161); `TINY_BLOCK = 512`. Module-level names used by the spec below: `_LM = "language_model."`; `H = 512`; `INTER = 1024`; `V = 248320`; `CONV = 1792` (conv_dim); `VALUE = 1536` (value_dim); `HV = 6`; `DV = 256`; `DK = 64`; `K = 4`; `HEAD = 128`; `NH = 4`; `NKV = 2`. They are the derived sizes of I3 (`modules/bonsai-mlx.md` line 174).

**Step 2. Key spec.** A function `_spec(num_hidden_layers, with_vision_decoys)` returns a dict `key -> (shape, dtype name, kind)`. It is built from the I1 table, and it is the only place where the key layout lives:

```python
def _packed(spec, path, n_in, n_out):       # P = language_model.<path>
    base = _LM + path + "."
    spec[base + "weight"] = ((n_out, n_in // 16), "uint32", "codes")
    spec[base + "scales"] = ((n_out, n_in // 128), "float16", "scale")
    spec[base + "biases"] = ((n_out, n_in // 128), "float16", "scale")
    spec[base + "signs"] = ((n_in,), "float32", "signs")

def _dense(spec, key, shape, kind):          # every dense tensor is float32
    spec[_LM + key] = (shape, "float32", kind)

def _spec(num_hidden_layers, with_vision_decoys=True):
    spec = {}
    _packed(spec, "model.embed_tokens", H, V)           # embed: weight (V, H // 16), signs (H,)
    for i in range(num_hidden_layers):
        L = f"model.layers.{i}."
        if (i + 1) % 4 != 0:                             # GDN layer
            _packed(spec, L + "linear_attn.in_proj_qkv", H, CONV)
            _packed(spec, L + "linear_attn.in_proj_z", H, VALUE)
            _packed(spec, L + "linear_attn.out_proj", VALUE, H)
            _dense(spec, L + "linear_attn.in_proj_a.weight", (HV, H), "small")
            _dense(spec, L + "linear_attn.in_proj_b.weight", (HV, H), "small")
            _dense(spec, L + "linear_attn.conv1d.weight", (CONV, K, 1), "small")
            _dense(spec, L + "linear_attn.A_log", (HV,), "A_log")
            _dense(spec, L + "linear_attn.dt_bias", (HV,), "dt_bias")
            _dense(spec, L + "linear_attn.norm.weight", (DV,), "norm")
        else:                                            # attention layer
            _packed(spec, L + "self_attn.q_proj", H, 2 * NH * HEAD)
            _packed(spec, L + "self_attn.k_proj", H, NKV * HEAD)
            _packed(spec, L + "self_attn.v_proj", H, NKV * HEAD)
            _packed(spec, L + "self_attn.o_proj", NH * HEAD, H)
            _dense(spec, L + "self_attn.q_norm.weight", (HEAD,), "norm")
            _dense(spec, L + "self_attn.k_norm.weight", (HEAD,), "norm")
        _packed(spec, L + "mlp.gate_proj", H, INTER)
        _packed(spec, L + "mlp.up_proj", H, INTER)
        _packed(spec, L + "mlp.down_proj", INTER, H)
        _dense(spec, L + "input_layernorm.weight", (H,), "norm")
        _dense(spec, L + "post_attention_layernorm.weight", (H,), "norm")
    _packed(spec, "lm_head", H, V)
    _dense(spec, "model.norm.weight", (H,), "norm")
    if with_vision_decoys:
        spec["vision_tower.blocks.0.attn.qkv.weight"] = ((8, 8), "float16", "decoy")
        spec["vision_tower.pos_embed.weight"] = ((4, 8), "float16", "decoy")
    return spec
```

The dense entries are the ones of I1. The dense keys of a GDN layer are 8 (with the two layer norms), and of an attention layer 4. The packed module records of `config.json` (step 4) are the `path`s passed to `_packed`. Totals: 265 language keys for 8 layers, plus 2 decoys.

**Step 3. Init.** `build_tiny_pack` draws the tensors in one pass over `sorted(spec)`, from `rng = np.random.default_rng(seed)`. The draw per kind is the one of the unit:

| Kind | Keys | Draw |
|---|---|---|
| `codes` | every `*.weight` of a packed module | `rng.integers(0, 2**32, size, dtype=np.uint32)` |
| `scale` | `*.scales`, `*.biases` | `(rng.standard_normal(size) * 0.02).astype(np.float16)` |
| `signs` | `*.signs` | `rng.choice([-1.0, 1.0], size).astype(np.float32)` |
| `norm` | `input_layernorm`, `post_attention_layernorm`, `model.norm`, `q_norm`, `k_norm`, `linear_attn.norm` | `(1 + 0.1 * rng.standard_normal(size)).astype(np.float32)` |
| small | `conv1d.weight`, `in_proj_a.weight`, `in_proj_b.weight` | `(rng.standard_normal(size) * 0.1).astype(np.float32)` |
| `A_log` | `linear_attn.A_log` | `rng.uniform(-1, 1, size).astype(np.float32)` |
| `dt_bias` | `linear_attn.dt_bias` | `rng.uniform(0, 1, size).astype(np.float32)` |
| `decoy` | the two vision keys | `(rng.standard_normal(size) * 0.02).astype(np.float16)` (planner choice, D11) |

The kind is the third element of the spec entry (step 2); there is no separate `_kind` function. Because the draws follow the sorted key order, the bytes depend only on `seed`.

**Step 4. `build_tiny_pack(dst, *, seed=0, num_hidden_layers=8, with_tokenizer=True, with_vision_decoys=True) -> Path`.**
- `dst = Path(dst)`; `dst.mkdir(parents=True, exist_ok=True)`.
- The tensors: `save_file(tensors, dst / "model.safetensors", metadata={"format": "mlx"})`, with `tensors` built in the sorted order of step 3.
- `config.json`:
  - `schema_version` 2, `model_type` `prism_hadamard_qwen35`, `base_model_type` `qwen3_5`, `tensor_namespace` `mlx-vlm-qwen3_5`, `gdn_activation_layout` `grouped`;
  - `quantization` `{"bits": 2, "group_size": 128, "mode": "affine"}`; `components` `{"text": true, "vision": true, "mtp": false}`; `tie_word_embeddings` false;
  - `text_config` = `copy.deepcopy(TINY_TEXT_CONFIG)` with `num_hidden_layers` set and `layer_types` set (D7, D8);
  - `modules`: one record `{"path": p, "block": 512, "embedding": p == "model.embed_tokens", "dtype": "float16"}` for each packed module of the spec, with the path relative to `language_model.` (`model.embed_tokens`, `model.layers.<i>.<name>`, `lm_head`). There are 52 records for 8 layers, and one has `embedding` true (D3, D5, C-9).
- `generation_config.json` with the 7 fields of D9, and no other key.
- With `with_tokenizer=True`: `tokenizer.json` and `tokenizer_config.json`:

```python
from tokenizers import Tokenizer, models, pre_tokenizers
vocab = {"<unk>": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "<|endoftext|>": 248044, "<|im_end|>": 248046}
tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
tok.pre_tokenizer = pre_tokenizers.Whitespace()
tok.save(str(dst / "tokenizer.json"))
# tokenizer_config.json: tokenizer_class PreTrainedTokenizerFast, unk_token <unk>, eos_token <|im_end|>,
# pad_token <|endoftext|>, chat_template "{% for m in messages %}{{ m['content'] }}{% endfor %}"
```

- Return `dst`.

**Step 5. The other functions.**

`swap_lm_head_rows(src_pack, dst_pack, a, b) -> Path`:
```python
src, dst = Path(src_pack), Path(dst_pack)
dst.mkdir(parents=True, exist_ok=True)
for f in src.iterdir():                      # every file; there are no subdirectories
    if f.is_file() and f.name != "model.safetensors":
        shutil.copyfile(f, dst / f.name)
with safe_open(src / "model.safetensors", framework="numpy") as h:
    metadata = h.metadata()
    tensors = {k: h.get_tensor(k) for k in h.keys()}
for name in ("language_model.lm_head.weight", "language_model.lm_head.scales", "language_model.lm_head.biases"):
    t = tensors[name].copy()
    t[[a, b]] = tensors[name][[b, a]]
    tensors[name] = t
save_file(tensors, dst / "model.safetensors", metadata=metadata)
return dst
```

`dequantize_np(weight_u32, scales, biases, *, group_size=128, bits=2)`:
```python
w = np.asarray(weight_u32, dtype=np.uint32)
shifts = np.arange(32 // bits, dtype=np.uint32) * np.uint32(bits)
codes = (w[..., None] >> shifts) & np.uint32((1 << bits) - 1)       # (out, in // 16, 16)
codes = codes.reshape(w.shape[0], -1).astype(np.float32)            # (out, in)
s = np.repeat(np.asarray(scales, dtype=np.float32), group_size, axis=1)
b = np.repeat(np.asarray(biases, dtype=np.float32), group_size, axis=1)
return codes * s + b
```

`real_pack_dir() -> Optional[Path]`: the value of `BONSAI_PACK_DIR` when it is set, else `Path(__file__).resolve().parents[2] / ".models" / "Ternary-Bonsai-2.5-27B-mlx-2bit"`; return it when it is a directory, else `None` (I3). `parents[2]` is the repository root (`air_llm/tests/` → `air_llm/` → repository root).

**Step 6. `air_llm/tests/test_bonsai_fixtures.py`.** Nine tests, with the names of the unit. Each uses `tiny_pack_dir` (read-only) or `tmp_path`. Key points:
- `test_key_set`: `safe_open(..., framework="numpy").keys()`. The expected set is written in the test from the I1 table for 8 layers (not imported from the spec). Asserts 267 keys and set equality.
- `test_dtypes_and_shapes`: for layer 0, layer 3, `embed`, `norm` and `lm_head`, every key of I1 with its dtype and shape (the examples of the unit are among them). Compare `arr.dtype == np.dtype(name)` and `arr.shape`.
- `test_config_json_shape`: the top-level fields of the unit Scope; `text_config` without `layer_types` equals `TINY_TEXT_CONFIG`, and `layer_types` is the list of D7 for 8 layers; 52 `modules` records, each with `block == 512` and `dtype == "float16"`; exactly one `embedding: true` (path `model.embed_tokens`). Then the `signs` clause: open `model.safetensors` with numpy and assert that each `*.signs` array has values only in `{-1.0, 1.0}` (OP-c). It also asserts that `generation_config.json` equals the 7-field dict of D9 (the unit's Scope lists it, and no other criterion checks it; OP-l).
- `test_deterministic`: `build_tiny_pack(tmp_path / "a", seed=0)` and `tmp_path / "b"` with the same seed have equal SHA-256 of `model.safetensors`. `tmp_path / "c"` with `seed=1` differs.
- `test_swap_lm_head_rows`: `a = 5`, `b = 248046`. Hash every file of `tiny_pack_dir` before and after. Build `dst = tmp_path / "swapped"`. Assert, for the three `lm_head` tensors, row `a` of `dst` equals row `b` of the source and row `b` equals row `a`, and every other row is equal. Assert every other tensor is bitwise equal (`np.array_equal` and equal dtype), and every other file of `dst` is byte-equal to the source file. Assert the source hashes are unchanged.
- `test_dequantize_np`: the hand case of criterion 6. `weight` shape `(1, 8)`, each `uint32` equal to `sum((i % 4) << (2 * i) for i in range(16))`; `scales` `[[0.5]]` float16; `biases` `[[-1.0]]` float16. Expect the output of shape `(1, 128)` to equal `[-1.0, -0.5, 0.0, 0.5] * 32`.
- `test_tokenizer_loads`: `AutoTokenizer.from_pretrained(str(tiny_pack_dir))`; `eos_token_id == 248046`; `decode([1, 77777, 2]) == "a b"`; `apply_chat_template([{"role": "user", "content": "a b c"}], add_generation_prompt=True, return_tensors="np", return_dict=False).tolist() == [[1, 2, 3]]`.
- `test_size_and_time`: time `build_tiny_pack(tmp_path / "size")`; assert the elapsed time is under 30 s and the total size of the files (`sum(f.stat().st_size for f in d.rglob("*") if f.is_file())`, with `d` the returned directory) is under 120 × 10**6 bytes.
- `test_fixtures_do_not_import_mlx`: a subprocess with `sys.executable`. It loads `bonsai_fixtures.py` by file path with `importlib.util.spec_from_file_location`, runs `exec_module`, and prints whether any key of `sys.modules` is `mlx` or starts with `mlx.`. The test asserts the printed value is `False`. This is the pattern of `units/BMX-01-config-reader.md` line 48.

**Step 7. `air_llm/tests/conftest.py`: append.** Keep every existing line. Append, after the final newline:

```python


import pytest  # noqa: E402  (appended; the imports above are unchanged)


@pytest.fixture(scope="session")
def tiny_pack_dir(tmp_path_factory):
    from .bonsai_fixtures import build_tiny_pack

    return build_tiny_pack(tmp_path_factory.mktemp("tiny_pack"), seed=0)
```

The file must still end with a newline.

**Step 8. Run the checks** (section 5). From `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`:
- Before the change, run `T tests` once and record the pass count (the baseline of the worktree).
- `T tests/test_bonsai_fixtures.py -rs`: 9 passed, no skip line.
- `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests/test_bonsai_fixtures.py::test_tokenizer_loads -rs`: passes, which checks A-2.
- `T tests`: no failure beyond the state of the baseline. The pass count is 9 higher than the baseline.
- `git status --short` shows exactly `?? air_llm/tests/bonsai_fixtures.py`, `?? air_llm/tests/test_bonsai_fixtures.py` and ` M air_llm/tests/conftest.py`.

Negative control, recorded in the report and not a criterion: put `import mlx` as the first line of `bonsai_fixtures.py` in a scratch copy, and check that `test_fixtures_do_not_import_mlx` fails. Restore the file.

**Step 9. Commit by path** on `unit/BMX-02`, as MXP-01 did: `git commit -m "feat(BMX-02): tiny Bonsai-shaped pack fixture and its tests" -- air_llm/tests/bonsai_fixtures.py air_llm/tests/test_bonsai_fixtures.py air_llm/tests/conftest.py`. The implementer does not mark the unit file's checkboxes and does not change the plan.

## 5. One test for each acceptance criterion

The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_key_set` | `1 passed`; 267 keys; the set of I1 for 8 layers plus 2 decoys | new, step 6 |
| AC2 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_dtypes_and_shapes` | `1 passed`; the listed dtypes and shapes, including `layers.0.linear_attn.in_proj_qkv.weight` `uint32 (1792, 32)` and `embed` `uint32 (248320, 32)` | new |
| AC3 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_config_json_shape` | `1 passed`; the fields; 52 records; one `embedding: true`; `signs` in `{-1, +1}` (read from `model.safetensors`, OP-c) | new |
| AC4 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_deterministic` | `1 passed`; equal SHA-256 for seed 0; a different one for seed 1 | new |
| AC5 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_swap_lm_head_rows` | `1 passed`; rows `a` and `b` exchanged in the three tensors; all else bitwise equal; source unchanged | new |
| AC6 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_dequantize_np` | `1 passed`; `-1.0, -0.5, 0.0, 0.5` repeated over 128 inputs | new |
| AC7 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_tokenizer_loads` | `1 passed`; EOS 248046; `decode` gives `a b`; chat ids `[[1, 2, 3]]` | new |
| AC8 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_size_and_time` | `1 passed`; under 120 MB and under 30 s | new |
| AC9 | `linux-local` | `T tests/test_bonsai_fixtures.py::test_fixtures_do_not_import_mlx` | `1 passed`, no skip; `mlx` absent from `sys.modules` in the subprocess | new |

Notes on the table:
- `-rs` on every run, so that a skip prints its reason (as MXP-01 required).
- AC1 to AC9 pass for any seed value. This matters for BMX-14 (section 6).
- The unit lists these nine tests as its criteria; the implementer runs them together as `T tests/test_bonsai_fixtures.py -rs` (9 passed).

## 6. Agreement with the downstream units and the units that share a file

**Shared file `air_llm/tests/conftest.py`** (order from `units/README.md`: MXP-01, then BMX-02, then BMX-14).
- MXP-01 (done): its last line is `collect_ignore = ...`. BMX-02 appends after it (C-2). MXP-01's tests do not change: `TEN_IGNORED` is checked as a subset (MXP-01 R-5), and the fixture file has no `airllm` import, so it is not one of the ten (D20).
- BMX-02 (this plan): appends `import pytest` and the fixture. No other line changes.
- BMX-14 (blocked by BMX-06, BMX-11, BMX-13; so after BMX-02 through BMX-04): its criterion 6 may change the `seed` of `tiny_pack_dir` in this file. Its change is the value of the one `seed=0` argument of step 7 (D12). Both orders are correct: BMX-02's nine tests pass for any value of that seed, because the key set, dtypes, config, tokenizer, swap and dequantize do not depend on it, and `test_deterministic` passes its own explicit seeds (0 and 1), not the fixture's. The merge order is fixed by `blocked_by`, so no conflict arises.
- No other unit changes `conftest.py`. LMX-01 uses its own fixture file (`tests/mlx_llama_fixtures.py`, LMX-01 line 19).

**Downstream units that use the output** (all consistent with D1 to D14):
- **BMX-04** (direct, `unblocks` of BMX-02). Its criteria need: the stored dtypes (U32 `weight`, F16 `scales` and `biases`, F32 `signs`); signs in `{-1, +1}`; the decoys present in the file (`test_vision_decoys_are_never_loaded` needs the default `with_vision_decoys=True`); a missing-file case that is a copy of the tiny pack. All hold.
- **BMX-11**, **BMX-13** (transitive). BMX-13 expects `config.num_hidden_layers == 8` and 11 components (embed, 8 layers, norm, lm_head) and a tokenizer. The default of `build_tiny_pack` gives all three. BMX-11 uses layers 0 and 3 with the shapes of C-9.
- **BMX-14** (transitive). Its prompt `[1, 2, 3, 4, 5]` and its cache shapes `(1, 3, 1792)`, `(1, 6, 256, 64)`, `(1, 2, 5, 128)` follow from `TINY_TEXT_CONFIG` (C-9). The seed point is in the paragraph on conftest above.
- **BMX-15** (transitive). `swap_lm_head_rows(tiny, dst, s[3], 248046)` matches the signature (D14). `generation_defaults.eos_token_ids == (248046, 248044)` and `do_sample is True` come from the file (D9). The EOS argument is C-13.
- **BMX-16**, **BMX-17**, **MTC-05** (transitive). `config.json` has `model_type` `prism_hadamard_qwen35`, so the routing sees the pack. The fixture directory is what `snapshot_download` and `hf_hub_download` are patched to return.
- **BMX-18** (transitive). Builds the pack and swaps row 248046 or 248044 (both rows exist, the vocabulary is 248320).
- **BMX-19** (transitive). The reference needs block 512 and 2-bit, group 128 (D4; the `quantization` field of step 4); the module record keys (C-10); the `language_model.*` keys with `strict=True` (I1 has no key outside this list, and the decoys use the `vision_tower.` prefix). The `layer_types` key is dropped by the reference step, as BMX-19 says.
- **BMX-20** (transitive). The chat path on `"a b c"` gives 3 prompt tokens (`[1, 2, 3]`, AC7).
- **BMX-22** (transitive). The README example runs on the tiny pack through `AutoModel` (D1, D2).

**Units that must not import the fixture** (not blocked by BMX-02): BMX-01 (inline dicts, C-8), BMX-05, BMX-08, BMX-09, BMX-10, BMX-12. None uses it today (grep, C-8). This plan changes no file of theirs.

**Parallel units** (`parallel_with`, C-4): BMX-23, LMX-01, LMX-02, LMX-08, MTC-03, MXP-06 and MXP-07 change none of the three files of this plan. Their `parallel_with` lists BMX-02 back (C-4).

**Constraint on the config:** the pack-only keys omitted in D6 are not read by any unit (C-8, C-11). If a later unit needs one, it changes this file; it is not a blocker for BMX-02.

## 7. Review parts

The plan is small, so it has one part: steps 1 to 9 and AC1 to AC9. The reviewer also checks that `git status --short` lists only the three files of section 3, and that `conftest.py` only gained lines at the end.

## 8. Open points

These are decided by the planner with the simplest option. No question is open for a person.

- **OP-a. `import pytest` in `conftest.py`.** The fixture needs `pytest` for its decorator, and the README row says BMX-02 "only appends". The plan appends `import pytest  # noqa: E402` in the appended block, rather than moving it above the file's existing imports (which would edit lines above the append). Effect: none on behaviour; a lint marker only (A-7).
- **OP-b. Lazy import of `build_tiny_pack`.** It is imported inside the fixture body. Otherwise every test run, on every platform, would import numpy, safetensors and tokenizers through the conftest.
- **OP-c. Criterion 3 and `signs`.** The unit's `test_config_json_shape` asserts a property of `model.safetensors`, not of `config.json`. The plan keeps the name and the clause, and reads the safetensors file in that test. A separate test would change the unit's list of nine.
- **OP-d. Vision decoy values.** The unit does not say how the two decoys are drawn. The plan uses F16 `0.02 * standard_normal`, drawn last (D11). Nothing checks their values, only their presence and that no component loads them (BMX-04).
- **OP-e. `real_pack_dir()` is not tested here.** No criterion of this unit covers it. The plan implements it as I3 says, and leaves it without a test in this unit. The `linux-local (pack)` tests of later units use it or find the pack themselves (`units/BMX-01-config-reader.md` line 41 uses `BONSAI_PACK_DIR`).
- **OP-f. `dequantize_np` and `EOS_IDS` have no other user.** Kept, because I3 lists them and this unit's criteria test them (C-8).
- **OP-g. `PreTrainedTokenizerFast`, not `Qwen2Tokenizer`.** The pack's tokenizer class is `Qwen2Tokenizer` (C-7). The tiny vocabulary has eight words and no merges, so the tiny tokenizer uses the generic class (D10). The EOS ids and the chat template are the same; V12 and V19 cover the loading and the template.
- **OP-h. Pack-only keys omitted from the tiny config.** D6. Nothing reads them (C-8, C-11). If the reference or a later unit needs one, the fixture gets it in this unit's file, and that is a change to this plan, not a blocker.
- **OP-i. Offline check of the tokenizer.** A-2. The implementer runs `test_tokenizer_loads` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` (step 8) and records the result. A failure there is a failure of the "no network" rule of the module, not of the fixture's content.
- **OP-j. No change ID.** D22. The unit names none, and the traceability table has no row for BMX-02. The plan adds none. The unit is test infrastructure for the EOS criterion of B14 (`docs/apple-silicon-limitations.md` line 240).
- **OP-l. `generation_config.json` check.** No criterion names it, but the unit's Scope fixes its content and BMX-12 and BMX-15 read it. The plan puts the check into `test_config_json_shape` (the unit's "fields listed in **Scope**"), so the list of nine tests is unchanged.
- **OP-k. Size and time.** A-4 and A-5. Criterion 8 measures them. The sizes are fixed by I3, so if the build is over 30 s on the host the implementer reports the measured time and does not change the sizes.

## 9. Summary of checked and assumed

Checked by reading or running: the unit file and its one committed change (C-5); the module file I1 and I3 (sections 1 and 4); the README table of shared files and the V-facts it uses (C-15); the MXP-01 plan's state of `conftest.py` and its ignore rule (C-2, D18, D20); the pack's `config.json`, `generation_config.json` and `tokenizer_config.json` (C-6, C-7); the downstream units by grep and by reading BMX-04, BMX-14 and BMX-19 (C-8, section 6); the reference's module-record reads and its absence of `attn_output_gate` (C-10, C-11); the numpy and safetensors behaviour and the hand case of criterion 6 (C-12); the EOS argument by reasoning (C-13).

Assumed, not run: `uint32` writes through `safetensors.numpy` (A-1); the tokenizer makes no network call (A-2); the logits and the greedy distinctness (A-3); the size and time (A-4, A-5); the relative import inside the fixture (A-6); the lint marker (A-7).
