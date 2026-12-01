---
id: BMX-01
title: "Read the pack config.json into BonsaiConfig, with the reference validation"
unit: units/BMX-01-config-reader.md
module: bonsai-mlx
phase: phase:foundations
milestone: M2
based_on: 5626f42
status: planned
---

# BMX-01 — Plan: config reader

This plan implements `units/BMX-01-config-reader.md`. It creates exactly two files, `air_llm/airllm/bonsai_mlx/config.py` (interface I2 of `modules/bonsai-mlx.md`) and `air_llm/tests/test_bonsai_config.py` (six tests, one per criterion). It changes no other file. No MLX code is written and nothing is loaded from the weight file.

Four findings come first. None changes the unit text or needs a decision.

1. **Missing blocker in a downstream unit, now moot.** `BMX-04` takes a `BonsaiConfig` in `open(pack_dir, config)` and reads `config.num_hidden_layers` (`units/BMX-04-component-loader.md` line 20), but its `blocked_by` is `[BMX-02, BMX-03]`. BMX-04 is done and merged (`c9d19f7`, status done in `6d85d94`): `air_llm/airllm/bonsai_mlx/loader.py` names `BonsaiConfig` only under `if TYPE_CHECKING:` (lines 11 and 12) and reads only `config.num_hidden_layers` (line 41); `test_bonsai_loader.py` passes a `SimpleNamespace` stand-in. So there is no runtime dependency and nothing to change; a done unit is not edited. Section 8, OP-1.
2. **Two checks are not in the reference.** The unit says its validation list "mirrors the reference". That holds for the schema, base type, namespace, layout, quantization, modules, duplicates, dtype and block set. It does not hold for `attention_bias` and `tie_word_embeddings`: the reference accepts both (`qwen3_5/language.py` lines 954 to 969 and 1489; `qwen3_5.py` line 150). The port has neither bias parameters nor a tied head, so the config rejects both, as BMX-06 (line 29) and BMX-08 (line 38) already assume. Decision D5.
3. **Real-pack test: inline finder, not `real_pack_dir()`.** The module rule (`modules/bonsai-mlx.md` line 310) says tests tagged `linux-local (pack)` call `real_pack_dir()`. The unit says the test finds the pack itself (unit line 41). This plan follows the unit, so the test does not depend on `tests/bonsai_fixtures.py` (BMX-02, not a blocker of BMX-01). Decision D17, OP-2.
4. **The unit file has no revision note.** Its committed edits since `e725026` are: `blocked_by` gained BMX-23; `parallel_with` now matches wave 2 of `units/README.md`; the `__init__.py` line of **Files** was removed. The plan obeys the current text, as `plans/BMX-03.md` did.

A fifth point is a trap found by the planner's probe, not a unit fact: a `@dataclass` under `from __future__ import annotations` fails when its module is loaded by file path unless the module is put in `sys.modules` before `exec_module` (section 2.1, C-10). The subprocess test in step 2 does this.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Names: `BONSAI_MODEL_TYPE`, `read_raw_config`, `is_bonsai_config`, `load_bonsai_config`, and the frozen dataclass `BonsaiConfig` with the 22 fields of I2 (`packed_blocks` and `embedding_paths` included), the classmethod `from_raw`, the method `is_linear_layer`, and the properties `rotary_dim`, `key_dim`, `value_dim`, `conv_dim`. | `modules/bonsai-mlx.md` I2 (lines 98 to 143); unit **Scope**; `air_llm/airllm/bonsai_mlx/__init__.py` lines 4 to 9 (the same five names); `air_llm/tests/test_bonsai_package_init.py` line 16 | Module text |
| D2 | The config is read with `json`, not with `transformers`: `read_raw_config(pack_dir)` is `json.load(<pack_dir>/config.json)`. No safetensors file is opened by this module. | I2 line 103; unit **Decisions** bullet 1; N9; V11 in `units/README.md` (`AutoConfig` raises on this pack) | Unit text; V11 CHECKED by the planner in an earlier round |
| D3 | Each validation failure is a `ValueError` whose message begins with the dotted location of the field, for example `text_config.head_dim`, `quantization`, `modules[2].dtype`, `modules: duplicate path 'model.embed_tokens'`. The criteria check that the field name is in the message. | Unit **Scope**; `modules/bonsai-mlx.md` "Cross-cutting decisions", bullet "Errors" (line 305) | Unit text; message form is the plan's |
| D4 | Reference checks, copied as the unit lists them: `schema_version` 2; `base_model_type` `qwen3_5`; `tensor_namespace` `mlx-vlm-qwen3_5`; `gdn_activation_layout` `grouped`; `quantization` equal to `{"bits": 2, "group_size": 128, "mode": "affine"}`; `modules` non-empty; no duplicate `path`; `dtype` `float16`; `block` in `(0, 512, 1024, 2048, 4096)`. The reference's "no output bias" rule (`prism.py` lines 24 to 27) is a check on the built model, so it belongs to BMX-05 (no bias parameter), not to the config. | Unit **Scope** and **Decisions** bullet 2; `mlx-vlm` `prism_hadamard_qwen35/config.py` lines 16 to 27 (CHECKED, read); `prism_hadamard_qwen35.py` lines 94 to 95 (duplicates), 104 to 107 (dtype), 33 (block set) (CHECKED, read) | CHECKED |
| D5 | `text_config.attention_bias` and `tie_word_embeddings` (top level and `text_config`, where present) must be `false`. The reference accepts both, so this is the unit's extra check; BMX-06 and BMX-08 assume it. | Unit **Scope**; `units/BMX-06-packed-embedding.md` line 29; `units/BMX-08-gated-full-attention.md` line 38; reference reads `attention_bias` at `qwen3_5/language.py` lines 954 to 969 and `tie_word_embeddings` at `language.py` line 1489 and `qwen3_5.py` line 150 (CHECKED, read) | Unit text; the reason is the planner's (finding 2) |
| D6 | Derived values: `rotary_dim = int(head_dim * partial_rotary_factor)`; `key_dim = Hk * Dk`; `value_dim = Hv * Dv`; `conv_dim = 2 * key_dim + value_dim`. | Unit **Decisions** bullet 3; `qwen3_5/language.py` line 976 (CHECKED, read); BMX-10 line 31 splits the convolution output at `[key_dim, 2 * key_dim]`, which needs `conv_dim` to be that sum | CHECKED |
| D7 | `is_linear_layer(i)` is `(i + 1) % full_attention_interval != 0`. | Unit **Decisions** bullet 4; `qwen3_5/language.py` line 1257 (CHECKED, read); the pack's `layer_types` (probe, C-6) | CHECKED |
| D8 | `head_dim` is read and never derived; a missing `head_dim` is an error. | B3 (`docs/apple-silicon-limitations.md` line 161); unit **Decisions** bullet 5 (5120 / 24 is not 256) | Unit text |
| D9 | `rope_theta` and `partial_rotary_factor` come from `text_config.rope_parameters`. The top-level `rope_theta`, `mrope_section`, `mrope_interleaved` and `rope_type` are not read. | I2 lines 118 and 119; B5 (`docs/apple-silicon-limitations.md` line 163); B7 (text-only, out of scope) | Module text |
| D10 | Numbers are converted with `int()` or `float()`. The pack's `rope_theta` is the JSON integer `10000000`; I2 types it `float`, so it is converted. A value that is not a number raises `ValueError` naming the field. | I2 types; probe C-6 (JSON integer) | Planner choice |
| D11 | `text_config.eos_token_id` must be present (the unit: `text_config` "with every field of I2"); a missing key raises `ValueError` naming `text_config.eos_token_id`. Its value is stored as read: an int, or `None` for a JSON `null` (I2 types it `Optional[int]`). The pack holds `248044`. A list would pass through unchanged, and BMX-12 accepts a list. | Unit **Scope** bullet 2; I2 line 128; `units/BMX-12-sampler-and-eos-defaults.md` lines 20 to 22 (the function accepts "an int, a list or None") | Unit text; value handling is the planner's (OP-4) |
| D12 | `text_config.layer_types`, when present: its length must equal `num_hidden_layers`, and entry `i` must be `"linear_attention"` exactly when `is_linear_layer(i)`. Any other string counts as a full-attention entry. | Unit **Scope** bullet "layer_types" (unit line 25); the length rule is the planner's, to avoid an `IndexError` (OP-5) | Unit text plus planner addition |
| D13 | `text_config.attention_bias` must be present and `false` (the unit says it "is False", without the "where present" it gives `tie_word_embeddings`). `tie_word_embeddings` absent, at the top level or in `text_config`, counts as `false` (the unit's "where present"; the reference default). `layer_types` absent skips its rule. `full_attention_interval` must be a positive integer, so `is_linear_layer` never divides by zero. | Unit **Scope** bullets 2, 3 and 5; `qwen3_5/config.py` lines 78 and 79 (CHECKED, read); I2 | Unit text; the interval guard is the planner's |
| D14 | `packed_blocks` maps each record's `path` to its `block`. `embedding_paths` is the frozenset of the paths whose `embedding` is `True`. Each record must have `path`, `block`, `embedding` and `dtype`; `dtype` is `float16`; `block` is in the set of D4; no path occurs twice. | I2 lines 129 and 130; unit **Scope**; I1 (paths are relative to `language_model.`) | Unit text |
| D15 | `config.py` imports only `json`, `dataclasses`, `pathlib` and `typing`. It imports no `mlx`, no `airllm`, no `transformers`. | `modules/bonsai-mlx.md` "Package layout" (line 73); unit **Decisions** bullet 4 | Module text |
| D16 | The dataclass is `frozen=True`. `packed_blocks` holds the dict that `from_raw` builds. Nothing hashes a config, so the dict is kept as it is. | I2 (`@dataclass(frozen=True)`); planner choice (OP-8) | Planner choice |
| D17 | Test file `air_llm/tests/test_bonsai_config.py`, six tests with the names of the unit. Raw dicts are built inline, with the values of `TINY_TEXT_CONFIG` (I3) copied, not imported. The real-pack test finds the pack with `os.environ.get("BONSAI_PACK_DIR") or <repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`, as the unit says, and not with `real_pack_dir()`. | Unit **Decisions** bullet 4 and line 41; `modules/bonsai-mlx.md` lines 310 and 147 to 161 (module rule, overridden here, finding 3, OP-2); `air_llm/tests/bonsai_fixtures.py` lines 208 to 211 (same rule, CHECKED, read) | Unit text (deviation from the module rule, reasoned in OP-2) |
| D18 | A test may add assertions inside its criterion. No seventh test is added. | Same rule as `plans/BMX-03.md` D14 | Planner choice |
| D19 | Tags: five criteria `linux-local`, one `linux-local (pack)`. | `units/README.md` tag table (lines 74 to 80); the unit's criteria (lines 44 to 49) | Unit text |
| D20 | No change to `air_llm/airllm/bonsai_mlx/__init__.py` (owner BMX-23; its five config names are already there), to `tests/conftest.py`, to `tests/bonsai_fixtures.py` or to any other file. | `modules/bonsai-mlx.md` line 58; `plans/DECISIONS.md` Navigator entry "Shared file `air_llm/airllm/bonsai_mlx/__init__.py`" (line 55); `units/README.md` shared-file table (lines 163 to 181) | Settled decision |
| D21 | Errors are not caught in the module. A missing `config.json` raises `FileNotFoundError` from `open`; invalid JSON raises `json.JSONDecodeError`, a `ValueError`. BMX-16 must catch both for its own check (it does, per its unit line 22). | `modules/bonsai-mlx.md` line 305; `units/BMX-16-automodel-routing.md` line 22 | Planner choice |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Repository state (at revision).** `HEAD` is `5626f42` (`docs(BMX-01): draft plan`), after BMX-04 merged (`c9d19f7`, status done in `6d85d94`). `air_llm/airllm/bonsai_mlx/` holds `__init__.py` (BMX-23), `hadamard.py` (BMX-05), `keymap.py` (BMX-03) and `loader.py` (BMX-04). `config.py` and `test_bonsai_config.py` do not exist. `air_llm/tests/` holds `bonsai_fixtures.py`, `conftest.py`, `test_bonsai_fixtures.py`, `test_bonsai_keymap.py`, `test_bonsai_hadamard.py`, `test_bonsai_loader.py` and `test_bonsai_package_init.py`. No other plan in `plans/` is in status draft or planned.
- **C-2 Blockers.** `blocked_by` is `[BMX-23, MXP-01]`. `plans/QUEUE.md` line 3 lists MXP-01, MXP-02, MXP-03, LMX-07 and BMX-23 as done. The package file already has the five config names (`__init__.py` lines 4 to 9), and `test_bonsai_package_init.py` line 16 lists them as `EXPECTED["config"]`.
- **C-3 Unit history.** `git diff e725026 HEAD -- units/BMX-01-config-reader.md` shows three edits: `blocked_by` gained BMX-23; `parallel_with` changed to `BMX-03, BMX-05, BMX-07, BMX-09, BMX-12, LMX-03, MTC-04`; the `__init__.py` line of **Files** was removed. No revision note exists in the unit file. `plans/DECISIONS.md` "Unit changes" records nothing for BMX-01.
- **C-4 Wave and symmetry.** `parallel_with` of BMX-01 is wave 2 of `units/README.md` (line 149) without BMX-01. Each of BMX-03, BMX-05, BMX-07, BMX-09, BMX-12, LMX-03 and MTC-04 lists BMX-01 back on its line 9 (grep).
- **C-5 Other units and the files of this plan.** `config.py` and `test_bonsai_config.py` are named in the **Files** list of no other unit, plan or module (grep of `units/`, `plans/`, `modules/`, `docs/`). The shared-file table of `units/README.md` has no row for them. The only BMX unit that imports `config.py` is BMX-16 (`auto_model.py`), which changes a different file.
- **C-6 The real pack's `config.json`, read as JSON only.** No safetensors file was opened. Every value below is what the criteria of BMX-01 ask for:
  - `schema_version` 2, `model_type` `prism_hadamard_qwen35`, `base_model_type` `qwen3_5`, `tensor_namespace` `mlx-vlm-qwen3_5`, `gdn_activation_layout` `grouped`, `quantization` exactly `{"bits": 2, "group_size": 128, "mode": "affine"}`.
  - Top-level `tie_word_embeddings` false; `text_config.tie_word_embeddings` false; `text_config.attention_bias` false.
  - `text_config`: `hidden_size` 5120, `intermediate_size` 17408, `num_hidden_layers` 64, `vocab_size` 248320, `num_attention_heads` 24, `num_key_value_heads` 4, `head_dim` 256, `max_position_embeddings` 262144, `rms_norm_eps` 1e-06, `full_attention_interval` 4, `linear_num_key_heads` 16, `linear_num_value_heads` 48, `linear_key_head_dim` 128, `linear_value_head_dim` 128, `linear_conv_kernel_dim` 4, `eos_token_id` 248044.
  - `text_config.rope_parameters`: `rope_theta` is the JSON integer `10000000`; `partial_rotary_factor` 0.25.
  - Derived: `rotary_dim` 64, `key_dim` 2048, `value_dim` 6144, `conv_dim` 10240; `linear_num_value_heads % linear_num_key_heads` is 0.
  - `layer_types` has 64 entries and equals the interval rule of D7 for every index. The full-attention indices are `3, 7, …, 63` (16 of them).
  - `modules`: 402 records; `block` is 1024 in all; `dtype` is `float16` in all; no duplicate `path`; `embedding` is true only for `model.embed_tokens`.
  - The real-pack test therefore needs no weight read.
- **C-7 Reference lines.** Read directly: `prism_hadamard_qwen35/config.py` 16 to 27; `prism_hadamard_qwen35.py` 28 to 36 (line 33 is the block set) and 85 to 120 (lines 92 to 111 as cited); `qwen3_5/language.py` 954 to 969, 976, 1257, 1489; `qwen3_5.py` 150; `qwen3_5/config.py` 78 and 79 (`tie_word_embeddings: bool = False`, `attention_bias: bool = False`); `air_llm/airllm/airllm_llama_mlx.py` 53 to 62 (the top-level reads that N9 names). Each citation in the unit's **Decisions** holds, except the two extra checks of D5, which the reference does not make.
- **C-8 Downstream use of `BonsaiConfig` names (grep of `units/`, `plans/`, `modules/`).** Used, all in I2: `num_hidden_layers` (BMX-04 line 20, BMX-11 line 23, BMX-13 line 24, BMX-14 line 24); `packed_blocks` (BMX-05 `make_linear`, BMX-08 line 20, BMX-10 lines 23 and 25, BMX-14 lines 23 and 26); `rotary_dim` and `rope_theta` (BMX-08 line 23); `rms_norm_eps` (BMX-08 line 22, BMX-10 line 25, BMX-11 line 21); `key_dim`, `value_dim`, `conv_dim` and the `linear_*` fields (BMX-10); `is_linear_layer` (BMX-11 line 21); `eos_token_id` (BMX-15 line 20); `max_position_embeddings` (BMX-14 line 22). The widths `hidden` and `vocab` of BMX-11 and BMX-14 are not written as attribute names; they stand for `hidden_size` and `vocab_size`. The raw names `layer_types`, `rope_parameters` and `output_gate_type` are read by no BMX consumer of `BonsaiConfig`: the grep hits for `config.rope_parameters` are in the Llama units (LMX-02, LMX-03), which read the Llama config, and BMX-08 line 42 says `output_gate_type` is unread.
- **C-9 Test infrastructure.** `air_llm/tests/conftest.py` line 16 (regex `_TOP_LEVEL_AIRLLM`) and lines 20 to 32 (`modules_to_ignore`): on macOS without MLX a test file with a top-level `import airllm` is not collected. `air_llm/tests/__init__.py` exists (empty). `air_llm/tests/bonsai_fixtures.py` lines 208 to 211 hold `real_pack_dir()`, which uses `Path(__file__).resolve().parents[2]`, the same repository root as the inline finder.
- **C-10 Probe of the code in step 1 (scratch copy under `/tmp`, outside the repository, not committed).** The file of step 1 was loaded by file path with `python3 -I`, after `sys.modules` was set, and run on the real pack's `config.json` and on the tiny raw dict of step 2. Results:
  - Real pack: every value of C-6 matches (rotary 64, key 2048, value 6144, conv 10240, 16 attention layers, 402 packed records, all block 1024, embedding paths `{"model.embed_tokens"}`, eos 248044).
  - Tiny raw dict: derived values 32, 128, 1536 and 1792; `packed_blocks` and `embedding_paths` as in step 2; `is_linear_layer` False exactly for `3` and `7`.
  - Twelve validation cases of step 2: each raised `ValueError` whose text contains the field name.
  - `is_bonsai_config`: True for the Bonsai type, False for `llama` and for `{}`.
  - No `mlx` module in `sys.modules` after the load.
  - Trap found: without `sys.modules[spec.name] = module` before `exec_module`, the `@dataclass` under `from __future__ import annotations` raises `AttributeError` in `dataclasses._is_type`. The step 2 subprocess test does the registration.
- **C-12 Revision probe (scratch copy under `/tmp`, not committed).** The step 1 sketch, with the revision's changes (D11, D13), was loaded by file path and run with `$HOME/.venvs/airllm-bonsai/bin/python -I`:
  - The draft's AC5 subprocess code, which registered the module as `airllm.bonsai_mlx.config`, printed `['airllm.bonsai_mlx.config']`, so the test would fail. Registered as `_bonsai_config_under_test` it prints `[]`. Step 2 uses that name.
  - Real pack: rotary 64, key 2048, value 6144, conv 10240, 402 packed records, embedding paths `{"model.embed_tokens"}`, eos 248044, `rope_theta` 10000000.0.
  - Tiny packs from `build_tiny_pack` (BMX-02, merged) with 8 and with 4 layers pass `load_bonsai_config`: 8 and 4 layers, 52 and 27 packed records, all block 512, `conv_dim` 1792. So BMX-13 and BMX-17, which call `load_bonsai_config` on the tiny pack, get a valid config. The tiny pack's `text_config` has `attention_bias` and `eos_token_id` (`bonsai_fixtures.py` line 25), as the real pack does (C-6).
- **C-11 BMX-02 is merged** (`git log` shows `53a633c feat(BMX-02)`), so `tests/bonsai_fixtures.py` exists in the tree. BMX-01 is not blocked by BMX-02, so importing that file would add a dependency that `blocked_by` does not declare. This is the reason for D17.

### 2.2 Read from the documents, not run

- The unit file (all sections), `modules/bonsai-mlx.md` (I1, I2, the package layout, the errors bullet, the testing principles), `units/README.md` (the wave table, the shared-file table, the tags, the verified facts V11, the traceability rows B3, B5, B11, B16, N9), `plans/DECISIONS.md` (the shared-file entry and OP5), `plans/BMX-03.md` (structure example), `plans/BMX-02.md` lines 71 to 73 (BMX-01 uses inline dicts), `plans/BMX-04.md` (working-tree draft, D7 and OP-1), `plans/QUEUE.md`.
- The downstream unit texts cited in C-8, and `units/BMX-16-automodel-routing.md` lines 20 to 37.

### 2.3 Assumed (not run)

- **A-1** The implementer's venv (`$HOME/.venvs/airllm-bonsai`, `units/README.md` "The Linux venv") exists and has pytest and NumPy. The planner did not run pytest.
- **A-2** `import airllm.bonsai_mlx.config` on Linux imports the `airllm` package without MLX. `test_bonsai_keymap.py` (BMX-03) does the same and is merged, so this is taken as true.
- **A-3** The baseline count of the suite. The implementer records it in step 0.
- **A-4** The MXP-01 collection rule on the Apple host (C-9) ignores this file there when MLX is absent. Read, not run; DAM-01 runs the suite on the Apple host.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/config.py` (new). Step 1.
2. `air_llm/tests/test_bonsai_config.py` (new). Step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `air_llm/airllm/bonsai_mlx/keymap.py`, `air_llm/airllm/bonsai_mlx/hadamard.py`, `air_llm/airllm/auto_model.py` (BMX-16), every unit, module and doc file. `plans/BMX-01.md` is committed by the orchestrator.

**Shared-file statement.** No other unit changes `config.py` or `test_bonsai_config.py` (C-5), so no order between units is needed for them. The one file of the package that names BMX-01 is `__init__.py`, which BMX-23 already changed and BMX-01 does not change. Either merge order is correct: the five config names resolve as soon as `config.py` exists, and `test_bonsai_package_init.py` passes before and after (BMX-24's test skips a missing submodule file).

## 4. Procedure

The implementer works in the worktree of `unit/BMX-01`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`.

**Step 0. Baseline.** From `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests` (no deselect: MXP-02 and MXP-03 are done). Record the passed and skipped counts. No failure is expected.

**Step 1. `air_llm/airllm/bonsai_mlx/config.py`.** The code below is the planner's sketch. It passed the probe of C-10. The implementer may reformat it, but keeps the behaviour, the field names and the message form of D3.

```python
"""Config of the Bonsai pack: config.json read with json and checked against the reference (I2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

BONSAI_MODEL_TYPE = "prism_hadamard_qwen35"
_QUANTIZATION = {"bits": 2, "group_size": 128, "mode": "affine"}
_BLOCKS = (0, 512, 1024, 2048, 4096)


def read_raw_config(pack_dir) -> dict:
    with open(Path(pack_dir) / "config.json", encoding="utf-8") as f:
        return json.load(f)


def is_bonsai_config(raw) -> bool:
    return isinstance(raw, dict) and raw.get("model_type") == BONSAI_MODEL_TYPE


def load_bonsai_config(pack_dir) -> "BonsaiConfig":
    return BonsaiConfig.from_raw(read_raw_config(pack_dir))


def _linear(i: int, interval: int) -> bool:
    return (i + 1) % interval != 0


def _require(obj, key, path):
    if key not in obj:
        raise ValueError(f"{path}: field is missing")
    return obj[key]


def _number(kind, value, path):
    try:
        return kind(value)
    except (TypeError, ValueError):
        raise ValueError(f"{path}: not a number, found {value!r}") from None


@dataclass(frozen=True)
class BonsaiConfig:
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    vocab_size: int
    rms_norm_eps: float
    full_attention_interval: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    max_position_embeddings: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    quant_bits: int
    quant_group_size: int
    eos_token_id: Optional[int]
    packed_blocks: Mapping[str, int]
    embedding_paths: frozenset

    @classmethod
    def from_raw(cls, raw: dict) -> "BonsaiConfig":
        if not isinstance(raw, dict):
            raise ValueError("config.json: the top level must be a JSON object")
        for key, expected in (("model_type", BONSAI_MODEL_TYPE), ("schema_version", 2),
                              ("base_model_type", "qwen3_5"), ("tensor_namespace", "mlx-vlm-qwen3_5"),
                              ("gdn_activation_layout", "grouped"), ("quantization", _QUANTIZATION)):
            if raw.get(key) != expected:
                raise ValueError(f"{key}: expected {expected!r}, found {raw.get(key)!r}")
        modules = raw.get("modules")
        if not isinstance(modules, list) or not modules:
            raise ValueError("modules: must be a non-empty list")
        if raw.get("tie_word_embeddings", False) is not False:
            raise ValueError("tie_word_embeddings: must be false")
        text = _require(raw, "text_config", "text_config")
        if not isinstance(text, dict):
            raise ValueError("text_config: must be an object")
        if _require(text, "attention_bias", "text_config.attention_bias") is not False:
            raise ValueError("text_config.attention_bias: must be false")
        if text.get("tie_word_embeddings", False) is not False:
            raise ValueError("text_config.tie_word_embeddings: must be false")
        rope = _require(text, "rope_parameters", "text_config.rope_parameters")
        if not isinstance(rope, dict):
            raise ValueError("text_config.rope_parameters: must be an object")

        def get(kind, name, source=text, where="text_config"):
            return _number(kind, _require(source, name, f"{where}.{name}"), f"{where}.{name}")

        hk = get(int, "linear_num_key_heads")
        hv = get(int, "linear_num_value_heads")
        if hk <= 0 or hv % hk:
            raise ValueError("text_config.linear_num_value_heads: must be a multiple of linear_num_key_heads")
        interval = get(int, "full_attention_interval")
        if interval <= 0:
            raise ValueError("text_config.full_attention_interval: must be a positive integer")
        n = get(int, "num_hidden_layers")
        types = text.get("layer_types")
        if types is not None:
            if not isinstance(types, list) or len(types) != n:
                raise ValueError("text_config.layer_types: must be a list with one entry per layer")
            for i, kind in enumerate(types):
                if (kind == "linear_attention") != _linear(i, interval):
                    raise ValueError(f"text_config.layer_types[{i}]: {kind!r} does not match full_attention_interval")
        packed, embedding = {}, set()
        for k, rec in enumerate(modules):
            where = f"modules[{k}]"
            if not isinstance(rec, dict):
                raise ValueError(f"{where}: must be an object")
            for key in ("path", "block", "embedding", "dtype"):
                _require(rec, key, f"{where}.{key}")
            if rec["dtype"] != "float16":
                raise ValueError(f"{where}.dtype: must be 'float16', found {rec['dtype']!r}")
            if rec["block"] not in _BLOCKS:
                raise ValueError(f"{where}.block: must be one of {_BLOCKS}, found {rec['block']!r}")
            path = rec["path"]
            if path in packed:
                raise ValueError(f"modules: duplicate path {path!r}")
            packed[path] = rec["block"]
            if rec["embedding"] is True:
                embedding.add(path)
        return cls(
            hidden_size=get(int, "hidden_size"),
            intermediate_size=get(int, "intermediate_size"),
            num_hidden_layers=n,
            vocab_size=get(int, "vocab_size"),
            rms_norm_eps=get(float, "rms_norm_eps"),
            full_attention_interval=interval,
            num_attention_heads=get(int, "num_attention_heads"),
            num_key_value_heads=get(int, "num_key_value_heads"),
            head_dim=get(int, "head_dim"),
            rope_theta=get(float, "rope_theta", rope, "text_config.rope_parameters"),
            partial_rotary_factor=get(float, "partial_rotary_factor", rope, "text_config.rope_parameters"),
            max_position_embeddings=get(int, "max_position_embeddings"),
            linear_num_key_heads=hk,
            linear_num_value_heads=hv,
            linear_key_head_dim=get(int, "linear_key_head_dim"),
            linear_value_head_dim=get(int, "linear_value_head_dim"),
            linear_conv_kernel_dim=get(int, "linear_conv_kernel_dim"),
            quant_bits=_QUANTIZATION["bits"],
            quant_group_size=_QUANTIZATION["group_size"],
            eos_token_id=_require(text, "eos_token_id", "text_config.eos_token_id"),
            packed_blocks=packed,
            embedding_paths=frozenset(embedding),
        )

    def is_linear_layer(self, i: int) -> bool:
        return _linear(i, self.full_attention_interval)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim
```

**Step 2. `air_llm/tests/test_bonsai_config.py`.** Imports: `copy`, `importlib.util`, `os`, `subprocess`, `sys`, `pathlib.Path`, `pytest`, and `from airllm.bonsai_mlx.config import BonsaiConfig, BONSAI_MODEL_TYPE, is_bonsai_config, load_bonsai_config` at top level (as the keymap test does). Six tests, one per criterion, with the names of the unit.

- **Raw dicts (inline).** `TINY_TEXT` copies the values of I3 for `text_config`, plus `"layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"]`. `TINY_RAW` adds the top-level fields (`schema_version` 2, `model_type`, `base_model_type` `qwen3_5`, `tensor_namespace` `mlx-vlm-qwen3_5`, `gdn_activation_layout` `grouped`, `quantization` `{"bits": 2, "group_size": 128, "mode": "affine"}`, `tie_word_embeddings` false, `text_config`) and two module records: `{"path": "model.embed_tokens", "block": 512, "embedding": True, "dtype": "float16"}` and `{"path": "model.layers.3.self_attn.q_proj", "block": 512, "embedding": False, "dtype": "float16"}`. Every test deep-copies `TINY_RAW` before it changes it.
- **`test_from_raw_minimal`** (AC1). `BonsaiConfig.from_raw(copy)`. Asserts each of the 22 fields against `TINY_TEXT` and the constants: `hidden_size` 512, `intermediate_size` 1024, `num_hidden_layers` 8, `vocab_size` 248320, `rms_norm_eps` 1e-06, `full_attention_interval` 4, `num_attention_heads` 4, `num_key_value_heads` 2, `head_dim` 128, `rope_theta` 1e7, `partial_rotary_factor` 0.25, `max_position_embeddings` 4096, `linear_num_key_heads` 2, `linear_num_value_heads` 6, `linear_key_head_dim` 64, `linear_value_head_dim` 256, `linear_conv_kernel_dim` 4, `quant_bits` 2, `quant_group_size` 128, `eos_token_id` 248044, `packed_blocks` `{"model.embed_tokens": 512, "model.layers.3.self_attn.q_proj": 512}`, `embedding_paths` `frozenset({"model.embed_tokens"})`. Then the four properties: `rotary_dim` 32, `key_dim` 128, `value_dim` 1536, `conv_dim` 1792.
- **`test_layer_dispatch`** (AC2). For `i` in `range(8)`, `is_linear_layer(i)` is `i not in (3, 7)`.
- **`test_validation_errors`** (AC3). Parametrized over the twelve cases below. Each deep-copies `TINY_RAW`, applies the change, expects `ValueError`, and asserts that the field name is in `str(exc.value)`.

  | Case | Change to `TINY_RAW` | Field name in the message |
  |---|---|---|
  | wrong model_type | `model_type` = `"llama"` | `model_type` |
  | schema_version 1 | `schema_version` = 1 | `schema_version` |
  | missing head_dim | delete `text_config.head_dim` | `head_dim` |
  | missing rope_theta | delete `text_config.rope_parameters.rope_theta` | `rope_theta` |
  | quantization.bits 4 | `quantization.bits` = 4 | `quantization` |
  | empty modules | `modules` = `[]` | `modules` |
  | duplicate module path | append a copy of `modules[0]` | `modules` (and the path) |
  | module dtype float32 | `modules[0].dtype` = `"float32"` | `dtype` |
  | attention_bias True | `text_config.attention_bias` = True | `attention_bias` |
  | tie_word_embeddings True | `text_config.tie_word_embeddings` = True | `tie_word_embeddings` |
  | layer_types breaks the rule | `text_config.layer_types[3]` = `"linear_attention"` | `layer_types` |
  | gdn_activation_layout ungrouped | `gdn_activation_layout` = `"ungrouped"` | `gdn_activation_layout` |

- **`test_is_bonsai_config`** (AC4). True for `{"model_type": "prism_hadamard_qwen35"}`; False for `{"model_type": "llama"}` and `{}`.
- **`test_config_module_does_not_import_mlx`** (AC5). Runs `[sys.executable, "-I", "-c", CODE, str(path)]` with `check=True` and asserts that stdout, stripped, is `[]`. `path` is `Path(__file__).resolve().parents[1] / "airllm" / "bonsai_mlx" / "config.py"`. `CODE` is:

  ```python
  import importlib.util, sys
  spec = importlib.util.spec_from_file_location("_bonsai_config_under_test", sys.argv[1])
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module  # needed by @dataclass under `from __future__ import annotations`
  spec.loader.exec_module(module)
  print(sorted(k for k in sys.modules if k.split(".")[0] in ("mlx", "airllm")))
  ```

  The filter covers `mlx` and `airllm`; the unit asks for `mlx`, and the extra name is a stronger check, as D18 allows. The module is registered under the name `_bonsai_config_under_test`, not `airllm.bonsai_mlx.config`: with the package name, the registration itself puts `airllm.bonsai_mlx.config` into `sys.modules` and the test prints `['airllm.bonsai_mlx.config']` and fails (C-12). Loading by file path under a name outside `airllm` also proves that `config.py` needs no `airllm` import.
- **`test_real_pack_config`** (AC6, tag `linux-local (pack)`). `pack = Path(os.environ.get("BONSAI_PACK_DIR") or Path(__file__).resolve().parents[2] / ".models" / "Ternary-Bonsai-2.5-27B-mlx-2bit")`. `pytest.skip` when `pack` is not a directory. Otherwise `cfg = load_bonsai_config(pack)` and the assertions of the criterion, plus `eos_token_id` 248044, `set(cfg.packed_blocks.values()) == {1024}`, and `[i for i in range(64) if not cfg.is_linear_layer(i)] == list(range(3, 64, 4))`. The test reads `config.json` only and never opens `model.safetensors`.

**Step 3. Run the checks** (section 5). From `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`:

- `T tests/test_bonsai_config.py -rs`: `6 passed`, with no skip line (the pack is present, C-6).
- `T tests`: the passed count is the step 0 count plus 6, and nothing fails.
- `git status --short` shows exactly `?? air_llm/airllm/bonsai_mlx/config.py` and `?? air_llm/tests/test_bonsai_config.py`.

**Step 4. Negative control** (not a criterion; the implementer records the result). In a scratch copy of `air_llm/` under `/tmp`, not in the repository, change `is_linear_layer` to `i % full_attention_interval != 0`. `test_layer_dispatch` must fail. Delete the copy.

**Step 5. Commit.** On `unit/BMX-01`, commit the two files by path with `feat(BMX-01): config reader with reference validation`, as BMX-03 did. The implementer does not change the unit file or this plan.

## 5. One test for each acceptance criterion

The check command is `T` of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_config.py::test_from_raw_minimal` | `1 passed`; the 22 fields of `TINY_TEXT` and the module records; `rotary_dim` 32, `key_dim` 128, `value_dim` 1536, `conv_dim` 1792 | new, step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_config.py::test_layer_dispatch` | `1 passed`; `is_linear_layer` False exactly for `3` and `7` | new |
| AC3 | `linux-local` | `T tests/test_bonsai_config.py::test_validation_errors` | `12 passed` (one per case); each raises `ValueError` naming the field | new |
| AC4 | `linux-local` | `T tests/test_bonsai_config.py::test_is_bonsai_config` | `1 passed`; True, False, False | new |
| AC5 | `linux-local` | `T tests/test_bonsai_config.py::test_config_module_does_not_import_mlx` | `1 passed`; subprocess prints `[]` | new |
| AC6 | `linux-local (pack)` | `T tests/test_bonsai_config.py::test_real_pack_config` | `1 passed`, not skipped; the values of C-6 | new |

Notes:

- `T tests/test_bonsai_config.py::test_validation_errors` is one test with twelve parameter sets, so its pytest count is `12 passed`. The criterion counts it as one test.
- AC1 to AC5 do not depend on the pack. AC6 needs the pack, which is present on the planning host (C-6), so it must not skip.

## 6. Agreement with the downstream units and the shared files

- **BMX-04** (done, merged in `c9d19f7`). `open(pack_dir, config)` reads only `config.num_hidden_layers` (`loader.py` line 41), which is an `int` in I2. `loader.py` imports `BonsaiConfig` only under `TYPE_CHECKING` (lines 11 and 12), so merging `config.py` changes nothing there, and `test_bonsai_loader.py` keeps its stand-in. Section 8, OP-1.
- **BMX-08** (`blocked_by` BMX-01). Uses `rotary_dim`, `rope_theta`, `head_dim`, `rms_norm_eps`, `num_attention_heads`, `num_key_value_heads`, and it assumes that `attention_bias` is rejected here (BMX-08 line 38). D5 gives that, and `rope_inv_freq(config.rotary_dim, config.rope_theta)` takes a `float` as I2 types it.
- **BMX-10** (`blocked_by` BMX-01). Uses `key_dim`, `value_dim`, `conv_dim`, `linear_conv_kernel_dim`, the `linear_*` fields and `rms_norm_eps`. It assumes `gdn_activation_layout` is `grouped` (BMX-10 line 44), which D4 enforces.
- **BMX-11** (`blocked_by` BMX-04, BMX-08, BMX-10). Uses `is_linear_layer` and `rms_norm_eps` (line 21) and `num_hidden_layers` (line 23). All are in I2 and match D7.
- **BMX-12** (parallel with BMX-01). Takes `config_eos_token_id`, which BMX-15 passes as `self.config.eos_token_id`. D11 gives an `int` for the pack. A list would also be accepted by BMX-12.
- **BMX-13** (`blocked_by` BMX-01, BMX-04). `load_bonsai_config(self.model_local_path)` (line 24) returns the object of D1. Its tiny-pack criterion asserts `config.num_hidden_layers == 8` (line 43); the tiny pack's `config.json` passes every check of step 1 (C-12).
- **BMX-14** (`blocked_by` BMX-06, BMX-11, BMX-13). Uses `max_position_embeddings` (line 22), `num_hidden_layers` (line 24), `packed_blocks["model.embed_tokens"]` (line 23) and `packed_blocks` for `lm_head` (line 26, through `make_linear`). The widths `hidden` and `vocab` are not written as attribute names in the unit; they stand for `hidden_size` and `vocab_size` of I2.
- **BMX-15** (`blocked_by` BMX-12, BMX-14). `load_generation_defaults(self.model_local_path, self.config.eos_token_id)` (line 20). Matches D11.
- **BMX-16** (`blocked_by` BMX-13, MXP-05). Imports `read_raw_config` and `is_bonsai_config` at the top of `auto_model.py` (line 20), and treats a JSON or read error as "not Bonsai" (line 22). D1 and D21 give those names and errors. `config.py` imports no `mlx` (D15), so the import is safe on Linux (criterion AC5).
- **BMX-17** (`blocked_by` BMX-13). Its tiny-pack criterion asserts `config.num_hidden_layers == 8` (line 37). Same as BMX-13.
- **BMX-06** (`blocked_by` BMX-05). Assumes that BMX-01 rejects `tie_word_embeddings` true (line 29). D5 gives that.
- **BMX-03** (parallel). Its real-pack test uses the literal layer count 64 (`plans/BMX-03.md` OP-6). BMX-01 reads the same 64 (C-6), so the two agree.
- **BMX-05, BMX-07, BMX-09** (parallel). None imports `config.py`. BMX-05's `make_linear` takes the `packed_blocks` mapping, which is a `dict` in D16, as its signature requires.
- **BMX-19** does not use `BonsaiConfig`. It builds the reference config from the raw `text_config` minus `layer_types` (line 21), so D12 does not affect it.
- **LMX-03 and MTC-04** (parallel). Neither touches a Bonsai file.
- **`__init__.py`** (BMX-23, merged). Its five config names are at lines 4 to 9, and BMX-01 changes nothing there (D20).

## 7. Review parts

One part, because the plan is small.

- **Part 1 — config reader and its tests.** Steps 0, 1, 2, 3, 4 and 5. Tests: AC1 `test_from_raw_minimal`, AC2 `test_layer_dispatch`, AC3 `test_validation_errors`, AC4 `test_is_bonsai_config`, AC5 `test_config_module_does_not_import_mlx`, AC6 `test_real_pack_config`. The reviewer checks that `git status --short` lists only the two files of section 3; that AC1 to AC6 each map to one test in `test_bonsai_config.py`; that `config.py` imports only the standard library; that the real-pack values in `test_real_pack_config` are those of C-6; that the subprocess test registers the module under a name outside `airllm` (`_bonsai_config_under_test`) before `exec_module`; and that no test opens `model.safetensors`.

## 8. Open points

These are decided by the planner with the simplest option. No question is open for a person.

- **OP-1. BMX-04 has no blocker on BMX-01 (finding 1). Closed, no action.** BMX-04 is done, so its unit is not changed, and its merged `loader.py` has no runtime import of `config.py` (`TYPE_CHECKING` only). The missing edge therefore has no effect on any merge order. BMX-01's `unblocks` is not changed either: BMX-13, which uses both, already lists both as blockers.
- **OP-2. The real-pack test finds the pack inline (D17).** The module rule says `real_pack_dir()`; the unit says inline. The inline finder is used because BMX-01 is not blocked by BMX-02, and importing `tests/bonsai_fixtures.py` would add a dependency that `blocked_by` does not declare. The two finders use the same rule (`bonsai_fixtures.py` lines 208 to 211).
- **OP-3. Two checks go beyond the reference (D5).** `attention_bias` and `tie_word_embeddings` are rejected although the reference accepts them. The port has neither feature, so accepting them would load a model that is wrong silently. The unit's "mirrors the reference" is therefore true for every check except these two. The orchestrator may correct the unit's wording; this plan does not edit it.
- **OP-4. `eos_token_id` must be present and is stored as read (D11).** The unit asks `text_config` to hold every field of I2, so a missing key is an error; a JSON `null` gives `None`, as I2's `Optional[int]` allows. The pack and the tiny pack hold an integer. A list would pass through unchanged, as BMX-12 accepts it. No test covers a list, a `null` or a missing key; AC3's case list is closed (D18).
- **OP-12. `attention_bias` must be present (D13).** The unit says `text_config.attention_bias` "is False" and adds "where present" only for `tie_word_embeddings`, so a missing `attention_bias` is an error. Both packs hold it. Not covered by a test beyond AC3's `attention_bias True` case.
- **OP-5. `layer_types` (D12).** The length rule and the literal rule (only `"linear_attention"` counts as linear) are planner additions. The pack satisfies both (C-6).
- **OP-6. Fields not validated.** `rope_type`, `mrope_section`, `mrope_interleaved`, `vision_config`, `mtp_*`, the image and video ids are not read or checked (B7, B11, B16). The pack's `rope_type` is `default` (C-6). The unit's list is closed, so no check is added for `rope_type`. A future pack with another `rope_type` would be read silently; this is not a case of the pack in hand.
- **OP-7. Subprocess loader.** It must register the module in `sys.modules` before `exec_module`, because of the dataclass trap (C-10). The step 2 code does this.
- **OP-8. `packed_blocks` in a frozen dataclass (D16).** A `dict` is not hashable, so `hash(config)` would fail. Nothing hashes a config; the dict is kept.
- **OP-9. Errors from `json` (D21).** A missing `config.json` raises `FileNotFoundError` from `open`; invalid JSON raises `json.JSONDecodeError`. `is_bonsai_config` returns False for non-dict JSON, and `from_raw` raises `ValueError` for it.
- **OP-10. Duplicated values in the test.** The test copies the values of `TINY_TEXT_CONFIG` (I3) instead of importing them. A later change to the fixture would show only in BMX-13's tests. Accepted.
- **OP-11. Apple host collection (A-4).** On macOS without MLX, MXP-01's rule ignores this test file, because it imports `airllm` at the top. The unit's tags are `linux-local`, so this is accepted; DAM-01 runs the suite on the Apple host.
