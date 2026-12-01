---
id: BMX-03
title: "Key map and key index: keep the pack's names, assign each key to one component, ignore vision keys"
unit: units/BMX-03-key-map.md
module: bonsai-mlx
phase: phase:foundations
milestone: M2
based_on: 0dcfcd0
status: planned
---

# BMX-03 — Plan: key map and key index

This plan implements `units/BMX-03-key-map.md`. It creates exactly two files, `air_llm/airllm/bonsai_mlx/keymap.py` (interface I4, `keymap.py` part) and `air_llm/tests/test_bonsai_keymap.py` (six tests, one per criterion). It changes no other file. No MLX code is written.

Four findings come first. None of them changes the unit text.

1. Criterion `test_names_are_kept` names `self_attn.q_proj.weight` as a local name of a literal list. `self_attn` exists only in attention layers (I1; layers 3 and 7 of the tiny pack, `(i + 1) % 4 == 0`). The plan puts that key in layer 3 of a four-layer list (OP-5).
2. The unit's **Files** list no longer names `air_llm/airllm/bonsai_mlx/__init__.py` (its committed edit removed that line). The file belongs to BMX-23, which is done, and it already lists the three names of I4 (`__init__.py` lines 10 to 13). BMX-03 adds no export.
3. The unit file has no revision note. Its committed edits since `e725026` are: `blocked_by` gained BMX-23; `parallel_with` now matches wave 2 of `units/README.md`; the `__init__.py` line of **Files** was removed. The plan obeys the current text.
4. The docs row F12 cites the persister's replacement chain at lines 16 to 49 (`docs/apple-silicon-limitations.md` line 55). The unit and row B18 cite lines 16 to 55. The function `map_torch_to_mlx` spans lines 16 to 55 (C-7), so the unit's citation holds. No change is needed.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | The module exports `component_names(num_hidden_layers)`, `component_prefix(component)`, and the class `BonsaiKeyIndex` with `from_keys(keys, num_hidden_layers)`, the attributes `components` and `ignored`, and the method `keys_for(component)`. | `modules/bonsai-mlx.md` I4 (lines 176 to 188); unit **Scope** | Unit text |
| D2 | Pack keys: four prefixes, each with the trailing dot: `language_model.model.embed_tokens.`, `language_model.model.layers.<i>.`, `language_model.model.norm.`, `language_model.lm_head.`. Component names are `"embed"`, `"layers.0"` … `"layers.<n-1>"`, `"norm"`, `"lm_head"`, in this order. | `modules/bonsai-mlx.md` I1 (lines 83 to 96, and line 94) | CHECKED: header of the real pack (C-8) |
| D3 | A key that does not start with `language_model.` goes to `ignored`, sorted. A `language_model.` key that matches no component raises `ValueError` naming the key. That includes `language_model.mtp.*` and a layer index `>= num_hidden_layers`. | Unit **Scope** and **Decisions** bullet 3; `units/README.md` traceability rows B11, B16 (line 280); docs rows B11 and B16 (lines 231 and 232) | Unit text |
| D4 | Prefixes end with a dot, so `layers.1.` never matches `layers.10.`. | Unit **Decisions** bullet 1; I1 | Unit text |
| D5 | A component with no key raises `ValueError` naming the component. | Unit **Scope** | Unit text |
| D6 | Local names are the pack's own names (`mlp.up_proj.weight`, `self_attn.q_proj.signs`, `linear_attn.A_log`). No renaming table, no global text replacement. | Unit **Decisions** bullet 2; docs B18 (line 219, section 7.5) and F12 (line 55); persister chain (C-7) | CHECKED (C-7) |
| D7 | `keymap.py` is pure Python: no `mlx`, no `safetensors`, no `numpy`. Its imports are standard library only. | Unit **Decisions** bullet 4; `modules/bonsai-mlx.md` "Package layout" paragraph (line 73) | Unit text |
| D8 | No change to `mlx_model_persister.py`, `utils.py`, the split, or any persister. | Unit **Out of scope**; `plans/DECISIONS.md` OP5 (line 18: "BMX-03 and BMX-04 exclude the persister and the split"); `units/README.md` OP5 row (line 258) | Settled decision |
| D9 | `bonsai_mlx/__init__.py` has one owner, BMX-23. BMX-03 does not edit it. | `plans/DECISIONS.md` Navigator entry "Shared file `air_llm/airllm/bonsai_mlx/__init__.py`"; `units/README.md` paragraph after the shared-file table (line 183); `modules/bonsai-mlx.md` line 58 | CHECKED (C-4) |
| D10 | Errors are plain `ValueError` (a missing component, an unknown key) with the key or component name in the message. An unknown component name raises `KeyError` (see OP-1). | `modules/bonsai-mlx.md` "Cross-cutting decisions", "Errors" bullet (line 305); unit **Scope**; `units/BMX-04-component-loader.md` line 23 ("An unknown component name raises `KeyError`") | Unit text; OP-1 is a planner choice |
| D11 | Test file `air_llm/tests/test_bonsai_keymap.py`. No network, no write into the repository. The real-pack test uses `real_pack_dir()` and calls `pytest.skip` when it returns `None`. | `modules/bonsai-mlx.md` "Testing principles" (lines 307 to 314); I3 `real_pack_dir` | Module text |
| D12 | Tags: five criteria `linux-local`, one `linux-local (pack)`. | `units/README.md` tag table (lines 74 to 80); the unit's criteria | Unit text |
| D13 | No change ID beyond B18 and F12, which the traceability table maps to BMX-03. B11 and B16 map to BMX-01 and BMX-03. | `units/README.md` traceability (lines 280, 286) | CHECKED |
| D14 | The six test names and criteria are kept as written. The plan adds assertions inside them and no seventh test. | Planner choice; the same rule as `plans/BMX-02.md` section 5 | Planner choice |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** Repository state at planning: `HEAD` is `0dcfcd0`, `git status --short` is empty. `plans/BMX-03.md` did not exist. `air_llm/airllm/bonsai_mlx/` holds only `__init__.py`. `keymap.py` and `test_bonsai_keymap.py` do not exist.
- **C-2** Blockers. `blocked_by` is `[BMX-23, MXP-01]`. `plans/QUEUE.md` says BMX-03 is available: "Blocked by BMX-23, MXP-01 (both done)". `plans/BMX-23.md` has `status: done`. The package file and its tests (`air_llm/tests/test_bonsai_package_init.py`) are merged.
- **C-3** Unit history. The unit file has no revision note. `git diff e725026 HEAD -- units/BMX-03-key-map.md` shows three edits: `blocked_by` gained BMX-23; `parallel_with` changed from `BMX-01, BMX-02, BMX-05, BMX-07, BMX-09, BMX-12, LMX-01, LMX-02` to `BMX-01, BMX-05, BMX-07, BMX-09, BMX-12, LMX-03, MTC-04`; the line `air_llm/airllm/bonsai_mlx/__init__.py (new if missing; fixed content)` was removed from **Files**. `plans/DECISIONS.md` "Unit changes" has no BMX-03 entry; the BMX-23/BMX-24 split (`cd47bf9`) changed no BMX-03 text.
- **C-4** `parallel_with` of BMX-03 is wave 2 of `units/README.md` (line 149): BMX-01, BMX-05, BMX-07, BMX-09, BMX-12, LMX-03, MTC-04. Each of these lists BMX-03 back in its own `parallel_with` (grep of `units/`). BMX-02 is wave 1 and is not in the list, which is consistent: BMX-03 does not depend on BMX-02.
- **C-5** Other units and plans that name BMX-03 or the new files. `grep` over `units/`, `modules/` and `plans/` for `BMX-03`, `keymap` and `test_bonsai_keymap`: units BMX-01 (`parallel_with`, and line 31: "The key layout of the weights (BMX-03)"), BMX-04 (`blocked_by`), BMX-05, BMX-07, BMX-09, BMX-12, LMX-03 and MTC-04 (`parallel_with`); `plans/BMX-23.md` (the `__init__.py` table); `plans/BMX-02.md`; `plans/DECISIONS.md`; `plans/QUEUE.md`. No unit or draft plan (`plans/LMX-01.md` included) names `keymap.py` or `test_bonsai_keymap.py` as a file it changes.
- **C-6** Downstream use of the index (grep and reading):
  - BMX-04 (`units/BMX-04-component-loader.md`, lines 8, 20, 21, 23, 40): `BonsaiKeyIndex.from_keys(keys, config.num_hidden_layers)`; `index.keys_for(component)` read as a dict of local name to full key; "An unknown component name raises `KeyError`"; criterion `test_reads_only_the_component` counts 32 reads for `layers.3`.
  - BMX-13 (`units/BMX-13-model-class-constructor.md`, lines 43 and 50): `weights.index.components` has length 11 on the tiny pack and 67 on the real pack.
  - BMX-14 (lines 23, 24, 47): loads `embed`, `layers.0` … `layers.<i>`, `norm`, `lm_head` in that order, with `strict=True`. This is the order of `component_names`.
  - BMX-11 (lines 20, 33, 39, 44): `mlp.gate_proj` and the attention or GDN names are the module attributes; `load_weights(strict=True)` checks names and shapes but not dtypes (V8).
  - BMX-08 (line 56), BMX-10 (line 59), BMX-05 (line 40): parameter names equal the local names of I1.
  - BMX-19 (line 24): loads the reference's own names (`language_model.` removed). It does not use BMX-03.
  - BMX-20 (line 21) and BMX-21 (line 19): use `real_pack_dir` or `BONSAI_PACK_DIR`, and do not import the key map.
  - BMX-01 (line 41): its real-pack test finds the pack by `BONSAI_PACK_DIR` or `<repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`, the same rule as `real_pack_dir()`.
- **C-7** The persister chain. `air_llm/airllm/persist/mlx_model_persister.py` function `map_torch_to_mlx` spans lines 16 to 55 (`return model` at line 55). Its steps are: remove `model.`; `mlp` to `feed_forward`; `down_proj` to `w2`; `up_proj` to `w3`; `gate_proj` to `w1`; `input_layernorm` to `attention_norm`; `post_attention_layernorm` to `ffn_norm`; `lm_head` to `output`; `embed_tokens` to `tok_embeddings`; `self_attn` to `attention`; `q_proj`, `k_proj`, `v_proj`, `o_proj` to `wq`, `wk`, `wv`, `wo`. Removing `model.` from `language_model.model.layers.0.…` gives `language_layers.0.…`, because `language_model.` contains `model.`. This matches B18 (docs line 219).
- **C-8** The real pack's header (read by the planner with `python3 -I`, header only, no tensor read; file `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/model.safetensors`):
  - 2390 keys in total; 2057 start with `language_model.`; 333 start with `vision_tower.` and nothing else is outside `language_model.`.
  - Under `language_model.`: 64 layers, each with 32 keys (indices 0 to 63); `embed` 4; `norm` 1; `lm_head` 4. Every `language_model.` key matches one of the four prefixes.
  - Layer 0 (a GDN layer) has 32 local names: `input_layernorm.weight`, `post_attention_layernorm.weight`, `linear_attn.{in_proj_qkv,in_proj_z,out_proj}.{weight,scales,biases,signs}`, `linear_attn.{in_proj_a,in_proj_b}.weight`, `linear_attn.conv1d.weight`, `linear_attn.{A_log,dt_bias}`, `linear_attn.norm.weight`, `mlp.{gate_proj,up_proj,down_proj}.{weight,scales,biases,signs}`. That is 24 packed and 8 dense, the arithmetic of BMX-02 C-9.
  - This agrees with V15 and with the unit's numbers (67 components, 2390 keys, 333 ignored).
- **C-9** The pack is present on the planning host, so the real-pack test must run and must not skip (C-8 read it).
- **C-10** Test infrastructure, read: `air_llm/tests/__init__.py` exists, so the relative import `from .bonsai_fixtures import …` works (the pattern of `air_llm/tests/test_bonsai_fixtures.py` line 11). `air_llm/tests/bonsai_fixtures.py`: `EOS_IDS` line 17, `TINY_BLOCK` line 29, the two vision decoys lines 88 and 89, `real_pack_dir` lines 208 and 209 (reads `BONSAI_PACK_DIR`, else the repository default). `air_llm/tests/conftest.py`: `_TOP_LEVEL_AIRLLM` regex line 16, `collect_ignore` line 32, `import pytest` line 35, `tiny_pack_dir` line 39.
- **C-11** Ordering with BMX-24. BMX-24 (`units/BMX-24-package-exports-resolve.md`, criterion) skips a name whose submodule file does not exist. `keymap.py` is created with all three names at once, so there is no state where the file exists without them. The test passes in either merge order.
- **C-12** Docs. Section 7.5 of `docs/apple-silicon-limitations.md` (heading line 215) holds rows B18 (line 219), B11 (line 231) and B16 (line 232). Row F12 is line 55. `docs/apple-silicon-review.md`: `grep` for "key map", "key mapping", "keymap", "global", "F12" and "B18" finds no key-map statement.

### 2.2 Read from the documents, not run

- The unit file (Scope, Decisions, six criteria, Files) and the module file `modules/bonsai-mlx.md` (I1, I4, the package layout, the testing principles, the errors bullet).
- `units/README.md`: the wave table, the shared-file table, the tags, the verified facts V8 and V15, the traceability table.
- `plans/DECISIONS.md`: OP5 and the Navigator entries on the shared file and on the unit-change policy.
- The downstream unit texts cited in C-6.
- `plans/BMX-02.md`, the structure example.

### 2.3 Assumed (not run)

- **A-1** `safetensors.safe_open(path, framework="numpy").keys()` lists the key names without reading tensor data. The planner read the header with `struct` and `json`, which is the same format. The implementer's real-pack test shows the cost.
- **A-2** `from .bonsai_fixtures import real_pack_dir` works in the new test file, as it does in `test_bonsai_fixtures.py` (C-10). Not run here.
- **A-3** The MXP-01 ignore rule matches the top-level line `from airllm.bonsai_mlx.keymap import …` (regex of C-10). So the file is ignored on macOS without MLX. Read, not run.
- **A-4** The baseline count of the whole suite. Not run by the planner; the implementer records it before the first edit.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/keymap.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_keymap.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `air_llm/airllm/persist/mlx_model_persister.py`, `air_llm/airllm/utils.py`, every unit, module and doc file. `plans/BMX-03.md` is committed by the orchestrator.

## 4. Procedure

The implementer works in the worktree of `unit/BMX-03`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`.

**Step 0. Baseline.** From `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests` (no deselect: MXP-02 and MXP-03 are done). Record the passed count.

**Step 1. `air_llm/airllm/bonsai_mlx/keymap.py`.** Standard library only. The public names are exactly `component_names`, `component_prefix` and `BonsaiKeyIndex`; helpers are private.

```python
"""Key map of the Bonsai pack: the component that owns each key of model.safetensors (I1, I4)."""

_LM = "language_model."
_FIXED = {
    "embed": "language_model.model.embed_tokens.",
    "norm": "language_model.model.norm.",
    "lm_head": "language_model.lm_head.",
}


def component_names(num_hidden_layers):
    return ["embed"] + [f"layers.{i}" for i in range(num_hidden_layers)] + ["norm", "lm_head"]


def component_prefix(component):
    if component in _FIXED:
        return _FIXED[component]
    index = component[len("layers."):] if component.startswith("layers.") else ""
    if index.isascii() and index.isdigit() and str(int(index)) == index:
        return f"language_model.model.layers.{index}."
    raise KeyError(component)


class BonsaiKeyIndex:
    def __init__(self, components, by_component, ignored):
        self.components = components        # list[str], in component_names order
        self.ignored = ignored              # sorted full keys, never loaded
        self._by_component = by_component   # component -> {local name: full key}

    @classmethod
    def from_keys(cls, keys, num_hidden_layers):
        components = component_names(num_hidden_layers)
        owner = {component_prefix(c): c for c in components}
        by_component = {c: {} for c in components}
        ignored = []
        for key in sorted(keys):
            if not key.startswith(_LM):
                ignored.append(key)
                continue
            prefix = next((p for p in owner if key.startswith(p)), None)
            if prefix is None:
                raise ValueError(f"key {key!r} matches no component of the pack")
            local = key[len(prefix):]
            if not local:
                raise ValueError(f"key {key!r} has no local name")
            by_component[owner[prefix]][local] = key
        for c in components:
            if not by_component[c]:
                raise ValueError(f"component {c!r} has no key in the pack")
        return cls(components, by_component, ignored)

    def keys_for(self, component):
        return dict(self._by_component[component])   # KeyError for an unknown component
```

`component_prefix` accepts only the canonical names of `component_names` (`layers.<i>` with an ASCII decimal index and no leading zero), so `component_prefix("layers.01")` raises `KeyError` exactly as `keys_for("layers.01")` does (OP-1). Keys are visited in sorted order, so the first bad key named in an error is always the same one. `keys_for` returns a copy, so a caller cannot change the index.

**Step 2. `air_llm/tests/test_bonsai_keymap.py`.** Imports: `re`, `pytest`, `from safetensors import safe_open`, `from airllm.bonsai_mlx.keymap import BonsaiKeyIndex, component_names, component_prefix` (top level, as in BMX-23's test), and `from .bonsai_fixtures import real_pack_dir`. Six tests, one per criterion, with the names of the unit:

- `test_component_names_and_prefixes`: `component_names(2) == ["embed", "layers.0", "layers.1", "norm", "lm_head"]`; `component_prefix` gives `language_model.model.embed_tokens.`, `language_model.model.layers.0.`, `language_model.model.norm.` and `language_model.lm_head.`.
- `test_names_are_kept`: a literal list for four layers, with at least one key per component. It contains `language_model.model.layers.0.linear_attn.in_proj_qkv.weight`, `…layers.0.mlp.up_proj.weight`, `…layers.0.input_layernorm.weight`, and `…layers.3.self_attn.q_proj.weight`, plus embed, norm and lm_head keys. Assert `keys_for("layers.0")["linear_attn.in_proj_qkv.weight"]` equals the full key; that `"mlp.up_proj.weight"` and `"input_layernorm.weight"` are local names of `layers.0` mapping to their full keys; and that `"self_attn.q_proj.weight"` is a local name of `layers.3` mapping to its full key (OP-5).
- `test_layer_1_does_not_take_layer_10`: `num_hidden_layers` 11. The list has embed, norm, lm_head, one `input_layernorm.weight` key for each layer 0 to 10, and `mlp.up_proj.weight` for layers 1 and 10. Assert `keys_for("layers.1")` equals exactly the two full keys of layer 1. An exact equality shows that no key of layer 10 is in it.
- `test_vision_keys_are_ignored`: a valid two-layer list plus `vision_tower.pos_embed.weight`. Assert the key is in `ignored` and in the value of no component (`all("vision_tower" not in k for c in index.components for k in index.keys_for(c).values())`).
- `test_errors`: three `pytest.raises(ValueError, match=re.escape(...))` blocks, each on a valid two-layer list changed in one way: (a) plus `language_model.mtp.x.weight`, matched on that key; (b) with `num_hidden_layers=2` and plus `language_model.model.layers.2.input_layernorm.weight`, matched on that key; (c) without any `language_model.lm_head.` key, matched on `lm_head`. The `match` argument is the planner's addition: it checks that the message names the key, as the module requires.
- `test_real_pack_header`: `pack = real_pack_dir()`; `pytest.skip` when it is `None`. Otherwise open `pack / "model.safetensors"` with `safe_open(..., framework="numpy")`, take `list(handle.keys())`, and build `BonsaiKeyIndex.from_keys(keys, 64)` (the pack's layer count, OP-6). Assert 67 components; `len(keys_for(f"layers.{i}")) == 32` for `i` in 0 to 63; 4 for `embed`; 4 for `lm_head`; 1 for `norm`; 333 ignored; 2390 keys in total (`len(keys)`, and the sum of the component counts plus `len(ignored)`).

Each test reads the header only and writes nothing.

**Step 3. Run the checks** (section 5). From `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`:
- `T tests/test_bonsai_keymap.py -rs`: `6 passed` and no skip line. The real-pack test must run, because the pack is present (C-9).
- `T tests`: the passed count is the baseline of step 0 plus 6, and nothing fails.
- `git status --short` shows exactly `?? air_llm/airllm/bonsai_mlx/keymap.py` and `?? air_llm/tests/test_bonsai_keymap.py`.

**Step 4. No-MLX check** (not a criterion; the implementer records the result). In a fresh interpreter, `python -I`, load `keymap.py` by path with `importlib.util.spec_from_file_location`, then print `sorted(k for k in sys.modules if k.split(".")[0] in ("mlx", "numpy", "safetensors", "airllm"))`. The expected output is `[]`. `keymap.py` imports only the standard library, so this holds by construction.

**Step 5. Negative control** (not a criterion). Copy the `air_llm` directory to a scratch directory under `/tmp`, not into the repository. In the copy, make `component_prefix` return `language_model.model.layers.<i>` without the trailing dot. Run `test_layer_1_does_not_take_layer_10` there. It must fail. Delete the scratch copy.

**Step 6. Commit.** On `unit/BMX-03`, commit the two files by path with `feat(BMX-03): component key map and key index`, as BMX-02 did. The implementer does not change the unit file or this plan.

## 5. One test for each acceptance criterion

The check command is `T` of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_keymap.py::test_component_names_and_prefixes` | `1 passed`; the five names for two layers; the four I1 prefixes with the trailing dot | new, step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_keymap.py::test_names_are_kept` | `1 passed`; the full key of `linear_attn.in_proj_qkv.weight` in `layers.0`; `mlp.up_proj.weight`, `input_layernorm.weight` (layer 0) and `self_attn.q_proj.weight` (layer 3) present unchanged as local names | new |
| AC3 | `linux-local` | `T tests/test_bonsai_keymap.py::test_layer_1_does_not_take_layer_10` | `1 passed`; `keys_for("layers.1")` has exactly the two keys of layer 1 | new |
| AC4 | `linux-local` | `T tests/test_bonsai_keymap.py::test_vision_keys_are_ignored` | `1 passed`; the vision key in `ignored` and in no component | new |
| AC5 | `linux-local` | `T tests/test_bonsai_keymap.py::test_errors` | `1 passed`; three `ValueError`s, each naming the offending key or component | new |
| AC6 | `linux-local (pack)` | `T tests/test_bonsai_keymap.py::test_real_pack_header` | `1 passed`, not skipped; 67 components; 32 per layer; 4, 4, 1; 333 ignored; 2390 keys | new |

Notes:
- Run the file with `-rs`, so that a skip prints its reason.
- AC1 to AC5 do not depend on the pack. AC6 needs the pack; on the planning host it runs (C-9).

## 6. Agreement with the downstream units and the shared files

**Shared file `air_llm/airllm/bonsai_mlx/__init__.py`.** BMX-23 (done) created it with the three keymap names (`__init__.py` lines 10 to 13). BMX-03 changes nothing in it, and BMX-03 is blocked by BMX-23, so the merge order is fixed. Either order is correct: the `keymap` names resolve as soon as `keymap.py` exists, and the file holds all three names from its first commit.

**`air_llm/tests/test_bonsai_package_init.py`.** BMX-03 does not change it. Its `EXPECTED["keymap"]` list is the three names of this plan (D1). BMX-24 appends one test to it after BMX-06. That test skips a submodule file that does not exist (C-11), so it is correct before and after BMX-03 in either order.

**No other file is shared.** The shared-file table of `units/README.md` has no row for `keymap.py` or `test_bonsai_keymap.py`, so no chain is needed.

**Downstream units** (none is changed by this plan):
- **BMX-04** (blocked by BMX-02 and BMX-03; direct). It calls `from_keys(keys, config.num_hidden_layers)`, reads `keys_for(component)` as a dict of local name to full key, and relies on `keys_for` raising `KeyError` for an unknown component (D10, OP-1). Its vision-decoy test works because the two tiny-pack decoys (`air_llm/tests/bonsai_fixtures.py` lines 88 and 89) go to `ignored`.
- **BMX-13** (transitive through BMX-04). `weights.index.components` has length 11 for the tiny pack (embed, 8 layers, norm, lm_head) and 67 for the real pack. Both follow from `component_names`.
- **BMX-14** (transitive). Its load order is `component_names` order. It calls `weights.load`, not the key map.
- **BMX-11** (transitive). The local names are the module attribute paths of I1. `load_weights(strict=True)` checks them. A key of an attention layer has `self_attn.*`, and a GDN layer has `linear_attn.*`, as the module expects (BMX-08 line 56, BMX-10 line 59).
- **Module paths.** BMX-05 and BMX-11 build packed modules by the I1 module path (`model.layers.<i>.<name>`, in `config.json` `modules`). A local name of this plan equals that path without the `model.` prefix and without the tensor suffix (`.weight`, `.scales`, `.biases`, `.signs`). BMX-03 computes no module path. This is the correspondence the units assume, and no code maps the two.
- **BMX-19** does not use this plan's names. It strips `language_model.` and loads the reference's own names (BMX-19 line 24).
- **BMX-24** (C-11): correct in either order (see above).
- **BMX-01** (parallel): `config.py` does not read keys. The real-pack test of BMX-03 does not import `config.py`, so neither unit depends on the other.
- **BMX-05, BMX-07, BMX-09, BMX-12, LMX-03, MTC-04** (parallel): none touches `keymap.py` or the test file.

## 7. Review parts

One part, because the plan is small.

- **Part 1 — key map and its tests.** Steps 0, 1, 2, 3, 4, 5 and 6 of section 4. Tests: AC1 `test_component_names_and_prefixes`, AC2 `test_names_are_kept`, AC3 `test_layer_1_does_not_take_layer_10`, AC4 `test_vision_keys_are_ignored`, AC5 `test_errors`, AC6 `test_real_pack_header`. The reviewer checks that `git status --short` lists only the two files of section 3, that AC1 to AC6 each map to one test that exists, that `keymap.py` imports only the standard library, and that the real-pack numbers in `test_real_pack_header` are the ones of C-8.

## 8. Open points

These are decided by the planner with the simplest option. No question is open for a person.

- **OP-1. Unknown component name.** `keys_for` and `component_prefix` raise `KeyError`, because BMX-04 states that rule for an unknown component. The loader then inherits it without its own check. The unit does not say which error `keys_for` raises.
- **OP-2. A key equal to its prefix.** Such a key has an empty local name. The plan raises `ValueError` for it. The unit does not cover this case, and no criterion tests it.
- **OP-3. Layer type is not checked here.** `from_keys` takes only `num_hidden_layers` (I4). A layer whose keys do not fit its type is caught by `strict=True` loading in BMX-11, which is the unit's own design.
- **OP-4. `num_hidden_layers` is not validated.** The plan does not check it; BMX-01 validates the config. With 0, the index holds `embed`, `norm` and `lm_head` only.
- **OP-5. The layer of `self_attn.q_proj.weight`.** The criterion asks for it among the names of a literal list. The plan uses layer 3, which is an attention layer, of a four-layer list, so the key sits where the pack puts it (C-8). The criterion's wording is unchanged.
- **OP-6. The real-pack layer count.** The real-pack test passes the literal 64 (the pack's `text_config.num_hidden_layers`, V15) instead of reading `config.json`. Reading it would need `config.py` (BMX-01), which runs in the same wave and is not a blocker. The count is still checked: 67 components and 2390 keys.
- **OP-7. Test import of `airllm`.** The test imports `airllm.bonsai_mlx.keymap` at top level, as BMX-23's test does. The MXP-01 rule (A-3) then ignores the file on macOS without MLX. That is accepted: the pure logic is still run on Linux here, and DAM-01 runs the suite on the Apple host.
- **OP-8. Duplicate keys.** `from_keys` does not check for duplicates. A safetensors header cannot hold two keys with the same name.
- **OP-9. Docs citation.** The F12 row (line 55) cites lines 16 to 49 of the persister, and B18 (line 219) cites 16 to 55. The function spans 16 to 55 (C-7). This is a docs wording point. It changes no unit and is not fixed here.
- **OP-10. Negative control.** Step 5 is manual and is not a criterion. It shows that the trailing-dot rule of D4 has a test that would catch its removal.

## 9. Summary of checked and assumed

Checked by reading or running: the unit file and its committed history (C-3); the module file I1 and I4 and the testing principles; the README's wave, shared-file, tag and traceability tables; `plans/DECISIONS.md` OP5 and the shared-file entry; the blockers (C-2); the parallel units and the units that name BMX-03 (C-4, C-5); the downstream units by grep and reading (C-6, C-11); the persister chain (C-7); the real pack's header counts and layer 0 names by a header-only read (C-8, C-9); the test infrastructure (C-10); the docs rows (C-12).

Assumed, not run: the `safe_open` key listing reads no tensor data (A-1); the relative import in the new test (A-2); the MXP-01 ignore rule matches the top-level import (A-3); the baseline count (A-4).
