---
id: BMX-04
title: "Component loader: one component at a time from model.safetensors in its stored dtypes"
unit: units/BMX-04-component-loader.md
module: bonsai-mlx
phase: phase:foundations
milestone: M2
based_on: f630999
status: planned
---

# BMX-04 — Plan: component loader

This plan implements `units/BMX-04-component-loader.md`. It creates exactly two files: `air_llm/airllm/bonsai_mlx/loader.py` (the `loader.py` part of interface I4) and `air_llm/tests/test_bonsai_loader.py` (eight test functions for the seven criteria; criterion 5 names two tests). It changes no other file and commits nothing. The planner ran no loader code. Its real-pack checks read the header, the sign ranges (11.6 MB) and three tensor ranges (about 14 MB) of the pack, never the whole weight file.

Five findings come first. None of them changes the unit text; section 8 says what the orchestrator may do with them.

1. **BMX-01 is not a blocker, but `open` takes its type.** `open(pack_dir, config)` takes a `BonsaiConfig` (I2, BMX-01). `config.py` does not exist yet (C-1), and `units/BMX-04-component-loader.md` lists only BMX-02 and BMX-03 in `blocked_by`. The plan gives `loader.py` no runtime import of `config.py`: the type is named only under `TYPE_CHECKING`, and the tests pass a stand-in that has `num_hidden_layers`. The plan is correct whether or not BMX-01 is later added as a blocker (OP-1).
2. **The unit's Why describes the wrong branch of the split.** The Why says the split loads the whole single weight file for every layer (`utils.py` lines 787 to 803), and docs row F13 says the same. In the code, lines 787 to 800 are the sharded branch. The pack has one `model.safetensors`, which takes the single-file branch, and that branch reads only each layer's keys (C-9). The decision does not change: the persister's float16 cast (N8, B9, F4) and OP5 still rule out the split. The sentence needs a correction by the orchestrator (OP-3). This plan changes neither the unit nor the docs.
3. **The signs rule is now checked on the whole pack.** The unit says the signs rule is "CHECKED on the real `gate_proj` (V14)". V14 reports timing and memory only. This planner read all 402 `signs` tensors of the pack: each is F32 and each value is exactly -1 or +1 (C-7).
4. **`_read_tensor` is an instance method.** BMX-13's criterion wraps `BonsaiWeights._read_tensor` on the class (`units/BMX-13-model-class-constructor.md` line 44). So the method takes `(self, handle, full_key)`, not a module-level function.
5. **Criterion 5 names two tests.** `test_bad_signs_raise` and `test_bad_dtype_raises` are both kept, as written. No seventh test is added (D14 of `plans/BMX-03.md` is the same rule).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | `BonsaiWeights` with the classmethod `open(pack_dir, config)`, the attributes `index` (a `BonsaiKeyIndex`) and `path` (`<pack_dir>/model.safetensors`), the method `load(component)`, and the private instance method `_read_tensor(self, handle, full_key)`. | `modules/bonsai-mlx.md` I4 (lines 190 to 197); unit **Scope**; `units/BMX-13-model-class-constructor.md` line 44 (finding 4) | Unit text; method form is the plan's |
| D2 | `open` raises `FileNotFoundError` when `<pack_dir>/model.safetensors` is not a file. It lists the keys with `safe_open(path, framework="numpy")`, builds `BonsaiKeyIndex.from_keys(keys, config.num_hidden_layers)`, and calls no `_read_tensor`. | Unit **Scope** | Unit text |
| D3 | `load(component)` takes `full_keys = self.index.keys_for(component)`. An unknown component raises the `KeyError` of `keys_for`, and `load` adds no check of its own. Then, in one `with safe_open(path, framework="mlx")` block, it calls `_read_tensor` for each key and `mx.eval` on all the arrays; the file is opened and closed per call. | Unit **Scope** and **Decisions**; `modules/bonsai-mlx.md` I4; C-4 (`keys_for` raises `KeyError`) | Unit text |
| D4 | No array is cast. U32 stays U32, F16 stays F16, F32 stays F32. | `modules/bonsai-mlx.md` "Stored dtypes are kept"; N8, B9, N6 (`docs/apple-silicon-limitations.md` lines 179, 227, 230); C-6, C-8 | CHECKED |
| D5 | After the file is closed, `load` runs three checks. Each raises `ValueError` naming the **full** key (with its `language_model.` prefix): (a) a local name equal to `signs` or ending in `.signs` must hold only -1 and +1, tested with `mx.all((a == 1) \| (a == -1)).item()`; (b) a local name `weight` or `*.weight` whose sibling `scales` is in the same result must have dtype `uint32`; (c) a local name `scales`, `biases` or ending in `.scales` or `.biases` must have dtype `float16`. | Unit **Scope** and **Decisions** (bullet 3); `mlx-vlm` `prism_hadamard_qwen35.py` lines 124 to 134 (the reference sign check, read, C-9); V8 (`load_weights(strict=True)` does not check dtypes) | Unit text; the sign expression is the reference's |
| D6 | Dtype comparisons use `mx.uint32`, `mx.float16`, `mx.float32`. | V7 (`safe_open(framework="mlx")` keeps the stored dtype); C-8 | CHECKED |
| D7 | `loader.py` imports `mlx.core` and `safetensors` at module level, and `BonsaiKeyIndex` from `airllm.bonsai_mlx.keymap`. `BonsaiConfig` is named only in an annotation under `if TYPE_CHECKING:`, with `from __future__ import annotations`. No runtime import of `config.py`. | `modules/bonsai-mlx.md` "Package layout" (line 73: only `config.py`, `keymap.py` and `source.py` must not import `mlx`); finding 1 | Planner choice (OP-1) |
| D8 | Errors are plain `ValueError` and `FileNotFoundError`, each naming the file or the key. | `modules/bonsai-mlx.md` "Errors" bullet (line 305) | Module text |
| D9 | One test file, `air_llm/tests/test_bonsai_loader.py`, with a top-level `from airllm.bonsai_mlx.loader import BonsaiWeights`. So `conftest.py` ignores the file on macOS without MLX, as the module requires (C-11). It imports `real_pack_dir` with `from .bonsai_fixtures import real_pack_dir`. No write into the repository: a rewritten pack goes to `tmp_path` and holds only `model.safetensors`. | `modules/bonsai-mlx.md` "Testing principles" (lines 309 to 314); `air_llm/tests/conftest.py` lines 16 to 32; I3 (`tiny_pack_dir` is read-only) | Module text |
| D10 | Stand-in config for the tiny-pack and missing-file tests: `types.SimpleNamespace(num_hidden_layers=n)`. Real-pack layer count: `json.loads(config.json)["text_config"]["num_hidden_layers"]`, which is 64 (C-6). | Finding 1; OP-1, OP-2 | Planner choice |
| D11 | The real-pack test calls `real_pack_dir()` and calls `pytest.skip` with a reason when it returns `None`. | `modules/bonsai-mlx.md` "Testing principles"; I3 (`real_pack_dir`) | Module text |
| D12 | Tags: six criteria `linux-local`, one `linux-local (pack)` (criterion 7). | `units/README.md` tag table (lines 74 to 80); the unit's criteria | Unit text |
| D13 | Error and count assertions use the tiny pack's own numbers: 11 components, 265 tensors under `language_model.`, 2 vision decoys (C-5). | C-5 | Derived |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Repository state.** At planning, `HEAD` was `f630999`; at revision it is `70a089c` (`docs(BMX-04): draft plan`), after BMX-05 merged (`feebf89`, status done in `84cdbc1`). `air_llm/airllm/bonsai_mlx/` holds `__init__.py` (BMX-23), `keymap.py` (BMX-03) and `hadamard.py` (BMX-05); none of them is changed by this plan. There is no `config.py`, so BMX-01 is not merged. `loader.py`, `test_bonsai_loader.py` do not exist.
- **C-2 Blockers.** `blocked_by` is `[BMX-02, BMX-03]`. BMX-02 is done (`b98d9f9` `status: done`, implemented in `53a633c`). BMX-03 is done (`f71a5af`, implemented in `20b14ef`). BMX-01 is not in `blocked_by`, and its own `unblocks` (`units/BMX-01-config-reader.md`) does not list BMX-04. BMX-13 is blocked by both BMX-01 and BMX-04 (finding 1).
- **C-3 Package file.** `air_llm/airllm/bonsai_mlx/__init__.py` lines 14 to 15 map `BonsaiWeights` to `loader`. BMX-23 owns the file, and BMX-04 adds nothing to it.
- **C-4 Merged key map.** `keymap.py` has `from_keys(keys, num_hidden_layers)`, the attributes `components` (in `component_names` order) and `ignored` (sorted), and `keys_for(component)`, which returns `dict(self._by_component[component])`. For an unknown component that raises `KeyError`, as BMX-03 OP-1 records.
- **C-5 Tiny pack** (`air_llm/tests/bonsai_fixtures.py`, read in full). Eight layers. GDN layers are those with `(i + 1) % 4 != 0`: layers 0, 1, 2, 4, 5 and 6. Attention layers are 3 and 7 (lines 61 to 79). Each layer has 32 local keys, GDN or attention. Embedding (4 packed keys), `lm_head` (4 packed keys) and `norm` (1 key) make 265 keys under `language_model.`. Two vision decoys (lines 88 and 89) make 267 keys in all. Eleven components. Packed `weight` is uint32 (line 48); `scales` and `biases` are float16 (lines 49 and 50); `signs` are float32 drawn from -1 and +1 (lines 51 and 99 to 100); every dense tensor is float32 (line 55). The metadata is `{"format": "mlx"}` (line 121). The session fixture `tiny_pack_dir` (`conftest.py` lines 38 to 42) is built with seed 0.
- **C-6 Real-pack header** (read with `python3 -I`, `struct` and `json`, no tensor read). File size 8,595,477,990 bytes; header 303,102 bytes; 2390 tensors. Dtypes: F16 1137, F32 851, U32 402. No BF16, so the NumPy framework can list every key. Prefixes: `language_model.` 2057, `vision_tower.` 333, no other. Every `.scales` and `.biases` is F16, and every `.scales` has a `.weight` of dtype U32: 0 violations over 402 packed modules. Layer 0 has 32 keys totalling **109,990,784 bytes**. Shapes: `linear_attn.in_proj_qkv.weight` U32 `(10240, 320)`; `linear_attn.conv1d.weight` F32 `(10240, 4, 1)`; `linear_attn.A_log` F32 `(48,)`; `mlp.down_proj.signs` F32 `(17408,)`. `config.json`: `text_config.num_hidden_layers` is 64, and `modules` has 402 entries.
- **C-7 Signs of the real pack.** All 402 `.signs` tensors are F32. All 2,910,208 values, read from 11,640,832 bytes of ranges, are exactly -1.0 or +1.0. The unit's "CHECKED on the real `gate_proj` (V14)" is therefore true for the whole pack, and V14 itself does not state it.
- **C-8 MLX probe** in the planning venv `~/.venvs/airllm-bonsai` (mlx 0.32.5, safetensors 0.8.0, the versions of `units/README.md`). `safe_open(<real pack>, framework="mlx")` returns F32 `(5120,)` for `layers.0` `mlp.gate_proj.signs` (all values ±1: True), F16 `(10240, 40)` for `linear_attn.in_proj_qkv.scales`, and U32 `(10240, 320)` for `linear_attn.in_proj_qkv.weight`. The arrays have `.nbytes`, and `np.array` of each keeps the dtype. Three tensor ranges were read (20 KB, 0.8 MB and 13 MB). This confirms the dtype claims of V7 and V14 for the real pack.
- **C-9 Reference, persister and split** (read). `air_llm/airllm/persist/mlx_model_persister.py` line 79 is `weights = {k: v.to(torch.float16).numpy() ...}`, the cast (N8, B9, F4). `mlx-vlm` `prism_hadamard_qwen35.py` lines 124 to 134 (`sanitize`) raise `ValueError("Hadamard signs must contain only -1 and +1")` when a sign is not ±1, tested with `mx.all((signs == 1) | (signs == -1))`. In `air_llm/airllm/utils.py`: line 612 is `elif os.path.exists(checkpoint_path / 'model.safetensors')`, and line 617 maps every key to `model.safetensors`. Line 770 is `if len(shards) > 0:`, the sharded branch, which calls `load_file(to_load, device='cpu')` at line 796 for each layer. Line 802 is the `else:` of the single-file branch. That branch takes `wanted`, the keys of the layer (line 819), and for safetensors calls `load_single_file_tensors` (defined at line 454, called at line 820), which opens the file and reads only the listed keys. The pack takes the single-file branch, so the claim that the split reads the whole file for each layer is not what the code does for this layout (finding 2).
- **C-10 Downstream text** (read). BMX-11 line 39: `layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)`, and the criterion asserts `mlp.gate_proj.weight` is `mx.uint32`. BMX-13 line 24: `BonsaiWeights.open(self.model_local_path, self.config)`; line 43: 11 components on the tiny pack; line 44: wraps `BonsaiWeights._read_tensor`, 0 reads in construction; line 50: 67 components on the real pack. BMX-14 lines 23 and 24: `self.weights.load("embed")`, `self.weights.load(f"layers.{i}")`, both with `strict=True`; line 47 wraps `self.weights.load` and expects one call per component in the order `embed`, `layers.0` … `layers.7`, `norm`, `lm_head`. BMX-18 line 39 names `tests/test_bonsai_loader.py` in its closure.
- **C-11 Test infrastructure** (read). `conftest.py` `modules_to_ignore` (lines 20 to 29) ignores every `test_*.py` whose text has a top-level `airllm` import when the platform is darwin and MLX is absent. The new file is ignored there. `real_pack_dir()` (`bonsai_fixtures.py` lines 208 to 211) reads `BONSAI_PACK_DIR`, else `<repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`. That directory exists on this host, so the real-pack test runs and does not skip.
- **C-12 Other units and plans.** The file table of `units/README.md` has no row for `loader.py` or `test_bonsai_loader.py`. The BMX-05 plan (done) changed only `hadamard.py` and `test_bonsai_hadamard.py` (its section 3). No other plan in `plans/` is draft or planned. A grep of `units/`, `modules/` and `plans/` finds no other unit or plan that changes these two files.
- **C-13 BMX-04 history.** `a2a4339` (Navigator decisions) changed only `parallel_with`. The unit file has no revision note. `parallel_with` (BMX-06, BMX-08, BMX-10, LMX-04) is wave 3 of `units/README.md` line 150. None of those units changes a file of BMX-04.
- **C-14 Reviser probe** (venv mlx 0.32.5, safetensors 0.8.0; scratch directory under `/tmp`, deleted). The tiny pack built with seed 0 has 267 keys and metadata `{'format': 'mlx'}`. `safe_open(framework="mlx")` returns `mx.uint32` for `layers.0.linear_attn.in_proj_qkv.weight` (and `np.array` of it is `uint32`) and `mx.float32` ±1 for `layers.0.mlp.down_proj.signs`. A `load_file`/`save_file` copy with `gate_proj.weight` stored as float16 reads back as `mx.float16`. The real-pack header gives 2390 tensors, 32 keys and 109,990,784 bytes for layer 0, and the four dtype and shape pairs of AC7; `config.json` gives 64 layers. This confirms C-5, C-6 and C-8. `utils.py` line numbers of C-9 were re-read after LMX-07 merged (one correction: `wanted` is at line 819).

### 2.2 Assumed (not run by the planner)

- **A-1 (unit A4).** `get_tensor` reads only that tensor's bytes, so the peak memory of `load(component)` is close to the component size. Not measured here; DAM-03 measures it.
- **A-2.** Arrays returned after `mx.eval` and after the file is closed no longer depend on the file. AC1 compares their bytes after `load` returns, so it tests this on the tiny pack.
- **A-3.** `monkeypatch.setattr(BonsaiWeights, "_read_tensor", wrapper)` replaces the method for every instance. This is standard pytest behaviour.
- **A-4.** The assertions of the tests do not depend on the seed: they check dtypes, shapes, key counts and ±1 values. BMX-14 may change the seed of `conftest.py` (`units/README.md` shared-file table) without affecting them.
- **A-5.** The real-pack test (AC7) passes. The planner inferred it from C-6, C-7 and C-8 but did not run `load("layers.0")`.
- **A-6.** The baseline pass count of `T tests`. The implementer records it in step 0.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/loader.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_loader.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23), `keymap.py` (BMX-03), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `air_llm/tests/test_bonsai_package_init.py` (BMX-24 later), `air_llm/tests/test_bonsai_keymap.py`, `air_llm/airllm/persist/mlx_model_persister.py`, `air_llm/airllm/utils.py`, every unit, module and doc file. `plans/BMX-04.md` is the planner's output and is committed by the orchestrator.

## 4. Procedure

The implementer works in the worktree of `unit/BMX-04`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`.

**Step 0. Baseline.** From `air_llm/`, run `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests`. Record passed, failed and skipped counts.

**Step 1. `air_llm/airllm/bonsai_mlx/loader.py`.** Imports: `from __future__ import annotations`, `pathlib.Path`, `typing.TYPE_CHECKING`, `mlx.core as mx`, `from safetensors import safe_open`, `from airllm.bonsai_mlx.keymap import BonsaiKeyIndex`, and under `if TYPE_CHECKING:` the `BonsaiConfig` import. The module defines `_check_arrays(arrays, full_keys)` and `class BonsaiWeights`.

```python
def _check_arrays(arrays, full_keys):           # arrays are evaluated; no file is open here
    for local, a in arrays.items():
        full = full_keys[local]
        if local == "signs" or local.endswith(".signs"):
            if not mx.all((a == 1) | (a == -1)).item():
                raise ValueError(f"{full}: Hadamard signs must contain only -1 and +1")
        elif local in ("scales", "biases") or local.endswith((".scales", ".biases")):
            if a.dtype != mx.float16:
                raise ValueError(f"{full}: scales and biases must be float16, found {a.dtype}")
        elif local == "weight" or local.endswith(".weight"):
            if local[: -len("weight")] + "scales" in arrays and a.dtype != mx.uint32:
                raise ValueError(f"{full}: a packed weight must be uint32, found {a.dtype}")


class BonsaiWeights:
    def __init__(self, path, index):
        self.path = path
        self.index = index

    @classmethod
    def open(cls, pack_dir, config):           # config: BonsaiConfig, only .num_hidden_layers is read
        path = Path(pack_dir) / "model.safetensors"
        if not path.is_file():
            raise FileNotFoundError(f"no model.safetensors in {pack_dir}")
        with safe_open(str(path), framework="numpy") as handle:
            keys = list(handle.keys())           # the header only; no tensor is read
        return cls(path, BonsaiKeyIndex.from_keys(keys, config.num_hidden_layers))

    def _read_tensor(self, handle, full_key):  # the single read point, so that tests can count reads
        return handle.get_tensor(full_key)

    def load(self, component):
        full_keys = self.index.keys_for(component)  # KeyError for an unknown component
        arrays = {}
        with safe_open(str(self.path), framework="mlx") as handle:
            for local, full in full_keys.items():
                arrays[local] = self._read_tensor(handle, full)
            mx.eval(*arrays.values())           # materialised before the file is closed
        _check_arrays(arrays, full_keys)
        return arrays
```

No cache, no cast, no module-level state.

**Step 2. `air_llm/tests/test_bonsai_loader.py`.** Imports: `json`, `re`, `types.SimpleNamespace`, `numpy as np`, `pytest`, `mlx.core as mx`, `from safetensors import safe_open`, `from safetensors.numpy import load_file, save_file`, `from airllm.bonsai_mlx.loader import BonsaiWeights` (top level, D9), and `from .bonsai_fixtures import real_pack_dir`. A helper `_cfg(n)` returns `SimpleNamespace(num_hidden_layers=n)`. Eight test functions, in this order:

- `test_every_tensor_is_bitwise_equal(tiny_pack_dir)`: `w = BonsaiWeights.open(tiny_pack_dir, _cfg(8))`. Open `w.path` with `safe_open(..., framework="numpy")` as `ref`. For each `c` in `w.index.components`: `got = w.load(c)`; assert `set(got) == set(w.index.keys_for(c))`; for each `local, full` of `keys_for(c)`: `want = ref.get_tensor(full)`, `a = np.array(got[local])`, and assert equal dtype, equal shape and `a.tobytes() == want.tobytes()`, with the full key in the message. 265 tensors are compared.
- `test_stored_dtypes(tiny_pack_dir)`: `arr = BonsaiWeights.open(...).load("layers.0")`. `linear_attn.in_proj_qkv.weight` is `mx.uint32`; `linear_attn.in_proj_qkv.scales` and `.biases` are `mx.float16`; `linear_attn.in_proj_qkv.signs`, `linear_attn.A_log`, `linear_attn.conv1d.weight` and `input_layernorm.weight` are `mx.float32`.
- `test_reads_only_the_component(tiny_pack_dir, monkeypatch)`: wrap `BonsaiWeights._read_tensor` with `def counting(self, handle, full_key)` that appends `full_key` to a list and calls the original. After `open`, the list is empty. After `load("layers.3")`, the list has 32 entries and equals, as a sorted list, the values of `keys_for("layers.3")`; `len(out) == 32`.
- `test_vision_decoys_are_never_loaded(tiny_pack_dir, monkeypatch)`: the same recorder. Load every component. No recorded full key and no returned local name contains `vision_tower`. Sanity check: both decoys are in `w.index.ignored`.
- `test_bad_signs_raise(tiny_pack_dir, tmp_path)`: `arrays = load_file(tiny_pack_dir / "model.safetensors")`, and the metadata from `safe_open(..., framework="numpy").metadata()`. Copy `arrays["language_model.model.layers.0.mlp.down_proj.signs"]` and set its element 0 to `0.5`. `save_file` the dict with the metadata to `tmp_path / "bad_signs" / "model.safetensors"`. `BonsaiWeights.open(that dir, _cfg(8))`, then `pytest.raises(ValueError, match=re.escape(key))` around `load("layers.0")`.
- `test_bad_dtype_raises(tiny_pack_dir, tmp_path)`: the same, but the tensor `language_model.model.layers.0.mlp.gate_proj.weight` is replaced by `np.zeros(shape, dtype=np.float16)` with its shape (not by `.astype(np.float16)`, which overflows the uint32 codes to `inf` and prints a NumPy `RuntimeWarning`; reviser's probe). The error must name that key.
- `test_missing_file(tmp_path)`: `pytest.raises(FileNotFoundError, match="model.safetensors")` around `BonsaiWeights.open(tmp_path, _cfg(8))`.
- `test_real_pack_layer0()`: `pack = real_pack_dir()`; `pytest.skip("real pack absent")` when it is `None`. Read `layers = json.loads((pack / "config.json").read_text())["text_config"]["num_hidden_layers"]` and assert it is 64. `w = BonsaiWeights.open(pack, _cfg(layers))`, `arr = w.load("layers.0")`. Assert `len(arr) == 32`; `sum(a.nbytes for a in arr.values()) == 109_990_784`; `linear_attn.in_proj_qkv.weight` is `mx.uint32` with shape `(10240, 320)`; `linear_attn.conv1d.weight` is `mx.float32` with shape `(10240, 4, 1)`; `linear_attn.A_log` is `mx.float32` with shape `(48,)`; `mlp.down_proj.signs` is `mx.float32` with shape `(17408,)`.

Each test writes nothing into the repository and uses no network.

**Step 3. Run the checks** (section 5). From `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`:
- `T tests/test_bonsai_loader.py -rs`: `8 passed` and no skip line. The real-pack test runs, because the pack is present (C-11).
- `T tests`: the passed count is the step-0 count plus 8, and nothing fails.

**Step 4. Tree check.** `git status --short` shows, for this unit, exactly `?? air_llm/airllm/bonsai_mlx/loader.py` and `?? air_llm/tests/test_bonsai_loader.py`. Other agents' files may appear and are not touched.

**Step 5. Negative controls** (not criteria; the implementer records the result). In a scratch copy of `air_llm/` under `/tmp`, never in the repository: (a) delete the signs branch of `_check_arrays`; `test_bad_signs_raise` must fail. (b) Make `load` read every component's keys (for example, call `_read_tensor` over `keys_for(c)` for all `c` before returning); `test_reads_only_the_component` must fail. Delete the copy.

**Step 6. Commit.** The orchestrator commits the two files by path, as in `plans/BMX-03.md` step 6, with the message `feat(BMX-04): component loader, stored dtypes`. The implementer does not change the unit file or this plan.

## 5. One test for each acceptance criterion

The check command is `T` of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_loader.py::test_every_tensor_is_bitwise_equal` | `1 passed`; 11 components; 265 tensors equal in dtype, shape and bytes | new, step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_loader.py::test_stored_dtypes` | `1 passed`; the seven dtypes of layer 0 | new |
| AC3 | `linux-local` | `T tests/test_bonsai_loader.py::test_reads_only_the_component` | `1 passed`; 0 reads in `open`; 32 reads in `load("layers.3")`, the 32 keys of `keys_for("layers.3")` | new |
| AC4 | `linux-local` | `T tests/test_bonsai_loader.py::test_vision_decoys_are_never_loaded` | `1 passed`; the 2 decoys in `ignored`; no read or local name contains `vision_tower` | new |
| AC5 | `linux-local` | `T tests/test_bonsai_loader.py::test_bad_signs_raise` and `::test_bad_dtype_raises` | `2 passed`; each raises `ValueError` naming its key | new; both names of the criterion (OP-4) |
| AC6 | `linux-local` | `T tests/test_bonsai_loader.py::test_missing_file` | `1 passed`; `FileNotFoundError` | new |
| AC7 | `linux-local (pack)` | `T tests/test_bonsai_loader.py::test_real_pack_layer0` | `1 passed`, not skipped; 32 arrays; 109,990,784 bytes; the four dtype and shape pairs | new |

Notes:
- Run the file with `-rs`, so that a skip prints its reason.
- AC1 to AC6 do not depend on the pack. AC7 needs it; on this host it runs (C-6, C-11).

## 6. Agreement with the downstream units and the shared files

**Files this unit creates.** `loader.py` and `test_bonsai_loader.py` are changed by BMX-04 alone (C-12). No other unit changes them, so no merge order between units arises for them.

**Shared files this unit reads or depends on.** For each, the unit's change and the order that keeps both correct:
- `air_llm/airllm/bonsai_mlx/__init__.py`: BMX-23 (done) owns it and already maps `BonsaiWeights` to `loader` (C-3). BMX-04 changes nothing in it. Either order is correct: before BMX-04 the name is not yet importable, and nothing in the package imports it eagerly.
- `air_llm/tests/test_bonsai_package_init.py`: BMX-24 (not started) appends one test that skips a submodule file that does not exist. Before BMX-04 merges, the `loader` line is skipped; after it, `BonsaiWeights` resolves. Either order is correct.
- `air_llm/tests/conftest.py`: BMX-14 may change the seed (`units/README.md` shared-file table). The assertions of BMX-04 do not depend on the seed (A-4), so either order is correct.
- `air_llm/tests/bonsai_fixtures.py`: no unit changes it after BMX-02 (no row in the README table). BMX-04 only reads it.
- `keymap.py`: merged in BMX-03; BMX-04 only imports it.

**Downstream units.**
- **BMX-11** (blocked by BMX-04): `load_weights(list(weights.load(f"layers.{i}").items()), strict=True)`. The loader returns dotted local names (I1), which are the module attribute paths. `strict=True` does not check dtypes (V8), so the checks of D5 and the stored dtypes of D4 are the guard. Matches.
- **BMX-13** (blocked by BMX-01 and BMX-04): `BonsaiWeights.open(path, config)` with the same signature (D1, D2). `weights.index.components` has 11 entries on the tiny pack and 67 on the real pack, both from `component_names`. `open` calls no `_read_tensor`, so its counter reads 0. Matches.
- **BMX-14** (through BMX-13): the calls `load("embed")`, `load("layers.i")`, `load("norm")` and `load("lm_head")` come in `component_names` order, and each call opens the file once. The loader keeps no cache, as OP4 requires. Matches.
- **BMX-05** (done, `feebf89`; `plans/BMX-05.md` status done): its note expects the loader to return arrays in their stored dtypes (uint32, float16, float32), which D4 gives. Matches.
- **BMX-06, BMX-08, BMX-10, LMX-04** (parallel): none of them uses the loader or changes its files. Matches.
- **BMX-18** (demo closure): names `tests/test_bonsai_loader.py` (line 39). The file exists after this unit. Matches.
- **BMX-19, BMX-20, BMX-21**: no use of the loader (BMX-19 strips `language_model.` and loads the reference's names; BMX-20 uses mlx-vlm). Matches.
- **BMX-01**: BMX-04 has no runtime import of `config.py` (D7), so there is no cycle, whichever order is used (finding 1).

## 7. Review parts

One part: the plan is small (two new files, one module).

- **Part 1. The loader and its tests.** Steps 0 to 6. Tests: AC1 `test_every_tensor_is_bitwise_equal`, AC2 `test_stored_dtypes`, AC3 `test_reads_only_the_component`, AC4 `test_vision_decoys_are_never_loaded`, AC5 `test_bad_signs_raise` and `test_bad_dtype_raises`, AC6 `test_missing_file`, AC7 `test_real_pack_layer0`. The reviewer checks that the implementer's changes are only the two files of section 3; that each of AC1 to AC7 maps to a test that exists and passes with `-rs` showing no skip; that the real-pack numbers of `test_real_pack_layer0` are those of C-6; that `_check_arrays` runs after the file is closed and before the return; that `_read_tensor` is an instance method and the only call of `get_tensor`; that nothing is cast; and that `loader.py` has no runtime import of `config.py`.

## 8. Open points

These are decided by the planner with the simplest option. No question is open for a person.

- **OP-1. BMX-01 is not a blocker.** The unit's `blocked_by` lists BMX-02 and BMX-03 only, while `open` takes a `BonsaiConfig` (I2). The plan has no runtime import of `config.py` (D7) and uses a stand-in in the tests (D10). Nothing in the plan changes if the orchestrator adds BMX-01 to `blocked_by`, or leaves it out. The orchestrator decides.
- **OP-2. Real-pack layer count.** It comes from `config.json` through `json` (64), not from BMX-01's reader, for the same reason as OP-1.
- **OP-3. The Why and F13 describe the sharded branch.** Finding 2 and C-9. This plan changes neither the unit nor `docs/apple-silicon-limitations.md` line 56. Suggested for the orchestrator: correct the Why sentence of `units/BMX-04-component-loader.md` and the F13 row, to say that the sharded branch loads the whole shard for each layer. The reasons that keep the split out of the Bonsai path are the float16 cast (persister line 79, N8, B9, F4) and OP5. The unit's decision and its files do not change.
- **OP-4. Criterion 5 has two tests.** Both names are kept, and no seventh test is added.
- **OP-5. Checks after the file is closed.** The arrays are already evaluated, so the checks read no file. An error raises before any array is returned, so no partial result is given to the caller.
- **OP-6. Full key in the messages.** A message names the full key, with its `language_model.` prefix, because the tests match the key and the unit asks for the key. The local name would be ambiguous across components.
- **OP-7. The packed-`weight` rule.** A `weight` is packed when its sibling `scales` is in the same component. Every packed weight of the real pack has `scales` (C-6), so the rule has no false positive there.
- **OP-8. Per-component signs check.** The reference checks every sign in `sanitize` (C-9). The loader checks the signs of the component it loads, which applies the same rule to smaller units. A bad value is reported when its component is loaded.
- **OP-9. Cost of the rewrite tests.** The tiny pack is about 80 MB, and its two embedding tensors are 31.8 MB each. Two tests write a copy to `tmp_path`. Accepted.
- **OP-10. Error type of an unknown component.** `keys_for` raises `KeyError` (BMX-03 OP-1), and `load` inherits it without a check of its own, as D3 says.

## 9. Summary of checked and assumed

Checked by reading or by probes: the unit and its history (C-13); the module file I1, I2, I4 and the testing principles; the README tables; `plans/DECISIONS.md` (OP5, and the shared-file entry for `bonsai_mlx/__init__.py`); the merged `keymap.py` and `__init__.py` (C-3, C-4); the tiny-pack spec (C-5); the real-pack header, the packed-dtype rule, layer 0 and the config (C-6); all 402 sign tensors of the real pack (C-7); mlx 0.32.5 and safetensors 0.8.0 on three real-pack tensor ranges (C-8); the persister cast, the reference sign check and the split branches (C-9); the downstream units (C-10); the test infrastructure (C-11); the other units and plans that name the same files (C-12).

Assumed, not run: the read cost of `get_tensor` and the peak memory (A-1, DAM-03); the snapshot semantics of `mx.eval` (A-2); the monkeypatch hook (A-3); seed independence (A-4); AC7 as a run (A-5); the baseline count (A-6).
