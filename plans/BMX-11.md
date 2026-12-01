---
id: BMX-11
unit: units/BMX-11-decoder-layer-and-cache.md
module: bonsai-mlx
phase: phase:layers
milestone: M3
based_on: 0c849e8
status: planned
---

# BMX-11 — Plan: Decoder layer and cache

This plan implements `units/BMX-11-decoder-layer-and-cache.md`. It creates exactly three new files: `air_llm/airllm/bonsai_mlx/block.py` (`BonsaiMLP`, `BonsaiDecoderLayer`), `air_llm/airllm/bonsai_mlx/cache.py` (`BonsaiCache`, `make_cache`) and `air_llm/tests/test_bonsai_block.py` (seven criteria, eight pytest items: six tiny-pack tests and the real-pack test in two cases). No other file changes. `air_llm/airllm/bonsai_mlx/__init__.py` already maps all four names to `block` and `cache` (BMX-23), so no export is added.

Eight findings come first. Section 8 settles the open points. None of them changes the unit text.

1. **The fixture is allowed here, unlike in BMX-10.** BMX-11 is blocked by BMX-04, which is blocked by BMX-02. So `tiny_pack_dir` and `bonsai_fixtures.py` are in the blocker closure, and the tests use the fixture (read-only), as the unit says. BMX-10 had to inline its config because BMX-02 was not in its closure (`plans/BMX-10.md`, section 2.1, C-2).
2. **The MLP criterion is ambiguous.** "Re-computes `down(silu(gate) * up)` in NumPy from the three module outputs" can mean a NumPy `down`, which would need the Hadamard rotation and the dequantized weights. The plan takes the simpler reading: NumPy computes `silu(gate) * up` from the outputs of `gate_proj` and `up_proj`, and the `down_proj` module applies to that product (OP-2). The packed linear itself is BMX-05's test.
3. **The tiny-pack tests feed float16, as the embedding does.** BMX-14 gives the first layer a float16 embedding. The layer output is float32 after the first residual add, because the norm weights are float32 (V4). The plan asserts that dtype (OP-1). No cast is added (module "Stored dtypes are kept").
4. **`_inv_freq` of the attention layer is not a parameter.** MLX drops names that start with `_` from `parameters()` (`mlx/nn/layers/base.py` line 237, C-10). So the strict load of the attention layer sees exactly its 32 keys. The probe confirms this (P-1).
5. **The real-pack layers match the header before any load.** Layers 0 and 3 of the real pack have 32 keys each. Their names, shapes and dtypes equal those of the built modules. This was checked from the header only, with no tensor read (P-2). The one real load is still AC7, run by the implementer. The forward at pack sizes is not yet run (A-1).
6. **Both negative controls fail as they should.** Swapping the activation to `silu(up) * gate` fails the MLP test with error 0.72. A decode call with `offset=0` instead of `5` fails the prefill-plus-decode test on layer 3 (P-3). So the tests are not vacuous.
7. **The unit file has no revision note.** Its only history is two `parallel_with` edits: a2a4339 (LMX-04 to LMX-05) and cd47bf9 (BMX-24 added). Both agree with the wave table and with the symmetric entries of BMX-13, BMX-24 and LMX-05 (C-1, C-4).
8. **HEAD moved during planning and before the revision.** It went from `f65c7c4` to `960f022` (the BMX-13 plan revised to `status: planned`), then to `0c849e8` (BMX-13 implemented in 9973517 and marked done; its unit file changed only checkboxes). Those commits add `source.py`, `model.py` and `test_bonsai_model_init.py` and touch none of this unit's files; `model.py` imports neither `block` nor `cache` (C-14). This plan is based on `0c849e8`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Names: `block.py` has `BonsaiMLP(config, layer_idx)` and `BonsaiDecoderLayer(config, layer_idx)`. `cache.py` has `BonsaiCache` (a dataclass with `layers` and `offset: int = 0`) and `make_cache(config)`. All four are module-level. | I6 (module lines 221 to 254); module "Package layout" rows `block.py` and `cache.py`; unit Scope; `__init__.py` lines 35 to 39; BMX-24 test (C-7) | CHECKED (C-3, C-7) |
| D2 | Dispatch: `self.is_linear = config.is_linear_layer(layer_idx)`. A GDN layer gets `linear_attn` and no `self_attn`; a full-attention layer gets `self_attn` and no `linear_attn`. | I2 (`is_linear_layer`, `config.py` lines 155 to 156); I6; reference `language.py` lines 1254 to 1262; unit Decisions bullet 1 | CHECKED (C-5, C-8, P-1) |
| D3 | Attribute names are the I1 local names: `input_layernorm`, `post_attention_layernorm`, `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`, and `linear_attn` or `self_attn`. So `load_weights(strict=True)` accepts exactly the 32 keys of the layer type. | I1 table (32 keys per layer type); V8; unit Decisions bullet 3 | CHECKED (P-1 for all eight layers of the tiny pack; P-2 for the real pack) |
| D4 | Norms: `nn.RMSNorm(hidden_size, eps=rms_norm_eps)` with the stored weight. No `+1` offset. | Unit Decisions bullet 4; I6; B8 (`docs/apple-silicon-limitations.md` line 233); module "No norm offset" | CHECKED (C-11, P-2) |
| D5 | MLP: `down_proj(nn.silu(gate_proj(x)) * up_proj(x))`. Each projection is built by `make_linear(config.packed_blocks, "model.layers.<i>.mlp.<name>", ...)`. No `mx.compile`. | Unit Decisions bullet 2; `language.py` lines 1097 to 1105; `activations.py` lines 6 to 8 (the decorator is line 6, the body line 8); OP3 | CHECKED (C-5, P-1) |
| D6 | Residual form: `h = x + r`, then `out = h + mlp(post_attention_layernorm(h))`. | Unit Decisions bullet 1; `language.py` lines 1284 to 1292 | CHECKED (C-5, P-1) |
| D7 | Call: `__call__(x, state, offset)` returns `(out, new_state)`. The attention layer receives `offset`; the GDN layer does not, because its window and state carry the position. | I6; `attention.py` line 32 (`__call__(x, state, offset)`); `gdn.py` line 49 (`__call__(x, state)`) | CHECKED (C-7) |
| D8 | The position is `BonsaiCache.offset` alone. The layer does not touch the cache object and does not derive the position from a state. The caller (BMX-14) increments `offset`. | I6 (`offset` is the number of tokens already processed); unit Decisions bullet 5 | Unit text, I6 |
| D9 | `make_cache(config)` returns `BonsaiCache(layers=[None] * num_hidden_layers, offset=0)`. One list serves both layer types. Entries are the I6 tuples: KV `(keys, values)` and GDN `(window, rec)`. | I6; N3; unit Decisions bullet 6; `language.py` lines 2046 to 2047 (`ArraysCache(size=2)` if linear, else `KVCache()`); mlx-vlm `cache.py` lines 270 and 271 (`KVCache.state` is `(keys, values)`) | CHECKED (C-5, C-12) |
| D10 | No dtype cast is added. A float16 input gives a float32 output, because the norm weight is float32 (V4). | Module "Stored dtypes are kept" and "Activation dtypes" (V3, V4); I1 | CHECKED (P-1) |
| D11 | `block.py` imports `nn` from `mlx` and the absolute names `airllm.bonsai_mlx.attention`, `.config`, `.gdn` and `.hadamard`. `cache.py` imports no `mlx` and only `BonsaiConfig`, for the annotation. | Module "Package layout" (`config.py` must not import `mlx`); the style of `attention.py` lines 6 to 8 | Plan choice; the probe ran it (P-1) |
| D12 | The layer does no `mx.eval`, no `mx.clear_cache`, no load and no free. Those are BMX-14's. | Unit Out of scope; BMX-14 Scope steps 2 and 3 | Unit text |
| D13 | No public name is added beyond I6 and no `_EXPORTS` entry changes. | BMX-23 owns `__init__.py`; `__init__.py` lines 35 to 39 already map the four names | CHECKED (C-3) |
| D14 | Tags: AC1 to AC6 are `linux-local` and use `tiny_pack_dir` read-only. AC7 is `linux-local (pack)`: it reads only the component `layers.<i>` of the real pack, and it skips when `real_pack_dir()` is `None`. | `units/README.md` "Test environments"; module "Testing principles" (no write into the repository; no network) | Unit text |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Unit.** Read in full (lines 1 to 53). Scope lines 19 to 24, Decisions 29 to 35, criteria 37 to 44, Demo 46 to 47, Files 49 to 52. No revision note. The git history of the unit file has two commits that change only `parallel_with`: a2a4339 (LMX-04 becomes LMX-05) and cd47bf9 (BMX-24 added). Neither touches `blocked_by`, `unblocks` or Files.
- **C-2 Blockers.** `blocked_by` is `[BMX-04, BMX-08, BMX-10]`. The closure is MXP-01, BMX-23, BMX-02, BMX-03, BMX-04, BMX-01, BMX-05, BMX-07, BMX-08, BMX-09 and BMX-10. Every plan file of that closure has `status: done` (`grep "^status:" plans/*.md`). BMX-13 is not a blocker; its plan is now also `status: done`. No other plan in `plans/` is `draft` or `planned`.
- **C-3 Tree.** `block.py`, `cache.py` and `test_bonsai_block.py` do not exist. These exist: `attention.py` (BMX-08), `gdn.py` (BMX-10), `config.py`, `hadamard.py` (`make_linear` at lines 44 to 47), `loader.py` (`BonsaiWeights.open` at lines 34 to 41, `load` at lines 46 to 54), `keymap.py`, `rope.py`, `tests/bonsai_fixtures.py`, `tests/conftest.py` (`tiny_pack_dir`, session scope, seed 0). The `__init__.py` `_EXPORTS` maps `BonsaiMLP` and `BonsaiDecoderLayer` to `block`, and `BonsaiCache` and `make_cache` to `cache` (lines 35 to 39, comment "block.py and cache.py (BMX-11)").
- **C-4 Waves and files.** `units/README.md` line 151 puts BMX-11, BMX-13, BMX-24 and LMX-05 in wave 4. Each of them lists BMX-11 in its `parallel_with` at line 9. The "Files that more than one unit changes" table has no row for `block.py`, `cache.py` or `test_bonsai_block.py`. A grep of `units/`, `modules/` and `plans/` finds no other unit that changes these three files. BMX-18 line 39 lists `tests/test_bonsai_block.py` in its closure only.
- **C-5 Reference.** `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/models/qwen3_5/language.py`: lines 1097 to 1105 (`Qwen3_5MLP`: `down_proj(swiglu(gate_proj(x), up_proj(x)))`); lines 1254 to 1292 (`Qwen3_5DecoderLayer`: `is_linear = (layer_idx + 1) % full_attention_interval != 0`, the two norms, `h = x + r`, `h + mlp(post_attention_layernorm(h))`); lines 2046 and 2047 (`make_cache`). `activations.py` lines 6 to 8: the `mx.compile` decorator on line 6, `swiglu(gate, x) = silu(gate) * x` on line 8. The unit cites lines 7 to 9; the difference is cosmetic.
- **C-6 Llama.** `air_llm/airllm/airllm_llama_mlx.py` lines 160 to 184: one `TransformerBlock` class with one block type. The unit cites 162 to 183; accepted as it stands.
- **C-7 Shared signatures.** `attention.py`: `__call__(self, x, state, offset: int)` returns `(out, (keys, values))` and raises `ValueError` for a filled state with `L != 1` (lines 32 to 35, 50). `gdn.py`: `__call__(self, x, state)` returns `(out, (new_window, rec))` and raises `ValueError` for `S != 1` with a state (lines 49 to 52, 68). Both build their projections with `make_linear` and the path pattern `model.layers.<i>.<block>` (`attention.py` lines 18 to 26).
- **C-8 Config.** `config.py`: `is_linear_layer` (lines 155 to 156); fields `hidden_size`, `intermediate_size`, `num_hidden_layers`, `rms_norm_eps`, `packed_blocks`, `full_attention_interval` (lines 46 to 69). The module imports no `mlx`.
- **C-9 Fixtures.** `tests/bonsai_fixtures.py`: the three MLP modules are added for every layer (lines 80 to 82); the `modules` list is built from the packed paths (line 128, block `TINY_BLOCK` 512). `real_pack_dir()` is imported by `tests/test_bonsai_loader.py` line 13 as `from .bonsai_fixtures import real_pack_dir`; this plan uses the same form.
- **C-10 MLX parameter filter.** `mlx/nn/layers/base.py` line 237: a value is a parameter only if it is a `dict`, `list` or `mx.array` and its key does not start with `_` (consistent with BMX-08 D16).
- **C-11 Docs.** `docs/apple-silicon-limitations.md` B2 (line 160: "Use full attention or GDN by layer index", `language.py` line 1257), N3 (line 176: GDN window of 3 rows and float32 state; full-attention layers keep keys and values), B19 (line 175), B8 (line 233: norms as stored, no `+1`).
- **C-12 Downstream text read.** BMX-14 lines 22 to 27 (steps 1 to 6: `make_cache(self.config)`, `layer(h, cache.layers[i], cache.offset)`, `h, cache.layers[i] = ...`, the offset increment) and lines 44 to 49 (criteria). BMX-19 lines 25, 37 and 43 (cache comparison by layer). BMX-24 line 9 (`parallel_with`) and its one criterion (identity of each export with its submodule object). BMX-18 line 39 (closure). BMX-15 and BMX-20 use only model-level calls.
- **C-13 Plans read.** `plans/BMX-10.md` (structure example), `plans/BMX-13.md` (done; no BMX-11 file), `plans/BMX-08.md` (D16: `_inv_freq` is not a parameter; C-14 and OP-5: the layer contract and float16 input), `plans/DECISIONS.md` (no entry names BMX-11; OP1, OP3, OP5 and OP10 bind it only indirectly), `plans/QUEUE.md` (BMX-11 is the M3 gate).
- **C-14 Repository.** `git status --short` is empty before the probes and after them. HEAD was `960f022` during planning and is `0c849e8` (plus the commit of this draft) at revision. The commits in between changed `plans/BMX-13.md`, `units/BMX-13-model-class-constructor.md` (checkboxes), `plans/DECISIONS.md` (BMX-13 review line), and added `source.py`, `model.py` and `test_bonsai_model_init.py`. None is a file of this unit.
- **C-15 Real pack.** `.models/Ternary-Bonsai-2.5-27B-mlx-2bit` exists in this container, so the `linux-local (pack)` test runs here and does not skip. `config.json` gives `hidden_size` 5120, `intermediate_size` 17408 and `num_hidden_layers` 64. Only the header was read (P-2); no tensor data was read.

### 2.2 Probes (run by the planner)

The probes ran in a scratch copy of `air_llm/` under `/tmp/bmx11-probe`, outside the repository, with `/Users/bbartolome/.venvs/airllm-bonsai/bin/python`, `PYTHONDONTWRITEBYTECODE=1`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The scratch copy was deleted after the planning run.

- **P-1 Tiny pack, the code of section 4 and the six tiny-pack tests.** `6 passed in 2.34s`. Covered: dispatch by `hasattr` (D2); strict loads of all eight layers, with `gate_proj.weight` `uint32` and `A_log` `float32` (D3); a float16 input of shape `(1, 5, 512)` gives a finite float32 output of shape `(1, 5, 512)` and states of shape `(1, 3, 1792)`, `(1, 6, 256, 64)` for layer 0 and `(1, 2, 5, 128)` for layer 3 (D10, AC3); position 5 of a 6-token prefill equals a 5-token prefill plus one decode call with `offset=5`, within `1e-3` relative, for layers 0 and 3, on the outputs and on each state component (AC4); the MLP equals the NumPy formula with the `down_proj` module applied, within `1e-4` relative (AC5); `make_cache` gives 8 `None` entries and `offset == 0` (AC6).
- **P-2 Real pack, header only.** `BonsaiWeights.open` (header only) and `safe_open(...).get_slice(key)` gave the shapes and dtypes. `BonsaiDecoderLayer(cfg, i)` was built with zero-filled parameters, and no tensor data was read. For `i = 0` (GDN) and `i = 3` (attention): 32 keys each; the local names equal the module parameter names; shapes and dtypes equal for all 32. Examples: `mlp.gate_proj.weight` `(17408, 320)` `uint32`; `mlp.gate_proj.scales` `(17408, 40)` `float16`; `input_layernorm.weight` `(5120,)` `float32`; `linear_attn.A_log` `(48,)` `float32`; `self_attn.q_norm.weight` `(256,)` `float32`.
- **P-3 Negative controls.** (a) `block.py` computes `silu(up_proj(x)) * gate_proj(x)`: `test_mlp_matches_numpy` fails with relative error 0.72. (b) The decode call of `test_prefill_equals_prefill_plus_decode` uses `offset=0` instead of `5`: the test fails on layer 3 (attention).

- **P-4 Revision re-run (at `0c849e8`).** The three code blocks of section 4 were extracted verbatim into a scratch copy of `air_llm/` under `/tmp` (deleted afterwards). With `BONSAI_PACK_DIR=/nonexistent`, `T tests/test_bonsai_block.py tests/test_bonsai_package_init.py -rs` gave `10 passed, 2 skipped` (the two skips are the AC7 cases; the package-init tests pass with `block.py` and `cache.py` present). The header check of P-2 was repeated against the extracted `block.py`: layers 0 and 3 of the real pack have 32 keys each, equal to the module parameter names, with equal shapes.

No real component was loaded and no tensor of the real pack was read.

### 2.3 Assumed (not run)

- **A-1** Layers 0 and 3 of the real pack run on 2 tokens at pack sizes and give finite outputs. The attention layer has 24 query heads over 4 key and value heads with head dim 256. V5 was checked at small sizes, and BMX-08 A-5 notes that pack sizes were not run. AC7 decides this at implementation time.
- **A-2** The real-pack test takes a few seconds: one component of about 110 MB, plus a 2-token forward. Not timed.
- **A-3** The real-pack test stays within the memory of the probe in V14 (peak RSS 1.56 GB for one component). Not measured.

## 3. Files to change

Exactly three new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/block.py` (new). Section 4, step 1.
2. `air_llm/airllm/bonsai_mlx/cache.py` (new). Section 4, step 2.
3. `air_llm/tests/test_bonsai_block.py` (new). Section 4, step 3.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it; the four names are mapped), `attention.py` and `gdn.py` (BMX-08, BMX-10), `hadamard.py` (BMX-05, BMX-06), `loader.py` and `keymap.py` (BMX-04, BMX-03), `config.py` (BMX-01), `model.py` (BMX-13 to BMX-15), `tests/conftest.py` and `tests/bonsai_fixtures.py` (BMX-02; no new fixture is needed), `tests/test_bonsai_package_init.py` (BMX-24), and everything in `units/`, `modules/`, `docs/` and `plans/` except this plan, which the orchestrator commits.

### 3.1 Files that other units also touch

No other unit changes `block.py`, `cache.py` or `test_bonsai_block.py` (C-4). The shared files this unit depends on or is checked against are these.

- **`air_llm/airllm/bonsai_mlx/__init__.py`.** Owner BMX-23 (done). This unit adds nothing. The four names resolve to `block` and `cache` before and after the files exist, and BMX-24 checks them by identity once they exist. Both orders pass.
- **`air_llm/tests/test_bonsai_package_init.py`.** BMX-24 (wave 4, parallel) appends one test. If BMX-11 merges first, the `block` and `cache` names are checked against the modules, and that passes because D1 makes them module-level objects. If BMX-24 merges first, those names are skipped until the files exist. Both orders pass.
- **`air_llm/tests/conftest.py`.** BMX-14 may change the seed of `tiny_pack_dir` (its criterion 6). No assertion of this unit depends on the seed: the checks are shapes, finiteness, strict loads and relative errors between two paths of the same layer. Both orders pass.
- **`air_llm/airllm/bonsai_mlx/model.py`.** BMX-13 (done, merged at 9973517), BMX-14 and BMX-15 change it. BMX-11 does not. BMX-14 is blocked by BMX-11, so the order is fixed.
- **`air_llm/airllm/bonsai_mlx/hadamard.py`.** BMX-05 and BMX-06 are done. This unit imports only `make_linear`; the embedding class that BMX-06 appended is not used here.

## 4. Procedure

The implementer works in the tree of `unit/BMX-11`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Every test run sets `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`. The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` and record passed, failed and skipped. The step-5 run must show the same counts plus eight passed.

**Step 1. `air_llm/airllm/bonsai_mlx/block.py`.** This is the code the probe P-1 ran. The implementer may only rename private locals.

```python
"""Packed SwiGLU MLP and the decoder layer of the Bonsai pack (interface I6; B2)."""

from mlx import nn

from airllm.bonsai_mlx.attention import BonsaiAttention
from airllm.bonsai_mlx.config import BonsaiConfig
from airllm.bonsai_mlx.gdn import BonsaiGatedDeltaNet
from airllm.bonsai_mlx.hadamard import make_linear


class BonsaiMLP(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int):
        super().__init__()
        p = f"model.layers.{layer_idx}.mlp"
        pb = config.packed_blocks
        hidden, inter = config.hidden_size, config.intermediate_size
        self.gate_proj = make_linear(pb, f"{p}.gate_proj", hidden, inter)
        self.up_proj = make_linear(pb, f"{p}.up_proj", hidden, inter)
        self.down_proj = make_linear(pb, f"{p}.down_proj", inter, hidden)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class BonsaiDecoderLayer(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int):
        super().__init__()
        self.is_linear = config.is_linear_layer(layer_idx)
        if self.is_linear:
            self.linear_attn = BonsaiGatedDeltaNet(config, layer_idx)
        else:
            self.self_attn = BonsaiAttention(config, layer_idx)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = BonsaiMLP(config, layer_idx)

    def __call__(self, x, state, offset: int):
        if self.is_linear:
            r, new_state = self.linear_attn(self.input_layernorm(x), state)
        else:
            r, new_state = self.self_attn(self.input_layernorm(x), state, offset)
        h = x + r
        return h + self.mlp(self.post_attention_layernorm(h)), new_state
```

**Step 2. `air_llm/airllm/bonsai_mlx/cache.py`.** Also the code of P-1. It imports no `mlx`.

```python
"""Cache of the Bonsai decoder: one state per layer and the position (I6; N3)."""

from dataclasses import dataclass

from airllm.bonsai_mlx.config import BonsaiConfig


@dataclass
class BonsaiCache:
    layers: list
    offset: int = 0


def make_cache(config: BonsaiConfig) -> BonsaiCache:
    return BonsaiCache(layers=[None] * config.num_hidden_layers)
```

**Step 3. `air_llm/tests/test_bonsai_block.py`.** The six tiny-pack tests below are the ones P-1 ran. The real-pack test (two cases) is new in this file and was not run by the planner.

```python
"""Decoder layer and cache of the Bonsai pack (BMX-11; B2, N3, I6)."""

import numpy as np
import pytest
import mlx.core as mx

from airllm.bonsai_mlx.block import BonsaiDecoderLayer
from airllm.bonsai_mlx.cache import BonsaiCache, make_cache
from airllm.bonsai_mlx.config import load_bonsai_config
from airllm.bonsai_mlx.loader import BonsaiWeights

from .bonsai_fixtures import real_pack_dir


def _rel(a, ref):
    a = np.asarray(a, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    return float(np.max(np.abs(a - ref)) / np.max(np.abs(ref)))


@pytest.fixture(scope="module")
def cfg(tiny_pack_dir):
    return load_bonsai_config(tiny_pack_dir)


@pytest.fixture(scope="module")
def weights(tiny_pack_dir, cfg):
    return BonsaiWeights.open(tiny_pack_dir, cfg)


def _layer(cfg, weights, i):
    layer = BonsaiDecoderLayer(cfg, i)
    layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)
    mx.eval(layer.parameters())
    return layer


def test_dispatch(cfg):
    for i in range(8):
        layer = BonsaiDecoderLayer(cfg, i)
        assert layer.is_linear is (i not in (3, 7))
        if i in (3, 7):
            assert hasattr(layer, "self_attn") and not hasattr(layer, "linear_attn")
        else:
            assert hasattr(layer, "linear_attn") and not hasattr(layer, "self_attn")


def test_every_tiny_layer_loads_strict(cfg, weights):
    for i in range(8):
        layer = _layer(cfg, weights, i)
        assert layer.mlp.gate_proj.weight.dtype == mx.uint32
        if layer.is_linear:
            assert layer.linear_attn.A_log.dtype == mx.float32


def test_layer_forward_and_state(cfg, weights):
    mx.random.seed(0)
    x = mx.random.normal((1, 5, 512)).astype(mx.float16)
    for i in (0, 3):
        y, st = _layer(cfg, weights, i)(x, None, 0)
        mx.eval(y, st)
        assert y.shape == (1, 5, 512) and y.dtype == mx.float32
        assert bool(mx.all(mx.isfinite(y)).item())
        if i == 0:
            assert st[0].shape == (1, 3, 1792) and st[1].shape == (1, 6, 256, 64)
        else:
            assert st[0].shape == (1, 2, 5, 128) and st[1].shape == (1, 2, 5, 128)


def test_prefill_equals_prefill_plus_decode(cfg, weights):
    mx.random.seed(1)
    x = mx.random.normal((1, 6, 512)).astype(mx.float16)
    for i in (0, 3):
        layer = _layer(cfg, weights, i)
        y6, s6 = layer(x, None, 0)
        _, s5 = layer(x[:, :5], None, 0)
        y1, s1 = layer(x[:, 5:6], s5, 5)
        mx.eval(y6, y1, s6, s1)
        assert _rel(y1[:, 0], y6[:, 5]) <= 1e-3
        for a, b in zip(s1, s6):
            assert _rel(a, b) <= 1e-3


def test_mlp_matches_numpy(cfg, weights):
    mlp = _layer(cfg, weights, 0).mlp
    mx.random.seed(2)
    x = mx.random.normal((1, 4, 512))
    g = np.array(mlp.gate_proj(x), dtype=np.float64)
    u = np.array(mlp.up_proj(x), dtype=np.float64)
    h = (g / (1.0 + np.exp(-g))) * u
    expected = np.array(mlp.down_proj(mx.array(h.astype(np.float32))), dtype=np.float64)
    got = np.array(mlp(x), dtype=np.float64)
    assert _rel(got, expected) <= 1e-4


def test_make_cache(cfg):
    c = make_cache(cfg)
    assert isinstance(c, BonsaiCache)
    assert c.layers == [None] * 8 and c.offset == 0


@pytest.mark.parametrize("i", [0, 3])
def test_real_pack_layer_loads_strict(i):
    pack = real_pack_dir()
    if pack is None:
        pytest.skip("the real pack is not present")
    cfg = load_bonsai_config(pack)
    weights = BonsaiWeights.open(pack, cfg)  # header only
    layer = BonsaiDecoderLayer(cfg, i)
    layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)
    mx.random.seed(3)
    x = mx.random.normal((1, 2, 5120)).astype(mx.float16)
    y, _ = layer(x, None, 0)
    mx.eval(y)
    assert y.shape == (1, 2, 5120)
    assert bool(mx.all(mx.isfinite(y)).item())
    del layer
```

The real-pack case adds one assertion beyond the unit: the output shape (OP-3). The test is the unit's criterion 7.

**Step 4. Run the new file.** From `air_llm/`: `T tests/test_bonsai_block.py -rs`. Expect `8 passed` and no skip line. On this host the real pack is present, so the two real-pack cases run. A skip there counts as a failure of AC7.

**Step 5. Run the suite.** `T tests -rs`. The counts equal the step-0 baseline plus eight passed, and no other file fails.

**Step 6. Negative controls (not criteria).** Each in its own scratch copy of `air_llm/` under a new empty directory outside the repository; the repository is not edited, and each copy is deleted after its run.
(a) In `block.py`, compute `nn.silu(self.up_proj(x)) * self.gate_proj(x)`. `test_mlp_matches_numpy` must fail.
(b) In `test_prefill_equals_prefill_plus_decode`, call the decode step with `offset` 0. The test must fail on layer 3.

**Step 7. Check the tree and the imports.** `git status --short` shows, for this unit, only `?? air_llm/airllm/bonsai_mlx/block.py`, `?? air_llm/airllm/bonsai_mlx/cache.py` and `?? air_llm/tests/test_bonsai_block.py`. `grep -n "mx.compile\|mlx_vlm\|mx.metal" air_llm/airllm/bonsai_mlx/block.py air_llm/airllm/bonsai_mlx/cache.py` prints nothing. `grep -n "import mlx" air_llm/airllm/bonsai_mlx/cache.py` prints nothing.

**Step 8. Review and commit.** The orchestrator reviews and commits the three files by path. The implementer changes no unit, module, plan or docs file, and no checkbox.

## 5. One test for each acceptance criterion

Every criterion carries the tag of the unit. The first six need no pack beyond the read-only `tiny_pack_dir`; the seventh reads one component of the real pack.

| AC | Tag | Test (`T tests/test_bonsai_block.py::...`) | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `test_dispatch` | `1 passed`. `is_linear` is False for layers 3 and 7 only. Those two have `self_attn` and no `linear_attn`; the others the reverse | new, step 3 |
| AC2 | `linux-local` | `test_every_tiny_layer_loads_strict` | `1 passed`. Each of layers 0 to 7 loads with `strict=True`; `gate_proj.weight` is `uint32`; `A_log` is `float32` on GDN layers | new |
| AC3 | `linux-local` | `test_layer_forward_and_state` | `1 passed`. Layers 0 and 3 on a random float16 `(1, 5, 512)` input: finite float32 output of shape `(1, 5, 512)`. Layer 0 state `(1, 3, 1792)` and `(1, 6, 256, 64)`; layer 3 state `(1, 2, 5, 128)` twice | new |
| AC4 | `linux-local` | `test_prefill_equals_prefill_plus_decode` | `1 passed`. Position 5 of a 6-token prefill against a 5-token prefill plus one decode call with `offset=5`, `<= 1e-3` relative, for layers 0 and 3; each state component `<= 1e-3` | new |
| AC5 | `linux-local` | `test_mlp_matches_numpy` | `1 passed`. NumPy `silu(gate) * up` on the outputs of `gate_proj` and `up_proj`, then `down_proj`, against `mlp(x)`, `<= 1e-4` relative | new |
| AC6 | `linux-local` | `test_make_cache` | `1 passed`. 8 `None` entries; `offset == 0` | new |
| AC7 | `linux-local (pack)` | `test_real_pack_layer_loads_strict` (`[0]` and `[3]`) | `2 passed` on this host. Strict load of `layers.<i>`, output finite of shape `(1, 2, 5120)`; skipped only when `real_pack_dir()` is `None` | new |

Eight pytest items in total: six functions with one item each, and AC7 with two parametrized cases. The "seven criteria" of the header are AC1 to AC7 of the unit; the six functions are AC1 to AC6 and the real-pack function is AC7.

## 6. Agreement with the downstream units and the shared files

- **BMX-14 (blocked by BMX-11, so the order is fixed).** It builds `BonsaiDecoderLayer(config, i)`, loads `layers.<i>` with `strict=True`, and calls `h, cache.layers[i] = layer(h, cache.layers[i], cache.offset)`, which matches D7. It calls `make_cache(self.config)` (D9). Its criterion 1 expects `cache.layers[0]` of shapes `(1, 3, 1792)` and `(1, 6, 256, 64)` and `cache.layers[3]` of `(1, 2, 5, 128)` after a 5-token prefill. These are the shapes of AC3 at the same length. Its "no module survives" criterion holds, because `BonsaiCache` holds only state tuples (D9).
- **BMX-19 (parity on the tiny pack).** It compares, after a prefill, the GDN window and state with `cache[i][0]` and `cache[i][1]`, and the attention keys and values with the reference `KVCache.state`, which is `(keys, values)` (mlx-vlm `cache.py` lines 270 and 271). The tuple order of D9 matches. The layout of the GDN window is that of BMX-10 D12.
- **BMX-18 (demo gate).** Its closure lists `tests/test_bonsai_block.py` (line 39). The file name matches section 3.
- **BMX-24 (parallel, wave 4).** Its test compares each export with the object of its submodule. `BonsaiMLP` and `BonsaiDecoderLayer` are module-level in `block.py`, and `BonsaiCache` and `make_cache` in `cache.py` (D1), so the identity holds after this unit merges. Before it merges, those names are skipped. Both orders pass (section 3.1).
- **BMX-13 (parallel, wave 4; done).** The merged constructor (`model.py` at 9973517) does not import `block.py` or `cache.py`, and this unit does not import `source.py`, `model.py` or `test_bonsai_model_init.py`. No overlap.
- **LMX-05 (parallel, wave 4).** It changes the Llama class and its tests only. No overlap.
- **BMX-08 and BMX-10 (done).** This unit uses their merged signatures as they are (C-7). The probe P-1 ran them with the code of section 4, so the contract holds on the merged code.
- **BMX-04, BMX-05, BMX-01 (done).** `BonsaiWeights.load` and `open`, `make_linear`, and the config fields and `is_linear_layer` are used as merged (C-3, C-8).
- **BMX-14 criterion 6 (possible seed change).** Covered in section 3.1: no assertion here depends on the seed.

## 7. Review parts

One part, because the plan is small (three new files, one code unit).

- **Part 1 — layer, cache and their tests.** Steps 0, 1, 2, 3, 4, 5, 6, 7 and 8. Tests: `test_dispatch` (AC1), `test_every_tiny_layer_loads_strict` (AC2), `test_layer_forward_and_state` (AC3), `test_prefill_equals_prefill_plus_decode` (AC4), `test_mlp_matches_numpy` (AC5), `test_make_cache` (AC6) and `test_real_pack_layer_loads_strict[0]`, `[3]` (AC7).

Every step of section 4 and every test of section 5 is in this one part. The reviewer checks that only the three files of section 3 changed; that `__call__` of `BonsaiDecoderLayer` returns the state of the sub-layer and never a changed `offset`; that exactly one of `linear_attn` and `self_attn` exists on each layer (AC1); that `cache.py` imports no `mlx`; that AC7 shows `passed` and not `skipped`; that the two controls of step 6 fail; and that no file under `bonsai_mlx/` other than the two new files changed.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **OP-1. Input dtype of the tiny tests.** The tiny-pack tests feed float16, as the embedding of BMX-14 does. The unit's text does not give a dtype for them. The output is float32 (D10), and the test asserts it. A float32 input would not test the path BMX-14 uses. Both dtypes are valid for the layer; the choice follows the caller.
- **OP-2. The MLP check.** The NumPy part computes `silu(gate) * up` from the module outputs of `gate_proj` and `up_proj`; `down_proj` is applied as a module to that product. Reason: re-implementing a packed linear in NumPy would need the Hadamard rotation and the dequantized weights. That is the test of BMX-05. The negative control (P-3a) shows that this test catches a wrong activation or a swapped gate and up.
- **OP-3. The real-pack case adds a shape check and `del layer`.** The unit names no shape. The shape check is one line and does not weaken the criterion. `del layer` is what the unit's "drops the layer" asks for.
- **OP-4. No `mx.compile` on the SwiGLU.** The reference compiles `swiglu` (`activations.py` line 6). The port does not, as BMX-10 D15 and BMX-09 OP-1 decide. Speed is DAM-04's question.
- **OP-5. The real-pack case uses float16 input,** as the unit says. The layer's first operation is the float32 norm, so the float16 input is what the decoder sees from the embedding, and the test covers that path.
- **OP-6. Citation of `activations.py`.** The unit cites lines 7 to 9; the decorator is on line 6. Cosmetic; no change to the unit, as BMX-13 finding 7 did for its own citation.
- **OP-7. `cache.py` imports `BonsaiConfig` for the annotation.** `config.py` imports no `mlx` (BMX-01), so the import is safe. A `TYPE_CHECKING` guard would also do; the simpler form is kept.
- **OP-8. No extra checks in the layer.** The layer does not reject a state of the other layer type, and it does not check the batch size. Reason: the unit lists none of these, the sub-layers check their own state (C-7), and batch 1 is enforced one level up (OP10, BMX-14).
- **OP-9. A risk at pack sizes.** If AC7 fails for a reason in attention or GDN at pack sizes, the unit is blocked and the failing sub-layer is reported. The planner does not change BMX-08 or BMX-10 here (A-1).
- **OP-10. AC4 also compares the states.** Besides the output at position 5, the test compares each state component of the two paths (`<= 1e-3` relative). This is stricter than the criterion's text and localizes a failure to the state. It does not weaken the criterion, and the probes P-1 and P-4 pass it.

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit and its two parameter-only history changes (C-1); the blockers and their closure (C-2); the tree (C-3); the waves and the symmetry of `parallel_with` (C-4); the reference lines for the MLP, the dispatch, the residual form and the cache (C-5); the Llama block (C-6); the merged attention and GDN signatures (C-7); the config fields (C-8); the fixtures (C-9); the MLX parameter filter (C-10); the docs rows (C-11); the downstream text (C-12); the other plans (C-13); the repository state (C-14); and the real pack's header (C-15). The probes P-1 (the code of section 4 against the six tiny-pack tests), P-2 (the real pack's header against the built layers 0 and 3), P-3 (two negative controls) and the revision re-run P-4 were run in scratch copies.

Assumed or not run: the real-pack forward at pack sizes (A-1); its time (A-2); its memory (A-3). AC7 decides all three at implementation time.
