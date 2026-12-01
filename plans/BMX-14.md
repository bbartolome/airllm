---
id: BMX-14
title: "Streaming forward: one component in memory at a time, prefill and decode step"
unit: units/BMX-14-streaming-forward.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: c4510d1
status: planned
---

# BMX-14 — Plan: Streaming forward

This plan implements `units/BMX-14-streaming-forward.md`. It changes two files: `air_llm/airllm/bonsai_mlx/model.py` (adds `make_cache`, one small private helper `_report` and `forward` after the `__init__` of BMX-13, and the imports they need) and one new test file `air_llm/tests/test_bonsai_forward.py`. `air_llm/tests/conftest.py` is not changed, because seed 0 passes (section 2, P-4). Nothing else changes.

The plan was drafted on `00b79b5` with a clean tree and revised on `c4510d1` (the only change in between is MXP-05: `air_llm/airllm/__init__.py`, `_platform_guard.py`, `test_platform_guard.py`, none used here). A version of the forward code of section 4, step 1 was run as a scratch probe on the tiny pack before this plan was written (P-2 to P-7). That version lacks the `mx.eval` after the norm and the memory reports (see the notes after step 1). The probe ran outside the repository and wrote nothing into it.

Section 1 lists the decisions and where each comes from. Section 2 lists the facts checked and assumed. Section 8 settles the open points. The unit's criteria are not changed.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | `forward(self, input_ids, cache) -> mx.array`. `input_ids` is an `mx.array` of shape `(1, L)`, `L >= 1`. It returns the float32 logits `(1, vocab)` of the last position. A Python list is not accepted (`ndim` is read). | Unit Scope; I8 (`modules/bonsai-mlx.md`) | CHECKED (P-2) |
| D2 | Validation first, before any file is read: `ValueError` when the shape is not `(1, L)` with `L >= 1`; when `cache.offset > 0 and L != 1`; when `cache.offset + L > config.max_position_embeddings`. | Unit Scope step 1; OP10 (`plans/DECISIONS.md`); I2 (`max_position_embeddings`, pack 262144) | CHECKED (C-6 code order; P-2) |
| D3 | Embedding: `HadamardQuantizedEmbedding(hidden, vocab, packed_blocks["model.embed_tokens"])`, `load_weights(list(self.weights.load("embed").items()), strict=True)`, `h = emb(input_ids)`, `mx.eval(h)`, then the module is dropped. The output is float16. | Unit Scope step 2; BMX-06 D6 (the caller passes the block); I5; V3 (dequantized rows are float16) | CHECKED (P-2) |
| D4 | Layers, in order `0 .. num_hidden_layers - 1`: build `BonsaiDecoderLayer(config, i)`, strict load of `self.weights.load(f"layers.{i}")`, `h, cache.layers[i] = layer(h, cache.layers[i], cache.offset)`, `mx.eval(h, cache.layers[i])`, drop the layer, `mx.clear_cache()`. | Unit Scope step 3; I6; BMX-11 D8 and D12 (the layer does no eval, no clear, no load); OP4 (every component reloaded for every token); `docs/apple-silicon-limitations.md` line 72 ("No cache is cleared"), which the unit corrects | CHECKED (P-2, P-3) |
| D5 | Final norm on the last position only: `nn.RMSNorm(hidden, eps=rms_norm_eps)`, strict load of `"norm"`, `h = norm(h[:, -1:, :])`. The norm is per position, so this equals norming all positions and taking the last row. | Unit Decisions bullet 2; `air_llm/airllm/airllm_llama_mlx.py` line 369 (the Llama class norms all positions) and line 383 (it projects `x[:, -1]`); `mlx-vlm/mlx_vlm/models/qwen3_5/language.py` line 1474 (`return self.norm(h)`); `mlx-vlm/mlx_vlm/models/base.py` lines 64 to 80 (`project_logits` projects what the caller asks for) | CHECKED (lines read; P-2 gives the same logits as the 6-token prefill, P-3) |
| D6 | Head: `make_linear(config.packed_blocks, "lm_head", hidden, vocab)`, strict load of `"lm_head"`, `logits = head(h)[:, -1, :].astype(mx.float32)`, `mx.eval(logits)`, drop, `mx.clear_cache()`. The head is packed: `lm_head` is one of the 402 packed modules of the pack (arithmetic in C-8). | Unit Scope step 5; I5; I1 (`lm_head` packed); V15 | CHECKED (P-2, C-8) |
| D7 | `cache.offset += L` at the end, then `return logits`. Nothing is changed in `cache` before validation passes. | Unit Scope step 6; I6 (`offset` is the number of tokens already processed) | CHECKED (P-2: offset 5 after a 5-token prefill) |
| D8 | No cast is added. Stored dtypes and the MLX activation dtypes are kept: the embedding is float16, the residual becomes float32 after the first norm, the logits are cast to float32 by the head step only. | Module "Cross-cutting decisions" (stored dtypes; "Units must not add casts"); V3, V4 | CHECKED (P-2: logits float32; the state dtypes are float32, P-2) |
| D9 | `make_cache(self) -> BonsaiCache` returns `make_cache(self.config)`, the module function of `cache.py` (BMX-11). The method and the function share the name; inside the method body the name resolves to the module global, because a method body does not see the class namespace. No alias is needed (OP-8). | Unit Scope; I6 (`make_cache(config)`); `air_llm/airllm/bonsai_mlx/cache.py` lines 14 to 15 | CHECKED (reading; Python scoping) |
| D10 | Strict loading (`strict=True`) makes a wrong key layout fail at the first layer that has it. `strict` does not check dtype; the loader does (`_check_arrays`, BMX-04). | Unit Decisions bullet 4; V8 | CHECKED (V8 as the README records it; loader.py lines 15 to 26) |
| D11 | Memory report: when `self.show_memory_util` is True, after each component's `mx.eval`, print one line `"<component>: rss <N> MB"` with `psutil.Process().memory_info().rss` (import `psutil` inside that branch). The component names are those of `component_names` (BMX-03). | Unit Scope (last bullet of the forward part); DAM-03 and DAM-04 read these lines by component name (OP-5) | Unit text; line format is this plan's choice (OP-5). `psutil` 7.2.2 imports in the venv (P-6) |
| D12 | Each module is a local of `forward` and is removed with `del` before the next component is built or loaded (`del emb`, `del layer`, `del norm`, `del head`). No `gc.collect()` is added to `forward`. | Unit Decisions bullet 1 ("every module is a local variable of `forward` and is dropped before the next load"); `airllm_llama_mlx.py` lines 357 to 359 use `del` and `gc.collect()`; the difference is OP-3 | Plan choice (OP-3, OP-4); AC5 decides (A-3) |
| D13 | Batch size 1. A batch above 1 raises `ValueError` (the shape check of D2). No padding and no attention mask. | OP10; module "Cross-cutting decisions" (batch size 1) | CHECKED (reading) |
| D14 | Metal kernels are not used; every op is a CPU-capable MLX op. | Module "Cross-cutting decisions" (no Metal-only code; OP3) | CHECKED (reading of the imports in `block.py`, `attention.py`, `gdn.py`) |
| D15 | Nothing is written: no file in the pack, no cache file, no split. `forward` only reads through `self.weights`. | OP5 (`plans/DECISIONS.md`); module "Cross-cutting decisions" (streaming per token) | CHECKED (reading) |
| D16 | Errors are plain `ValueError` with a message that names the field. | Module "Cross-cutting decisions" (Errors) | CHECKED (reading) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit and its blockers.** `units/BMX-14-streaming-forward.md` read in full. `blocked_by` is `[BMX-06, BMX-11, BMX-13]`. Each of those has `status: done` (`plans/BMX-06.md`, `plans/BMX-11.md`, `plans/BMX-13.md`). The closure is done, so the unit is available. `parallel_with` is `[BMX-16, BMX-17, LMX-06]`; each of the three names BMX-14 back (`units/BMX-16-automodel-routing.md` line 9, `units/BMX-17-hub-repo-source.md` line 9, `units/LMX-06-constructor-checks-cleanup.md` line 9). `unblocks` is `[BMX-15, BMX-19]`; `units/BMX-15-generate-eos-stop.md` line 8 and `units/BMX-19-parity-mlx-vlm-tiny.md` line 8 name BMX-14.
- **C-2 Waves and shared files.** `units/README.md`: BMX-14 is in wave 5 with BMX-16, BMX-17 and LMX-06, the earliest wave after BMX-11 and BMX-13 (wave 4). "Files that more than one unit changes": `model.py` is BMX-13, then BMX-14, then BMX-15 (a chain); `conftest.py` is MXP-01, BMX-02, then BMX-14 "only when the sixth criterion needs it" (not needed, P-4).
- **C-3 The module.** `modules/bonsai-mlx.md` read in full: the dependency graph (BMX-14 needs 06, 11, 13), I5, I6, I8 (`make_cache` and `forward` signatures), the cross-cutting decisions and the testing principles.
- **C-4 The decisions file.** `plans/DECISIONS.md` read in its current state. It has an MXP-05 review entry (patch `d1c609ab`) and no entry on BMX-14. The entries used: OP3, OP4, OP5, OP10, OP1 and OP7 (the last two only as the boundary of this unit: `forward` returns logits, nothing else), and the "Hard blocker" entry, which concerns BMX-16 only.
- **C-5 Code read.** `air_llm/airllm/bonsai_mlx/model.py` (33 lines, last changed by `9973517` BMX-13): the imports, the constructor, no `make_cache` and no `forward`. `loader.py`: `open` (header only), `_read_tensor` (instance method, the single read point), `load` (returns local name to array in the stored dtype, `mx.eval` before the file closes), `_check_arrays`. `block.py`: `BonsaiDecoderLayer.__call__(x, state, offset)` returns `(h, new_state)`. `cache.py`: `BonsaiCache(layers, offset)` and `make_cache(config)` (lines 14 to 15). `hadamard.py`: `HadamardQuantizedEmbedding.__call__` returns float16 and `make_linear` (lines 44 to 47). `attention.py`: a filled state with `L != 1` raises; the state is `(keys, values)` after RoPE, shape `(1, n_kv, T, head_dim)`. `gdn.py`: a filled state with `S != 1` raises; the state is `(window, state)`. `__init__.py`: `"BonsaiCache"` and `"make_cache"` map to `cache` (lines 38 and 39); `"AirLLMBonsaiMlx"` maps to `model`. `config.py`: `num_hidden_layers`, `packed_blocks`, `max_position_embeddings`, `vocab_size`, `hidden_size`, `rms_norm_eps`, `rope_theta` as in I2.
- **C-6 Test helpers.** `air_llm/tests/conftest.py`: `tiny_pack_dir` is session-scoped, `build_tiny_pack(..., seed=0)` (line 42). `air_llm/tests/bonsai_fixtures.py`: `TINY_TEXT_CONFIG` has `max_position_embeddings` 4096 and 8 layers; `build_tiny_pack` draws in `sorted(spec)` order from `default_rng(seed)`; `swap_lm_head_rows` (not needed here); `real_pack_dir` (not called here).
- **C-7 Downstream text read.** BMX-15 (Scope step 7 and the criteria: `make_cache()`, `forward(prompt, cache)`, `forward(mx.array([[tok]]), cache)`, "no extra forward", 6 calls for 6 tokens). BMX-16 and BMX-17 (no file in common with this unit). BMX-18 (through `generate` only). BMX-19 (cache comparison per layer: GDN window and state, attention keys and values, the first `offset` positions; a 5-token prefill and 7 decode steps). BMX-20 (`make_cache()` and `forward` for timing; `generated_ids` must equal `generate_ids`). BMX-21 and BMX-22 (through the script and the public calls). BMX-24 (identity of `AirLLMBonsaiMlx` with its module object; this unit keeps the name). DAM-03 (reads one line per component through `show_memory_util`, and "the component with the largest growth"). DAM-04 (times the lines of the same print).
- **C-8 Arithmetic on the real pack's manifest.** The I1 table gives 6 packed modules per GDN layer (`in_proj_qkv`, `in_proj_z`, `out_proj`, `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`) and 7 per attention layer (`q_proj`, `k_proj`, `v_proj`, `o_proj`, and the three MLP modules). The pack has 48 GDN and 16 attention layers (`full_attention_interval` 4). That gives 48 × 6 + 16 × 7 = 400, plus `embed_tokens` and `lm_head` = 402, which is the count of V15 and of I2. So `lm_head` is packed. The Hadamard block of the pack (1024) divides every input width the forward uses: 5120, 17408, 6144 and 10240 (`hidden`, `intermediate`, `value_dim`, `conv_dim`). The tiny pack uses block 512 and the widths 512, 1024, 1536 and 1792 (I3).
- **C-9 Citations of the unit.** `air_llm/airllm/airllm_llama_mlx.py`: the streaming loop is lines 343 to 362 (`del l`, `gc.collect()` at lines 358 and 359, `mx.eval(x)` at line 353); `x = self.norm(x)` at line 369; `y = self.output(x[:, -1])` at line 383; `model_generate` starts at line 304. `mlx-vlm/mlx_vlm/models/qwen3_5/language.py` line 1474 (`return self.norm(h)`); `mlx-vlm/mlx_vlm/models/base.py` lines 64 to 80 (`project_logits`). `docs/apple-silicon-limitations.md`: section 5.1 header (line 62), "No cache is cleared" (line 72), rows F12 (55), F13 (56), N8 (227), N9 (228), N10 (229), B9 (230), B14 (240), B15 (241). All cited lines were read.
- **C-10 The MLX functions.** The unit cites "V1 probe" for `mx.clear_cache` and `mx.get_peak_memory`. `units/README.md` row V1 does not state either function. The evidence is probe P-1 of this plan.
- **C-11 Git and tree.** `git status --short` is empty at `00b79b5` and at `c4510d1`. `air_llm/tests/test_bonsai_forward.py` does not exist. No other plan with `status: planned` or `draft` names `model.py`, `conftest.py` or `test_bonsai_forward.py`: `plans/MXP-05.md` (now `status: done`, merged at `b9acc23`) changed `air_llm/airllm/__init__.py`, `_platform_guard.py` and `test_platform_guard.py` only. Every other plan is `status: done`. BMX-15, the next unit on `model.py`, has no plan and no `unit/BMX-15` branch yet.

**Probes (run by the planner, not by the implementer).** A scratch script in `/tmp/bmx14-probe/` (outside the repository), run with `$HOME/.venvs/airllm-bonsai/bin/python -I -B` with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, mlx 0.32.5 on Linux CPU. The script loaded `airllm.bonsai_mlx` by path from `air_llm/`, built the tiny pack with `build_tiny_pack` into `/tmp`, and ran the forward of section 4, step 1 without its two additions (the `mx.eval` after the norm and the `_report` calls). The tiny pack is 8 layers with the I3 sizes; the 8.6 GB weight file was not touched.

- **P-1** `hasattr(mx, "clear_cache")` and `hasattr(mx, "get_peak_memory")` are both True.
- **P-2** Prefill of `[1, 2, 3, 4, 5]` on a fresh cache: logits shape `(1, 248320)`, dtype float32, all finite; `cache.offset` 5; `cache.layers[0]` is `(1, 3, 1792)` and `(1, 6, 256, 64)` float32; `cache.layers[3]` is `(1, 2, 5, 128)` and `(1, 2, 5, 128)`; no layer entry is None. The call took 0.53 s, including the first component load.
- **P-3** Criterion 2: prefill of 5, then `[[6]]`, against prefill of 6: max absolute difference 5.7e-6, bar `1e-3 *` max absolute logit = 6.8e-3, equal argmax. Criterion 3: prefill of 5, then three single tokens, against prefill of 8: max difference 9.1e-6, bar 6.5e-3, equal argmax.
- **P-4** Criterion 6 (seed 0, prompt `[[1, 2, 3]]`, the argmax after the prefill and seven decode steps, which gives 8 tokens): `[101706, 113111, 86095, 133902, 136822, 12013, 218110, 108171]`. All logits finite, the 8 tokens pairwise distinct, none of 248046 or 248044. Seeds 1 and 2 also pass (`[90349, 79397, 245910, 74523, 189481, 180887, 233603, 205120]` and `[106357, 66844, 187300, 214272, 176297, 172732, 235885, 21502]`). The seed stays 0.
- **P-5** `mx.eval(h, cache.layers[i])` with a tuple of arrays runs without error (every layer of P-2).
- **P-6** `psutil` 7.2.2 imports in the venv's Python.
- **P-7** The strict loads of `embed`, the eight `layers.<i>`, `norm` and `lm_head` of the tiny pack succeed (every component of P-2 is loaded with `strict=True`). The component order of the probe is `embed`, `layers.0` … `layers.7`, `norm`, `lm_head`.

### 2.2 Assumed (not run)

- **A-1** The implementer's code is the code of section 4, step 1. The test run decides.
- **A-2** The file runs in under 120 s. The estimate is about 0.5 s per forward and about 25 forward calls, plus one model construction per test (the tokenizer load, about 1 s each). Criterion 8 decides.
- **A-3** A module deleted with `del` is freed at once: no reference cycle holds an `nn.Module`. Criterion 5 decides, with `gc.collect()` called by the test itself. Revision probe (scratch, outside the repository): after one 5-token prefill with the code of step 1 and `gc.collect()`, `gc.get_objects()` held 0 `BonsaiDecoderLayer` or `HadamardQuantizedLinear` objects, and `vars(model)` held `hf_token`, `show_memory_util`, `profiling_mode`, `max_seq_len`, `model_local_path`, `config`, `weights`, `tokenizer`, none a module.
- **A-4** On Metal, `mx.eval`, `mx.clear_cache` and the ops of the layers give the same results within the tolerances. Not run here; DAM-02 is the check.
- **A-5** The real pack's forward is correct for its 64 layers. Not run; BMX-21 (CPU smoke) and DAM-02 (Mac comparison) decide. No test here reads the real pack.

## 3. Files to change

1. `air_llm/airllm/bonsai_mlx/model.py` (modified). Section 4, step 1. The `__init__` of BMX-13 is kept as it is; the imports and the three members are added.
2. `air_llm/tests/test_bonsai_forward.py` (new). Section 4, step 2.

Not changed: `air_llm/tests/conftest.py` (the seed is 0; the README row names BMX-14 only "if the sixth criterion needs it", and it does not, P-4); `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it; the names it maps are all present); `block.py`, `cache.py`, `loader.py`, `hadamard.py`, `attention.py`, `gdn.py` and `keymap.py` (done units, used as they are); `air_llm/tests/test_bonsai_model_init.py` (BMX-13); everything under `units/`, `modules/`, `docs/` and `plans/`, except this plan, which the orchestrator commits.

## 4. Procedure

The implementer works in the tree of `unit/BMX-14`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Every test run sets `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` (the check command of `units/README.md`). Record passed, failed and skipped. The step 4 run must equal the baseline plus the nine new passes (section 5).

**Step 1. `air_llm/airllm/bonsai_mlx/model.py`.** Replace the import block of BMX-13 with the block below (the BMX-13 imports are kept, in the same order, with the new ones inserted). Keep `__init__` exactly as it is. Add the three members after `__init__`, in this order: `make_cache`, `_report`, `forward`.

```python
import warnings

import mlx.core as mx
from mlx import nn
from transformers import AutoTokenizer

from airllm.bonsai_mlx.block import BonsaiDecoderLayer
from airllm.bonsai_mlx.cache import BonsaiCache, make_cache
from airllm.bonsai_mlx.config import load_bonsai_config
from airllm.bonsai_mlx.hadamard import HadamardQuantizedEmbedding, make_linear
from airllm.bonsai_mlx.loader import BonsaiWeights
from airllm.bonsai_mlx.source import resolve_pack_dir

# class AirLLMBonsaiMlx: __init__ unchanged (BMX-13) ...

    def make_cache(self) -> BonsaiCache:
        return make_cache(self.config)  # the module function (D9)

    def _report(self, component: str) -> None:
        if self.show_memory_util:
            import psutil
            rss_mb = psutil.Process().memory_info().rss / 2**20
            print(f"{component}: rss {rss_mb:.0f} MB", flush=True)

    def forward(self, input_ids, cache: BonsaiCache) -> mx.array:
        if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] < 1:
            raise ValueError(f"input_ids must have shape (1, L) with L >= 1, found {tuple(input_ids.shape)}")
        L = input_ids.shape[1]
        if cache.offset > 0 and L != 1:
            raise ValueError(f"a filled cache takes one token per call, found L={L}")
        if cache.offset + L > self.config.max_position_embeddings:
            raise ValueError(f"offset {cache.offset} + L {L} exceeds max_position_embeddings "
                             f"{self.config.max_position_embeddings}")
        cfg, weights = self.config, self.weights
        hidden, vocab = cfg.hidden_size, cfg.vocab_size

        emb = HadamardQuantizedEmbedding(hidden, vocab, cfg.packed_blocks["model.embed_tokens"])
        emb.load_weights(list(weights.load("embed").items()), strict=True)
        h = emb(input_ids)
        mx.eval(h)
        self._report("embed")
        del emb

        for i in range(cfg.num_hidden_layers):
            layer = BonsaiDecoderLayer(cfg, i)
            layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)
            h, cache.layers[i] = layer(h, cache.layers[i], cache.offset)
            mx.eval(h, cache.layers[i])
            self._report(f"layers.{i}")
            del layer
            mx.clear_cache()

        norm = nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)
        norm.load_weights(list(weights.load("norm").items()), strict=True)
        h = norm(h[:, -1:, :])
        mx.eval(h)  # evaluated before the module goes, so that no lazy graph keeps its weights (D12)
        self._report("norm")
        del norm

        head = make_linear(cfg.packed_blocks, "lm_head", hidden, vocab)
        head.load_weights(list(weights.load("lm_head").items()), strict=True)
        logits = head(h)[:, -1, :].astype(mx.float32)
        mx.eval(logits)
        self._report("lm_head")
        del head
        mx.clear_cache()

        cache.offset += L
        return logits
```

Notes on the code, each one a decision of section 1:

- The validation runs before any load, so a wrong shape or position never reads a component (D2).
- `mx.eval(h)` after the norm is added to the unit's step 4 (OP-4). Without it the norm's weights stay alive in the lazy graph of `h` until the head's evaluation.
- The probe of section 2.1 ran the same steps without `mx.eval(h)` after the norm and without the `_report` calls. Their effect on the values is nil; they change the memory timing only.
- Lists are not accepted: `input_ids.ndim` raises `AttributeError` for a Python list. BMX-15 converts its input to `mx.array` before the call (OP-9).

**Step 2. `air_llm/tests/test_bonsai_forward.py`** (new). Imports: `gc`, `mlx.core as mx`, `pytest`, `from mlx import nn`, `from airllm.bonsai_mlx.block import BonsaiDecoderLayer`, `from airllm.bonsai_mlx.hadamard import HadamardQuantizedEmbedding, HadamardQuantizedLinear`, `from airllm.bonsai_mlx.keymap import component_names`, `from airllm.bonsai_mlx.model import AirLLMBonsaiMlx`, and `from .bonsai_fixtures import EOS_IDS`. One module-scoped fixture `model` returns `AirLLMBonsaiMlx(tiny_pack_dir)`; the tests do not change the model, and every cache is new. The tests are in section 5. No test writes a file, and none imports `mlx_vlm` or `torch`.

**Step 3. Run the new file.** From `air_llm/`: `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs tests/test_bonsai_forward.py`. Expected: nine passed, zero skipped. For criterion 8, time the same command with the shell's `time` and check the real time is under 120 s.

**Step 4. Full suite.** `T tests -rs`. The counts equal the step 0 baseline plus nine passed, with no new failure outside the two files of section 3.

**Step 5. Tree and import checks.** `git status --short` shows exactly ` M air_llm/airllm/bonsai_mlx/model.py` and `?? air_llm/tests/test_bonsai_forward.py`. `grep -n "import torch\|airllm.utils\|airllm_llama_mlx\|mlx_vlm\|gc.collect" air_llm/airllm/bonsai_mlx/model.py air_llm/tests/test_bonsai_forward.py` prints nothing.

**Step 6. Hand over.** The implementer does not commit or push. The orchestrator commits the two files.

## 5. One test for each acceptance criterion

All tests are `linux-local`: CPU backend, the tiny pack through the read-only fixture `tiny_pack_dir`, no network. Each uses a fresh cache. The unit's criteria are AC1 to AC8. Two extra tests (X1 and X2) cover Scope items that no criterion names. The position and empty-prompt cases are added to the test of AC7; they are Scope step 1 items.

| # | Test (`T tests/test_bonsai_forward.py::...`) | Expected | What it asserts |
|---|---|---|---|
| AC1 | `test_prefill_logits` | `1 passed` | `forward(mx.array([[1, 2, 3, 4, 5]]), cache)`: shape `(1, 248320)`; dtype float32; `mx.all(mx.isfinite(logits))`; `cache.offset == 5`; `cache.layers[0][0].shape == (1, 3, 1792)` and `cache.layers[0][1].shape == (1, 6, 256, 64)`; `cache.layers[3][0].shape == (1, 2, 5, 128)` and `cache.layers[3][1].shape == (1, 2, 5, 128)` |
| AC2 | `test_decode_step_equals_longer_prefill` | `1 passed` | Prefill of `[1..5]`, then `forward([[6]])` on that cache, against a new cache prefilled with `[1..6]`: equal argmax; `max|diff| <= 1e-3 * max|logit|` (P-3: 5.7e-6 against 6.8e-3) |
| AC3 | `test_three_decode_steps_equal_prefill` | `1 passed` | Prefill of `[1..5]`, then single tokens 6, 7, 8 one call each, against a prefill of `[1..8]`: the same bar and equal argmax on the last logits (P-3: 9.1e-6 against 6.5e-3) |
| AC4 | `test_component_load_order` | `1 passed` | `monkeypatch.setattr(model.weights, "load", recorder)`, where `recorder` appends the component and calls the original; one `forward([[1, 2, 3]])`; the list equals `["embed"] + [f"layers.{i}" for i in range(8)] + ["norm", "lm_head"]` |
| AC5 | `test_no_module_survives` | `1 passed` | After `forward`, no value of `vars(model)` and of `vars(model.weights)` is an `nn.Module`, and no such value that is a `list`, `tuple` or `dict` holds one (elements, and dict values) — the "or holds one" of the criterion; then `gc.collect()`; no object of `gc.get_objects()` is a `BonsaiDecoderLayer`. Added to the same test, as the same kind of check: no object is a `HadamardQuantizedEmbedding` or a `HadamardQuantizedLinear` (A-3). The class test is `issubclass(type(o), ...)`, not `isinstance(o, ...)`: `isinstance` reads `__class__` and, over `gc.get_objects()`, touches torch's deprecated lazy attributes (a `FutureWarning` seen in the revision probe) |
| AC6 | `test_greedy_tokens_are_distinct` | `1 passed` | Prefill of `[[1, 2, 3]]`, the argmax of each step fed back, 8 tokens in total (the argmax of the prefill and 7 decode steps; OP-1); every logit array finite at each step; the 8 tokens pairwise different; none in `EOS_IDS`. P-4: `[101706, 113111, 86095, 133902, 136822, 12013, 218110, 108171]` |
| AC7 | `test_invalid_inputs` | `1 passed` | `ValueError` for `mx.zeros((2, 3), dtype=mx.int32)`; for `mx.array([1, 2, 3])`; for `mx.zeros((1, 0), dtype=mx.int32)` (added, Scope step 1: `L >= 1`); for `L == 2` on a filled cache (prefill `[[1, 2]]`, then `[[3, 4]]`); and, added, for a position past the limit: a new cache with `cache.offset = 4096` (the tiny `max_position_embeddings`), then `forward(mx.array([[1]]), cache)` |
| AC8 | the whole file, `time` of the command of step 3 | real time `< 120 s` | The implementer reports the measured time; A-2 |
| X1 | `test_make_cache_is_empty` | `1 passed` (added) | `model.make_cache()`: `offset == 0` and `layers == [None] * 8`. Covers D9 |
| X2 | `test_show_memory_util_prints_one_line_per_component` | `1 passed` (added) | `m = AirLLMBonsaiMlx(tiny_pack_dir, show_memory_util=True)`; `capsys.readouterr()`; one `forward([[1, 2, 3]])`; the lines of stdout that contain `" rss "` have the names `component_names(8)` in order before the colon, and each ends with `" MB"`. Covers D11 and OP-5 |

Nine test functions (AC1 to AC7, X1, X2). The file has no skip: `-rs` must show nothing skipped.

## 6. Agreement with the downstream units and the shared files

**6.1 Shared file `air_llm/airllm/bonsai_mlx/model.py`: BMX-13 (done), BMX-14 (this unit), BMX-15 (not yet planned).** The README row calls this a chain and `blocked_by` fixes the order: BMX-15 is blocked by BMX-14, so BMX-15 is planned on a tree that already has this unit's `model.py`. The plan still checks both merge orders:

- **BMX-14 without BMX-15.** Its tests never read `generation_defaults`, `generate_ids` or `generate`. BMX-14 only reads `self.config`, `self.weights`, `self.show_memory_util` and `self.model_local_path`, all set by BMX-13 (D8 to D11 of `plans/BMX-13.md`).
- **BMX-15 after BMX-14.** BMX-15 (`units/BMX-15-generate-eos-stop.md`, Scope) adds the import of `load_generation_defaults` and `sample_next` to the import block, one statement `self.generation_defaults = load_generation_defaults(self.model_local_path, self.config.eos_token_id)` as the last statement of `__init__` (so it sits above this unit's `make_cache`), and `generate_ids` and `generate` after `forward`. Those additions use only `make_cache()` and `forward()` of this unit. Both units add lines to the import block; if the two were ever developed from the same base, a textual merge would meet there and keeps both sets of imports. No line of this unit is changed by BMX-15, and BMX-15's `__init__` statement and new methods sit outside the lines this unit adds.
- **BMX-15 alone (if this unit is ever dropped).** Its statement needs only the BMX-13 attributes; its methods would need `forward`, so they are not correct without this unit. That is why the blocker is needed, not the file order.

**6.2 Downstream consumers.**

- **BMX-15** (blocked by BMX-12 and BMX-14). Calls `self.make_cache()`, `self.forward(prompt, cache)` and `self.forward(mx.array([[tok]]), cache)`. Its "no extra forward" test counts `forward` calls: 6 for `max_new_tokens=6`, 1 prefill and 5 decode steps. This unit's `forward` makes no extra call of its own. The logits are `(1, vocab)` float32, which `sample_next` accepts (`plans/BMX-12.md`, C-8 and the sampler's float32 cast).
- **BMX-19** (blocked by BMX-14). Compares, after the 5-token prefill, the GDN window and state per layer against the reference `cache[i][0]` and `cache[i][1]`, and the attention keys and values against `cache[i].state`, over the first `offset` positions. The layouts of D4 and I6 are those shapes: window `(1, 3, 1792)`, state `(1, 6, 256, 64)`, keys and values `(1, 2, T, 128)` for the tiny pack (P-2).
- **BMX-20** (through BMX-15). Times the prefill and the decode with `make_cache()` and `forward`; its `generated_ids` must equal `generate_ids`. Its `reference_run` is separate.
- **DAM-03 and DAM-04** (manual, on the Mac). Read the lines printed by `show_memory_util`: one line per component, with the component name first and the RSS in MB (D11). Their expectations (the head about 360 MB, the largest component) match the packing of V15.
- **BMX-16 and BMX-17** (parallel, no file in common). BMX-16's tests construct the class and never call `forward`. BMX-17 changes `source.py` and one assertion of `test_bonsai_model_init.py`.
- **BMX-18, BMX-22** (through `generate`). No direct use of `forward`.
- **BMX-21** (real-pack smoke) runs `scripts/bonsai_check.py`, which calls `forward` through BMX-20. It is the first run of this code on the 27B pack and is opt-in.
- **BMX-24** imports the names of `model.py` by identity. This unit adds members only and keeps the class name and the module.
- **BMX-13's tests** (`test_bonsai_model_init.py`) are not affected: the constructor is unchanged, and AC7 of BMX-13 compares the parameters of `__init__` only.
- **MXP-05** (done) changed `air_llm/airllm/__init__.py` and two other files. No file in common.
- **LMX-06** (parallel) changes the Llama files only.

**6.3 Shared fixture `air_llm/tests/conftest.py`.** Not changed here. BMX-02 (done) appended `tiny_pack_dir` with `seed=0`. BMX-14 would change that seed only if AC6 failed; P-4 shows it passes. If the implementer's run disagrees with P-4, the first candidate is seed 1 (P-4 passes). That change is one token in `conftest.py` (BMX-02, D12), and it is safe: BMX-02's nine tests pass for any seed (`plans/BMX-02.md`, section 6), BMX-04's assertions do not depend on the seed (`plans/BMX-04.md`, A-4), and BMX-10 and BMX-11 use their own seeds or assert no value. The implementer records the seed in `units/BMX-14-streaming-forward.md` if it changes.

## 7. Review parts

One part: the plan is small (one modified file, one new file), and every test needs both files.

- **Part 1 — streaming forward and its tests.** Steps 0 to 6 (section 4). Tests: AC1 `test_prefill_logits`, AC2 `test_decode_step_equals_longer_prefill`, AC3 `test_three_decode_steps_equal_prefill`, AC4 `test_component_load_order`, AC5 `test_no_module_survives`, AC6 `test_greedy_tokens_are_distinct`, AC7 `test_invalid_inputs`, AC8 (the timed run of the whole file, step 3), X1 `test_make_cache_is_empty`, X2 `test_show_memory_util_prints_one_line_per_component`. The reviewer checks: that `forward` follows section 4, step 1 in order (validation, embedding, the layers with `del` and `mx.clear_cache()`, the norm, the head, the offset); that no file besides the two of section 3 changed; that AC4 checks the order exactly; that AC5 checks the attributes, the containers they hold, and the garbage-collected objects; that AC6 counts 8 tokens with 7 decode steps; that no test is skipped; and that the grep of step 5 prints nothing.

## 8. Open points

All are settled by the planner with the simplest option. None needs a person.

- **OP-1. "Feeds the argmax back for 8 steps" (AC6).** Read as 8 tokens: the argmax of the prefill, then 7 decode steps. Reason: the tokens are then `s[0..7]` of BMX-15 and of BMX-19, which both count "1 after prefill and 7 decode steps" (`units/BMX-19-parity-mlx-vlm-tiny.md`, AC of `test_eight_greedy_tokens_match`). Eight feedbacks would give nine tokens and would not match the sentence "the 8 tokens".
- **OP-2. No dtype check on `input_ids`.** The unit describes an integer dtype but no Scope step checks it, and no criterion tests it. A float array reaches the embedding's indexing and fails there in MLX. Reason: the simplest option; BMX-15 creates integer arrays. Not tested.
- **OP-3. `del` without `gc.collect()` in `forward`.** The Llama class calls `gc.collect()` (lines 358 and 359). The Bonsai modules hold no reference cycle (A-3). Reason: the unit says "drop", and `del` does that; AC5 calls `gc.collect()` itself, so a cycle would fail AC5 and not be hidden.
- **OP-4. `mx.eval(h)` after the final norm and `del norm`.** The unit's step 4 does not say to drop the norm, but its Decisions say every module is dropped before the next load. Without the `mx.eval`, the norm's weights stay in the lazy graph of `h` until the head is evaluated. Reason: the simplest option that matches the Decisions.
- **OP-5. The memory print.** `"<component>: rss <N> MB"`, one line per component after its `mx.eval`. The unit names the content (RSS per component) but not the format. DAM-03 and DAM-04 need the component name on each line. Reason: the format is the simplest that DAM-03 can parse by eye and by script.
- **OP-6. Extra tests.** X1 and X2, and the three additional cases of AC7 and the extra class check of AC5. Each mirrors a Scope item or the same mechanism. None changes a criterion.
- **OP-7. Seed.** Seed 0 is kept (P-4). The contingency is in section 6.3.
- **OP-8. `make_cache` name.** The method calls the module function of the same name. Scoping makes this correct (D9). No alias. If the reviewer prefers one, `from airllm.bonsai_mlx import cache as _cache` would change one line; not planned.
- **OP-9. Lists are not accepted by `forward`.** BMX-15 converts (`units/BMX-15-generate-eos-stop.md`, Scope step 1). No test asserts the error type for a list.
- **OP-10. The real pack is not loaded by any test of this unit.** The unit has no pack criterion, and the 27B forward is not run on the planning host (the user's instruction and V14). BMX-21 is the opt-in check on Linux; DAM-02 is the Mac comparison.
- **OP-11. Metal.** Not tested here (A-4). The unit's tests run on the CPU backend.

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit, its blockers and its parallel units (C-1); the waves and the shared-file table (C-2); the module (C-3); the decisions file in its current state (C-4); the code of the blocks, loader, cache, hadamard, attention, GDN and `__init__` (C-5); the fixtures (C-6); the downstream units and the DAM units (C-7); the packed-module count of the pack (C-8); the cited lines of the Llama class, mlx-vlm and the docs (C-9); and the MLX functions (C-10). The probes P-1 to P-7 ran the forward of section 4 on the tiny pack and gave: the shapes and dtypes of criterion 1, the decode and three-step bars with wide margins (criteria 2 and 3), the 8 distinct non-EOS greedy tokens at seed 0 (criterion 6), the tuple evaluation, and the psutil import.

Assumed, not run: that the implementer's code equals the probe's (A-1); the run time (A-2); that `del` frees the modules (A-3; the revision probe saw no survivor); Metal (A-4); and the real pack (A-5). Each of these has a criterion or a later unit that decides.
