---
id: BMX-08
title: "Gated full attention: BonsaiAttention with explicit head dim, q/k norm, partial RoPE, sigmoid output gate and KV state"
unit: units/BMX-08-gated-full-attention.md
module: bonsai-mlx
phase: phase:layers
milestone: M3
based_on: 4c165ed
status: planned
---

# BMX-08 — Plan: Gated full attention

This plan implements `units/BMX-08-gated-full-attention.md`. It creates exactly two files: `air_llm/airllm/bonsai_mlx/attention.py` (the `attention.py` row of the package layout, `modules/bonsai-mlx.md` line 64) and `air_llm/tests/test_bonsai_attention.py` (seven tests, one per acceptance criterion, no extra test). No other file changes. `air_llm/airllm/bonsai_mlx/__init__.py` already maps `BonsaiAttention` to `attention` (BMX-23), so no export is added.

Five findings come first. None changes the unit text. Each is decided in section 8 or in section 1.

1. **The pack's gate flag is not read, and the reference has no branch on it.** `text_config.attn_output_gate` is `true` in the pack (`config.json` line 7). No file in `mlx_vlm/models/qwen3_5/` or `mlx_vlm/models/prism_hadamard_qwen35/` mentions `attn_output_gate` or `output_gate` (C-7). The reference always doubles `q_proj` (`language.py` lines 951 to 955) and always applies the gate (line 1024). The port does the same (OP-4).
2. **Criterion 1 names `o_proj` as an input to the reference.** The criterion says the NumPy reference uses "the module's `q_proj`, `k_proj`, `v_proj`, `o_proj` outputs as inputs". `o_proj` is the last step, so its output cannot feed the reference. The plan reads it as: `q`, `k` and `v` come from the module's projections, and step 8 applies the module's own `o_proj` to the NumPy result (OP-1).
3. **The test config must list all four attention paths in `packed_blocks`.** For a path that is not listed, `make_linear` returns a bias-free `nn.Linear` with one parameter, `weight`. The 18-name test would then fail. The probe in C-9 shows this.
4. **Query head `h` reads key/value head `h // (n_heads // n_kv)`** (V5). For the pack, 6 query heads share one key head; for the tiny config, 2 do. The tiled mapping `h % n_kv` is wrong. The NumPy reference uses `np.repeat` on the head axis, which gives the grouped mapping.
5. **The real pack has the sizes this unit needs.** The safetensors header of layers 3 and 7 (read without any tensor data, C-8) gives `q_proj` U32 `[12288, 320]`, `k_proj` and `v_proj` U32 `[1024, 320]`, `o_proj` U32 `[5120, 384]` with `signs` F32 `[6144]`, and `q_norm.weight` and `k_norm.weight` F32 `[256]`. This unit adds no pack test. BMX-11's `linux-local (pack)` test loads layer 3 with `strict=True`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Port of the reference attention class for text-only, batch 1, unpadded input. | Unit Decisions bullet 1; `qwen3_5/language.py` lines 943 to 1094 | CHECKED (read, C-5) |
| D2 | The head dim is read, never derived: 256 for the pack, 128 for the tiny pack. | B3 (`docs/apple-silicon-limitations.md` line 161); `config.json` line 12; `language.py` line 948 | CHECKED (C-6) |
| D3 | The doubled `q_proj` is reshaped to `(B, L, H, 2D)` and split on the last axis. The first half is the queries, the second half the gate. | `language.py` lines 951 to 955, 1037 to 1040 | CHECKED (read) |
| D4 | Queries and keys get an RMSNorm of width `head_dim`, one weight shared by the heads, before RoPE. | B4 (line 162); `language.py` lines 972, 973, 1042, 1043; header `q_norm.weight` F32 `[256]` (C-8) | CHECKED |
| D5 | RoPE on the first `rotary_dim = int(head_dim * partial_rotary_factor)` dims with `rope_theta`, through BMX-07's `rope_inv_freq` and `apply_partial_rope`. Pack: 64 dims, theta 1e7. | B5 (line 163); `config.json` lines 98, 108; `language.py` lines 975 to 978; `plans/BMX-07.md` (done) | CHECKED (C-6) |
| D6 | The attention output is multiplied by `sigmoid(gate)` before `o_proj`. | B6 (line 164); `language.py` line 1024 | CHECKED (read) |
| D7 | The gate is a sigmoid. The pack's `output_gate_type` `"swish"` (`config.json` line 96) is not read. The silu gate is the GDN output norm's (`language.py` lines 122 to 125), which BMX-10 ports. | Unit Decisions bullet 2; C-7 | CHECKED (grep) |
| D8 | The scale is `head_dim ** -0.5`. | `language.py` lines 949, 1019 to 1021 | CHECKED (read) |
| D9 | Keys are stored after the norm and RoPE, for the `n_kv` heads only, with no repeat. Values are stored as they are. | `language.py` lines 1046 to 1048, 1070 to 1080, 1092 to 1093; N3; `docs/apple-silicon-limitations.md` section 5.1 (lines 67 to 68 criticise a cache per query head; the pack ratio is 24/4 = 6, `config.json` lines 93 and 95) | CHECKED (read) |
| D10 | Grouped query-to-key-head mapping, done by MLX's SDPA. | V5 (grouped checked numerically; tiled is wrong) | CHECKED (README) |
| D11 | `mask = "causal"` when `state is None and L > 1`, else `None`. | Unit Decisions bullet 5; V5 (the string is accepted on CPU) | CHECKED (README) |
| D12 | `nn.RMSNorm` with its stored float32 weight: no offset (B8), no extra cast. | V4; module "No norm offset" and "Stored dtypes are kept" | CHECKED (README) |
| D13 | The state is a tuple `(keys, values)`, each `(1, n_kv, T, head_dim)`, grown by concatenation on axis 2. No preallocated buffer. | I6; unit Decisions bullet 4 | Module text |
| D14 | A filled state with `L != 1` raises `ValueError`. Batch 1 only. | I6; unit Scope; OP10 | Module and unit text |
| D15 | The four projections come from `make_linear(config.packed_blocks, path, in, out)` (I5). There are no bias parameters: BMX-01 rejects `attention_bias` (its D5), and the pack's `attention_bias` is false (`config.json` line 5). | I5; `plans/BMX-01.md` line 33 | CHECKED (C-6) |
| D16 | `self._inv_freq` is not a parameter, because MLX leaves names that start with `_` out of `parameters()`. The reference stores its inverse frequencies the same way. | C-9 probe; `rope_utils.py` line 1184 (C-11) | CHECKED |
| D17 | Parameter names are the I1 names under `self_attn.`: 16 packed names plus `q_norm.weight` and `k_norm.weight`, 18 in all. | I1; header keys (C-8); C-9 probe | CHECKED |
| D18 | Every op runs on the CPU backend. No Metal kernel. | Module "No Metal-only code"; OP3 | Module text |
| D19 | The package export is already in place. | C-4 | CHECKED |
| D20 | The test builds its own data and does not import `tests/bonsai_fixtures.py`. | Unit criterion 1, as changed by commit a2a4339 (C-1) | Unit text |
| D21 | The output dtype is what MLX gives: float32 for the float32 input the tests use. No cast is added (OP-5). | Module "Stored dtypes are kept"; C-10 | CHECKED (probe) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** The unit file, read in full. `git log -- units/BMX-08-gated-full-attention.md` shows four commits (e725026, 26ba761, 0dc4a50, a2a4339). The last one changed two things: `parallel_with` (now BMX-04, BMX-06, BMX-10 and `"Llama MLX bias flags (LMX-04)"`, the wave-3 set of `units/README.md`) and the data sentence of criterion 1. The file has no revision note. The text read is the current text.
- **C-2** Blockers. `plans/BMX-01.md`, `plans/BMX-05.md` and `plans/BMX-07.md` have `status: done`. The unit is available now. Row 11 of `plans/QUEUE.md` ("no") is stale.
- **C-3** Working tree at `4c165ed` (re-checked at revision): `air_llm/airllm/bonsai_mlx/` holds `__init__.py`, `config.py`, `gated_delta.py` (BMX-09, done at `bb6b860`), `hadamard.py`, `keymap.py`, `loader.py` and `rope.py`. `attention.py` and `air_llm/tests/test_bonsai_attention.py` do not exist.
- **C-4** `air_llm/airllm/bonsai_mlx/__init__.py`: `_EXPORTS` maps `"BonsaiAttention"` to `"attention"`, under the comment `# attention.py (BMX-08)`. `__getattr__` imports the submodule and returns the object from it.
- **C-5** Reference, read: `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/models/qwen3_5/language.py` lines 943 to 1094 (the class and `_prepare_projected_qkv`). Every line the unit cites matches: 948, 949, 951 to 955, 972, 973, 975 to 978, 1019 to 1024, 1037 to 1043, 1046 to 1048, 1070 to 1080, 1092, 1093. Also lines 121 to 125 (`_precise_swiglu`, the GDN gate).
- **C-6** Pack `config.json`, read by line ranges 1 to 12 and 84 to 110 and by grep: `attention_bias` false (line 5), `attn_output_gate` true (line 7), `full_attention_interval` 4 (line 11), `head_dim` 256 (line 12), `max_position_embeddings` 262144 (line 89), `num_hidden_layers` 64 (line 94), `num_attention_heads` 24 (line 93), `num_key_value_heads` 4 (line 95), `output_gate_type` `"swish"` (line 96), `partial_rotary_factor` 0.25 (line 98), `rope_theta` 10000000 (line 108). The attention projections are listed in `modules`, for example `model.layers.63.self_attn.q_proj` (line 159).
- **C-7** `grep -rn "attn_output_gate\|output_gate"` over `mlx_vlm/models/qwen3_5/` and `mlx_vlm/models/prism_hadamard_qwen35/` (both directories exist): no match.
- **C-8** The real pack's safetensors header only: the 8-byte length and the JSON, read with `struct` and `json`. No tensor data was read; the 8.6 GB file was not loaded. Layers 3 and 7: `q_proj` weight U32 `[12288, 320]`, scales and biases F16 `[12288, 40]`, signs F32 `[5120]`; `k_proj` and `v_proj` weight U32 `[1024, 320]`, scales and biases F16 `[1024, 40]`, signs F32 `[5120]`; `o_proj` weight U32 `[5120, 384]`, scales and biases F16 `[5120, 48]`, signs F32 `[6144]`; `q_norm.weight` and `k_norm.weight` F32 `[256]`. The total is 2390 keys, as V15. These match 2 × 24 × 256, 4 × 256, 24 × 256 and the hidden size 5120 from `config.json`.
- **C-9** MLX probe in the planning venv `$HOME/.venvs/airllm-bonsai` (mlx 0.32.5, default device `cpu`, Metal not available). `hadamard.py` was loaded by path, so the package was not imported. Results: a module attribute `_inv_freq` is absent from `parameters()`; the names are `self_attn.q_proj.weight`, `.scales`, `.biases`, `.signs` and `self_attn.q_norm.weight`; `make_linear` with a listed path gives `weight` `(1024, 32)`, `scales` `(1024, 4)` and `signs` `(512,)` for a 512 to 1024 linear; a float32 input gives a float32 output; a path not in the table gives a module with one parameter, `weight`. The 18-name count with all four attention paths listed is checked by C-18.
- **C-10** MLX probe of `mx.fast.scaled_dot_product_attention` on CPU: float32 queries and keys with float16 values run and return float32. Float32 causal attention with 4 query heads and 2 key/value heads returns `(1, 4, 5, 128)`.
- **C-11** `rope_utils.py` line 1184: `self._inv_freq = compute_inv_freq(dim, base)`.
- **C-12** Docs. `docs/apple-silicon-limitations.md` rows B3 (line 161), B4 (line 162), B6 (line 164) and N3 (line 176); section 5.1, lines 67 to 68 ("stores keys and values for every query head"). `docs/apple-silicon-review.md` has no row about this unit.
- **C-13** `units/README.md`: V3, V4, V5, V8, V15 and A2 used as stated. The table "Files that more than one unit changes" (lines 163 to 181) has no row for `attention.py` or `test_bonsai_attention.py`.
- **C-14** Downstream units, read. BMX-11: `block.py` calls `self_attn(input_layernorm(x), state, offset)` and loads `layers.<i>` with `strict=True`. BMX-14: `cache.layers[3]` is a KV state of shape `(1, 2, 5, 128)` after a 5-token prefill (its `test_prefill_logits`); `cache.offset` is an int. BMX-19: lines 37 and 43 compare keys and values after prefill, over the first `offset` positions of the reference buffer, to `1e-3` relative. BMX-18: line 39 lists `tests/test_bonsai_attention.py` in its closure. BMX-24: line 33 skips a name whose submodule file does not exist.
- **C-15** `plans/BMX-09.md` has `status: done` (commit `18ce05b`). It created `gated_delta.py` and `test_bonsai_gated_delta.py` only. `plans/BMX-01.md` lines 19 and 33 record that BMX-08 assumes `attention_bias` is false.
- **C-16** `air_llm/tests/bonsai_fixtures.py` lines 74 to 79 (the tiny attention sizes: `2 * NH * HEAD` for `q_proj`, `NKV * HEAD` for `k_proj` and `v_proj`, `NH * HEAD` to `H` for `o_proj`, `q_norm` and `k_norm` of width `HEAD`) and line 29 (`TINY_BLOCK = 512`). The unit's test does not import this file.
- **C-17** `air_llm/airllm/bonsai_mlx/loader.py` line 9 imports with the absolute form `from airllm.bonsai_mlx.keymap import ...`. The plan uses the same form.
- **C-18** Revision probe. The code of step 1 and the helpers of step 2, copied verbatim, with the seven tests written as section 4 states, ran in a copy of `air_llm/` under `/tmp` (planning venv, CPU): `7 passed`. AC1 relative error 5.3e-7; AC3 0.0; AC4 0.0 absolute (outputs up to 2.4); AC5 0.16 relative; AC6 exactly the 18 names. The copy was deleted.

### 2.2 Assumed

- **A-1** MLX float32 against a float64 NumPy reference is within the `1e-3` relative bars. Seen in the C-18 probe; the tests decide.
- **A-2** Prefill against prefill plus decode is within `1e-3` relative. Seen in the C-18 probe; the tests decide. BMX-11 and BMX-14 use the same bar.
- **A-3** The baseline counts of the suite on this tree. Recorded at step 0.
- **A-4** `load_weights(strict=True)` accepts arrays with the stored dtypes. V8 checks names and shapes, not dtypes. The fill uses the stored dtypes, so this does not decide anything.
- **A-5** SDPA with the pack's head ratio 24/4 behaves as with the tiny 4/2 (V5 was run at small sizes). Not run at the pack sizes; BMX-11's pack test covers it.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/attention.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_attention.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `air_llm/airllm/bonsai_mlx/hadamard.py` and `rope.py` (read only), the other files of `bonsai_mlx/`, everything outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/` and `plans/` (except this plan, which the orchestrator commits).

## 4. Procedure

The implementer works in the tree of `unit/BMX-08`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. The check command is T: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs`. Record the passed, failed and skipped counts (A-3). A failure in a file this unit does not touch is recorded and left alone.

**Step 1. `air_llm/airllm/bonsai_mlx/attention.py`.** Imports are `mlx.core`, `mlx.nn`, and the package's own modules in the absolute form (C-17). Code of the unit's Scope, steps 1 to 8, in this order:

```python
"""Gated full-attention layer of the Bonsai pack: head dim 256, q/k RMSNorm, partial RoPE, sigmoid output gate (B3, B4, B6, N3)."""

import mlx.core as mx
from mlx import nn

from airllm.bonsai_mlx.config import BonsaiConfig
from airllm.bonsai_mlx.hadamard import make_linear
from airllm.bonsai_mlx.rope import apply_partial_rope, rope_inv_freq


class BonsaiAttention(nn.Module):
    def __init__(self, config: BonsaiConfig, layer_idx: int):
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = config.head_dim
        hidden = config.hidden_size
        p = f"model.layers.{layer_idx}.self_attn"

        def mk(name, i, o):
            return make_linear(config.packed_blocks, f"{p}.{name}", i, o)

        self.q_proj = mk("q_proj", hidden, self.n_heads * self.head_dim * 2)
        self.k_proj = mk("k_proj", hidden, self.n_kv * self.head_dim)
        self.v_proj = mk("v_proj", hidden, self.n_kv * self.head_dim)
        self.o_proj = mk("o_proj", self.n_heads * self.head_dim, hidden)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.scale = self.head_dim ** -0.5
        self._inv_freq = rope_inv_freq(config.rotary_dim, config.rope_theta)

    def __call__(self, x, state, offset: int):
        B, L, _ = x.shape
        if state is not None and L != 1:
            raise ValueError(f"a filled attention state takes one token, found L={L}")
        q_out, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        queries, gate = mx.split(q_out.reshape(B, L, self.n_heads, 2 * self.head_dim), 2, axis=-1)
        gate = gate.reshape(B, L, self.n_heads * self.head_dim)
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.n_kv, self.head_dim)).transpose(0, 2, 1, 3)
        values = values.reshape(B, L, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)
        queries = apply_partial_rope(queries, offset, self._inv_freq)
        keys = apply_partial_rope(keys, offset, self._inv_freq)
        if state is not None:
            keys = mx.concatenate([state[0], keys], axis=2)
            values = mx.concatenate([state[1], values], axis=2)
        mask = "causal" if state is None and L > 1 else None
        out = mx.fast.scaled_dot_product_attention(queries, keys, values, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, self.n_heads * self.head_dim)
        return self.o_proj(out * mx.sigmoid(gate)), (keys, values)
```

`apply_partial_rope` reads `x.shape[-2]` as `L`, so it is called after the transpose, as above. The file has no other top-level name.

**Step 2. `air_llm/tests/test_bonsai_attention.py`.** Imports: `mlx.core as mx`, `numpy as np`, `pytest`, `from mlx import nn`, `from mlx.utils import tree_flatten`, `from airllm.bonsai_mlx.attention import BonsaiAttention`, `from airllm.bonsai_mlx.config import BonsaiConfig`. No fixture, no pack, no network, no write.

The config is a `BonsaiConfig(...)` literal with all 22 fields (the dataclass is frozen and has no defaults), with the tiny sizes of I3 (OP-2):

```python
TINY = BonsaiConfig(
    hidden_size=512, intermediate_size=1024, num_hidden_layers=8, vocab_size=248320,
    rms_norm_eps=1e-6, full_attention_interval=4, num_attention_heads=4, num_key_value_heads=2,
    head_dim=128, rope_theta=1e7, partial_rotary_factor=0.25, max_position_embeddings=4096,
    linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=64,
    linear_value_head_dim=256, linear_conv_kernel_dim=4, quant_bits=2, quant_group_size=128,
    eos_token_id=248044,
    packed_blocks={f"model.layers.3.self_attn.{n}_proj": 512 for n in ("q", "k", "v", "o")},
    embedding_paths=frozenset(),
)
LAYER = 3   # the layer index only sets the names; rotary_dim is 32
```

Helpers. The attention sits under `self_attn` in a holder, so that the names are the I1 names (D17). The fill uses the dtypes of the stored pack (I1, V15).

```python
class _Layer(nn.Module):                 # stands in for the decoder layer (BMX-11)
    def __init__(self, attn):
        super().__init__()
        self.self_attn = attn

def _make(seed):
    rng = np.random.default_rng(seed)
    layer = _Layer(BonsaiAttention(TINY, LAYER))
    pairs = []
    for name, arr in tree_flatten(layer.parameters()):
        shape = arr.shape
        if name.endswith(("q_norm.weight", "k_norm.weight")):
            v = (1 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        elif name.endswith(".weight"):                              # packed codes
            v = rng.integers(0, 2**32, size=shape, dtype=np.uint32)
        elif name.endswith((".scales", ".biases")):
            v = (0.02 * rng.standard_normal(shape)).astype(np.float16)
        else:                                                       # .signs
            v = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=shape)
        pairs.append((name, mx.array(v)))
    layer.load_weights(pairs, strict=True)                          # names and shapes (V8)
    return layer

def _rms(x, w, eps=1e-6):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + eps) * w

def _rope(x, R, theta=1e7):              # x (1, H, L, D) float64; half-split on the first R dims (as BMX-07's test)
    half = R // 2
    inv = 1.0 / theta ** (np.arange(0, R, 2, dtype=np.float64) / R)
    freqs = np.arange(x.shape[-2], dtype=np.float64)[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb), np.sin(emb)
    xr, xp = x[..., :R], x[..., R:]
    rh = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rh * sin, xp], axis=-1)

def _reference(layer, x):                # x float32 (1, L, 512), offset 0, no state
    attn = layer.self_attn
    q = np.array(attn.q_proj(mx.array(x)), dtype=np.float64)     # step 1: the module's projections
    k = np.array(attn.k_proj(mx.array(x)), dtype=np.float64)
    v = np.array(attn.v_proj(mx.array(x)), dtype=np.float64)
    H, G, D, R, L = 4, 2, 128, 32, x.shape[1]
    q5 = q.reshape(1, L, H, 2 * D)
    qs, gate = q5[..., :D], q5[..., D:].reshape(1, L, H * D)     # step 2: queries first, gate second
    qs = _rms(qs, np.array(attn.q_norm.weight, dtype=np.float64)).transpose(0, 2, 1, 3)
    ks = _rms(k.reshape(1, L, G, D), np.array(attn.k_norm.weight, dtype=np.float64)).transpose(0, 2, 1, 3)
    vs = v.reshape(1, L, G, D).transpose(0, 2, 1, 3)
    qs, ks = _rope(qs, R), _rope(ks, R)
    ks, vs = np.repeat(ks, H // G, axis=1), np.repeat(vs, H // G, axis=1)   # query head h uses key head h // 2
    s = qs @ ks.transpose(0, 1, 3, 2) * D ** -0.5
    s[..., np.triu(np.ones((L, L), dtype=bool), 1)] = -np.inf
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    o = (p @ vs).transpose(0, 2, 1, 3).reshape(1, L, H * D)
    y = o * (1 / (1 + np.exp(-gate)))                             # step 8: o * sigmoid(gate)
    return np.array(attn.o_proj(mx.array(y.astype(np.float32))))  # the module's own o_proj (OP-1)
```

The tests, each with its own `np.random.default_rng(<seed>)`:

- `test_matches_numpy_prefill` (AC1). Seed 0. `x` float32 `(1, 5, 512)`, `layer = _make(0)`, `out, _ = layer.self_attn(mx.array(x), None, 0)`. Assert `out.shape == (1, 5, 512)` and `max|out - ref| / max|ref| <= 1e-3`, with `ref = _reference(layer, x)`.
- `test_state_shapes` (AC2). Seed 4, `layer = _make(0)`. Prefill 5 tokens with `state=None`: keys and values `(1, 2, 5, 128)`. Then one call with `x[:, :1]`, `offset=5`: keys and values `(1, 2, 6, 128)`.
- `test_prefill_equals_prefill_plus_decode` (AC3). Seed 1. `x` `(1, 6, 512)`. `full, _ = attn(x, None, 0)`; `_, st = attn(x[:, :5], None, 0)`; `dec, _ = attn(x[:, 5:6], st, 5)`. Assert `max|full[:, 5:6] - dec| / max|full[:, 5:6]| <= 1e-3`.
- `test_causal` (AC4). Seed 2. `x` `(1, 5, 512)`; `x2` equal to `x` except token 4, which gets new random values. Both prefills with `state=None, offset=0`. Assert `max|out[:, :4] - out2[:, :4]| <= 1e-6`.
- `test_offset_matters` (AC5). Seed 3. The state of the 5-token prefill of `x`. One 1-token input `x6` with `offset=5` and the same state with `offset=0`. Assert `max|a - b| / max|a| > 1e-3`.
- `test_parameter_names` (AC6). No random input. `sorted(name for name, _ in tree_flatten(_make(0).parameters()))` equals the 18 names `self_attn.{p}_proj.{s}` for `p` in `q k v o` and `s` in `weight scales biases signs`, plus `self_attn.q_norm.weight` and `self_attn.k_norm.weight`. No name contains `_inv_freq`.
- `test_filled_state_with_long_input_raises` (AC7). Seed 5, `layer = _make(0)`. The state of a 5-token prefill, then a call with `L = 2` and that state: `pytest.raises(ValueError, match="state")`.

**Step 3. The new file.** `T tests/test_bonsai_attention.py -rs`. Expect `7 passed` and no skip line.

**Step 4. The suite.** `T tests -rs`. Expect the baseline of step 0 plus 7 passed, and no new failure.

**Step 5. Negative control (not a criterion).** Copy only `air_llm/` to a directory under `/tmp`. Never copy the repository root, which holds the 8.6 GB pack. In the copy, replace `out * mx.sigmoid(gate)` with `out`. `test_matches_numpy_prefill` must fail. Delete the copy.

**Step 6. The tree.** `git status --short` shows, for this unit, exactly `?? air_llm/airllm/bonsai_mlx/attention.py` and `?? air_llm/tests/test_bonsai_attention.py`. `grep -n "mlx_vlm\|bonsai_fixtures"` over the two files prints nothing.

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan or docs file, and ticks no checkbox.

## 5. One test for each acceptance criterion

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_attention.py::test_matches_numpy_prefill` | `1 passed`: shape `(1, 5, 512)`; `max|out - ref| / max|ref| <= 1e-3` against `_reference` with offset 0 and no state | new |
| AC2 | `linux-local` | `T tests/test_bonsai_attention.py::test_state_shapes` | `1 passed`: keys and values `(1, 2, 5, 128)` after prefill; `(1, 2, 6, 128)` after one decode call | new |
| AC3 | `linux-local` | `T tests/test_bonsai_attention.py::test_prefill_equals_prefill_plus_decode` | `1 passed`: position 5 of a 6-token prefill against a 5-token prefill plus one decode call with `offset=5`; relative error `<= 1e-3` | new |
| AC4 | `linux-local` | `T tests/test_bonsai_attention.py::test_causal` | `1 passed`: positions 0 to 3 unchanged when token 4 changes, within `1e-6` absolute | new |
| AC5 | `linux-local` | `T tests/test_bonsai_attention.py::test_offset_matters` | `1 passed`: decode outputs at `offset=5` and `offset=0`, from the same state, differ by more than `1e-3` relative | new |
| AC6 | `linux-local` | `T tests/test_bonsai_attention.py::test_parameter_names` | `1 passed`: exactly the 18 I1 names under `self_attn.`, and no `_inv_freq` | new |
| AC7 | `linux-local` | `T tests/test_bonsai_attention.py::test_filled_state_with_long_input_raises` | `1 passed`: `ValueError` for a filled state with `L = 2` | new |

The Scope names one error, and AC7 covers it, so the file has seven tests and no extra test. Run with `-rs`, so that a skip prints its reason. None of the seven needs the pack, a fixture or the network.

## 6. Agreement with the downstream units and the shared files

**Shared files.** No unit other than BMX-08 changes `attention.py` or `test_bonsai_attention.py`. The README table of shared files has no row for them (C-13). BMX-08 changes none of the shared files below. The orders are as follows, and both orders of each pair are correct.

| File | Other units and their change | Why either merge order is correct |
|---|---|---|
| `air_llm/airllm/bonsai_mlx/__init__.py` | BMX-23 (done) created it with all lazy exports, including `BonsaiAttention` to `attention` (C-4). BMX-08 changes nothing in it. | No edit by BMX-08. |
| `air_llm/tests/test_bonsai_package_init.py` | BMX-23 (done) created it. BMX-24 (planned, blocked by BMX-06 and BMX-23) appends `test_every_export_resolves_when_its_module_exists`. BMX-08 does not touch the file. | BMX-24 skips a name whose file is absent (C-14). If BMX-24 merges first, `BonsaiAttention` is skipped. If BMX-08 merges first, the test checks that `airllm.bonsai_mlx.BonsaiAttention` is `attention.BonsaiAttention`. That holds, because the class is defined at module level and `__getattr__` returns it. |
| `air_llm/tests/conftest.py` | MXP-01 and BMX-02 (done) added the fixture. BMX-14 may change the seed of `tiny_pack_dir` (`units/README.md`). BMX-08 does not change it. | BMX-08's tests do not use `tiny_pack_dir`, so a seed change cannot affect them in either order. |
| `air_llm/airllm/bonsai_mlx/hadamard.py` | BMX-05 and BMX-06 (done) changed it. BMX-08 only imports `make_linear` from it. | Read only; no order needed. |

**Downstream units.**

- **BMX-11** (blocked by BMX-08). `block.py` builds `BonsaiAttention(config, layer_idx)` as `self_attn`, and calls `self_attn(input_layernorm(x), state, offset)`, which returns `(out, new_state)`. That matches I6 and step 8 of the unit. Its strict load of the layer's keys matches D17, and `_inv_freq` is not a parameter (C-9), so the load sees no extra name.
- **BMX-14** (through BMX-11). The cache holds the tuple from `attention.py` or `None`. The shapes of its `test_prefill_logits` are `(1, 2, 5, 128)`, the same as the shapes of AC2 at a different length. `cache.offset` is an int, as `offset` requires.
- **BMX-19** (parity, `linux-vlm`). It compares the stored keys and values with the first `offset` positions of the reference buffer. Keys are stored after norm and RoPE, for the `n_kv` heads, the same convention as `language.py` lines 1092 and 1093 (D9).
- **BMX-18** (demo gate). Its closure lists `tests/test_bonsai_attention.py` (line 39). The file name is the same.
- **BMX-10** (same wave), **BMX-04**, **BMX-06** and **LMX-04** (same wave). None shares a file with BMX-08. Each lists BMX-08 in its `parallel_with`, so the relation is symmetric.
- **BMX-09** (done). It created `gated_delta.py` and `test_bonsai_gated_delta.py` only (C-15). No shared file.
- **DAM units.** No Apple-host check here. DAM-02 covers this layer through the full real-pack output.

## 7. Review parts

One part. The plan is small: two new files, one module.

**Part 1 — the attention module and its tests.** Steps 0 to 7 (section 4). Tests: AC1 `test_matches_numpy_prefill`, AC2 `test_state_shapes`, AC3 `test_prefill_equals_prefill_plus_decode`, AC4 `test_causal`, AC5 `test_offset_matters`, AC6 `test_parameter_names`, AC7 `test_filled_state_with_long_input_raises`.

The reviewer checks that the only changes are the two files of section 3; that each of the seven criteria maps to a test that exists and passes with `-rs` showing no skip; that `attention.py` imports only `mlx`, `mlx.nn` and the package's own modules in the absolute form; that `BonsaiAttention` is a module-level name; that the gate is split with queries first and gate second; that the grouped head mapping is used; that `_inv_freq` is not a parameter; that the tests use no pack, fixture or network; and that the tolerances match section 5.

## 8. Open points

All are decided by the planner with the simplest option that meets the unit. None needs a person. The implementation run may re-open one with evidence, through `navigator:pair`, as `plans/DECISIONS.md` says.

- **OP-1. The reference's step 8.** The criterion's "`o_proj` outputs as inputs" cannot be read literally (finding 2). The NumPy reference takes `q`, `k` and `v` from the module's projections and applies the module's own `o_proj` to its NumPy result. Reason: the packed linear is BMX-05's test, and a dequantize-based `o_proj` here would repeat it.
- **OP-2. How the test builds the config.** A `BonsaiConfig(...)` literal with all 22 fields. Not `BonsaiConfig.from_raw`, which needs the whole `config.json` shape that the unit does not give. Not the fixture, which criterion 1 forbids (D20).
- **OP-3. The meaning of "relative".** `max|a - b| / max|reference|` for every relative bar. AC4 uses an absolute `1e-6`, because the criterion says "does not change" and the outputs at positions 0 to 3 do not depend on token 4. AC5 uses `> 1e-3` relative, because the criterion says "differs" and the bar only has to rule out noise.
- **OP-4. The gate is always applied.** `attn_output_gate` (true in the pack) is not read. The reference has no branch on it (C-7), so a branch here would be a port the reference does not have. BMX-01 does not check the flag, and nothing in the pack needs it.
- **OP-5. No cast for a float16 input.** No caller passes float16: BMX-11 applies `input_layernorm` first, and that returns float32 for a float16 input (V4). The reference also mixes dtypes here (float32 keys after the norm, float16 values). MLX accepts the mix and returns float32 (C-10). The behaviour is not tested.
- **OP-6. No batch check here.** The module says batch 1. BMX-14 validates the shape and raises for `(2, 3)` (its `test_invalid_inputs`). A second check here would repeat it.
- **OP-7. The `parallel_with` spelling.** `"Llama MLX bias flags (LMX-04)"` is the form BMX-04, BMX-06 and BMX-10 use, and the id in brackets is what counts (`units/README.md`). No change.
- **OP-8. No pack test for this unit.** The unit has seven `linux-local` criteria and none for the pack. The layer-3 load on the real pack is BMX-11's `linux-local (pack)` test. The header facts in C-8 were checked by the planner, not added as a test.

## 9. Summary of checked and assumed

Checked by reading or grep: the unit, its committed change and its blockers (C-1, C-2); the working tree and the package export (C-3, C-4); the reference class and its lines, the GDN gate lines and `rope_utils.py` line 1184 (C-5, C-11); the pack's `config.json` fields (C-6); the output-gate grep (C-7); the docs rows (C-12); the README facts and the shared-file table (C-13); the downstream units and plans (C-14, C-15); the fixture sizes (C-16); the import style (C-17). Checked by a header-only read of the pack (C-8) and by MLX probes in the planning venv (C-9, C-10, C-18). Assumed or left for the tests: A-1 to A-5.
