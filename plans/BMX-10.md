---
id: BMX-10
title: "Gated DeltaNet layer: conv window, contiguous split, q/k normalization, gated norm, recurrent state"
unit: units/BMX-10-gdn-layer.md
module: bonsai-mlx
phase: phase:layers
milestone: M3
based_on: ce38e19
status: planned
---

# BMX-10 — Plan: GDN layer

This plan implements `units/BMX-10-gdn-layer.md`. It creates exactly two files: `air_llm/airllm/bonsai_mlx/gdn.py` (the `gdn.py` row of the package layout, `modules/bonsai-mlx.md`) and `air_llm/tests/test_bonsai_gdn.py` (eight tests, one per acceptance criterion). No other file changes. `air_llm/airllm/bonsai_mlx/__init__.py` already maps `BonsaiGatedRMSNorm` and `BonsaiGatedDeltaNet` to `gdn` (BMX-23), so no export is added.

Seven findings come first. Section 8 settles each one and the open points. None of them changes the unit text.

1. **The name test adds the prefix itself.** The unit asks for the flattened names "under `linear_attn.`". The prefix is normally added by the decoder layer of BMX-11, which is downstream and not a blocker of this unit. The test adds `linear_attn.` to the names of the GDN layer alone (OP-2).
2. **No fixture and no pack.** `tiny_pack_dir` and `bonsai_fixtures.py` come from BMX-02. BMX-02 is merged (status done), but it is not in the blocker closure of BMX-10 (the closure is BMX-01, BMX-05, BMX-09, BMX-23 and MXP-01). The test therefore builds its config inline from the I3 numbers and imports nothing from the fixtures (OP-3), as the merged BMX-08 test `tests/test_bonsai_attention.py` also does.
3. **`trainable_parameters()` drops the packed arrays.** `HadamardQuantizedLinear` freezes its arrays. The name test uses `parameters()`, which lists `weight`, `scales`, `biases` and `signs` of each packed module (P2).
4. **A zero state hides `g` and the window.** For one token from a zero state, the recurrence reduces to `beta` times an outer product, and the conv window is all zeros. AC2 therefore passes a random filled state with `S = 1`. I6 allows that, and the criterion says "one token" only (OP-5).
5. **No other array on the module.** Any `mx.array` stored as an attribute enters the parameter names and breaks AC7. Python ints and floats may be stored freely. The reference's cached decode weight is not ported.
6. **BMX-24 needs both names at module level.** BMX-10 is the only unit that creates `gdn.py`. BMX-24's test compares each package name with the object of its submodule once the file exists, so `BonsaiGatedRMSNorm` and `BonsaiGatedDeltaNet` must be defined at module level under those names.
7. **The layer receives float32.** BMX-11 feeds it the output of `input_layernorm`, whose weight is float32, so the layer's input is float32 (V4, I1). The tests use float32 input. A float16 call of this layer alone is not tested (OP-1).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Names: `BonsaiGatedRMSNorm(dims, eps)` with `weight = mx.ones((dims,))`, and `BonsaiGatedDeltaNet(config, layer_idx)`, both module-level in `gdn.py`. | Unit Scope; `__init__.py` `_EXPORTS` (`gdn`, C-4); BMX-24 test (C-7 and C-11) | CHECKED |
| D2 | Attribute names are the I1 local names. Packed (made by `make_linear`): `in_proj_qkv`, `in_proj_z`, `out_proj`. Dense (plain `nn.Linear` without bias, the branch of `make_linear` for a path not in `packed_blocks`): `in_proj_a`, `in_proj_b`. Also `conv1d`, `A_log`, `dt_bias`, `norm`. The flattened names are 18 under `linear_attn.`. | I1, I5; unit Scope; V15 (`in_proj_a/b` are F32 `[48, 5120]`, not in `modules`) | CHECKED (P2, P3) |
| D3 | Module paths are `model.layers.<i>.linear_attn.<name>`, relative to `language_model.`, as in the `modules` list of `config.json`. | I1; V15 | CHECKED (C-10) |
| D4 | Sizes come from the I2 fields: `linear_num_key_heads` (Hk), `linear_num_value_heads` (Hv), `linear_key_head_dim` (Dk), `linear_value_head_dim` (Dv), `linear_conv_kernel_dim` (K), `key_dim`, `value_dim`, `conv_dim`, `rms_norm_eps`, `packed_blocks`. Pack: 16, 48, 128, 128, 4, 2048, 6144, 10240. Tiny (I3): 2, 6, 64, 256, 4, 128, 1536, 1792. | I2; `config.py` fields and properties (C-8); P1 | CHECKED |
| D5 | Placeholders: `A_log = mx.zeros((Hv,))`, `dt_bias = mx.ones((Hv,))`, `norm.weight = mx.ones((Dv,))`. The pack overwrites them before use. | Unit Scope; reference class `Qwen3_5GatedDeltaNet.__init__` (bare `dt_bias`, `A_log`; language.py 1100 to 1260, C-6) | CHECKED (text); ASSUMED that the strict load of BMX-11 runs before use (OP-9) |
| D6 | Conv: `nn.Conv1d(conv_dim, conv_dim, K, groups=conv_dim, bias=False, padding=0)`; new window `conv_in[:, -(K - 1):]`; zero window of dtype `mixed.dtype`. | Unit Decisions; language.py 1127 to 1134 and 1189 to 1211 (C-6); `cache.py` `update_window` (C-7); V6; P2 (weight `(1792, 4, 1)`) | CHECKED |
| D7 | Contiguous split at `[key_dim, 2 * key_dim]` into q, k, v (in this order), reshaped to `(B, S, Hk, Dk)`, `(B, S, Hk, Dk)`, `(B, S, Hv, Dv)`. | B19; language.py 1221 to 1228 (C-6) | CHECKED |
| D8 | Normalization: `eps = 1e-6 / Dk`; `q = (1 / Dk) * rms_norm(q, None, eps)`; `k = Dk ** -0.5 * rms_norm(k, None, eps)`. | N7; V4; reference `_normalize_qk`, language.py 1164 to 1171 (C-6): same eps, same scales, and the comment that the epsilon is divided by the head width | CHECKED |
| D9 | Gate inputs: `b = in_proj_b(x)` feeds beta and `a = in_proj_a(x)` feeds the decay. Call: `gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=...)`. | Reference `_project_gates` returns `(in_proj_b(x), in_proj_a(x))` and the call at language.py 1232 to 1239 (C-6); BMX-09 signature, `gated_delta.py` line 122 (C-9) | CHECKED |
| D10 | Gated norm: `n = mx.fast.rms_norm(x, weight, eps)` with the stored weight and no `+1`; output `(silu(gate in float32) * n in float32).astype(x.dtype)`; `eps = rms_norm_eps`. | Reference `Qwen3_5RMSNormGated` and `_precise_swiglu`, language.py 106 to 125 (C-6); B8; `docs/apple-silicon-limitations.md` section 7.3 (C-13) | CHECKED |
| D11 | Output: `out_proj(out.reshape(B, S, value_dim))`, a packed module. | Reference language.py 1250 to 1251 (C-6) | CHECKED |
| D12 | State of I6: `(window (B, K - 1, conv_dim) in the projection dtype, rec (B, Hv, Dv, Dk) float32)`. | I6; N3; reference shapes V10; `rec` shape and dtype from BMX-09 D8 | CHECKED (V10, C-10) |
| D13 | `ValueError` when `state is not None and S != 1`, raised before any computation. | I6; unit AC8 | Unit text; the message wording is free |
| D14 | Head mapping and dispatch are inside `gated_delta_update`: the key head is repeated once to Hv heads (value head `h` uses key head `h // (Hv // Hk)`); chunked for `S > 1`, sequential for `S = 1`. This unit passes Hk heads and does no repeat. | BMX-09 plan D6 and D7, OP-5; merged `gated_delta.py` (C-9); B19 | CHECKED (BMX-09 plan; file present) |
| D15 | Not ported: `mx.compile` (the decorator on `_precise_swiglu`), the float16 decode shortcut (language.py 1152 to 1162 and 1212 to 1217), the Metal kernels, the resident mode and masks. | Unit Out of scope; OP3; OP4; BMX-09 OP-1 | Unit text |
| D16 | Tests: no network, no pack, no write into the repository, NumPy references written in the test from the formulas. Tolerances as in the unit and the module. | Module "Testing principles" (read in full); OP-7 | CHECKED |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Unit history.** `git diff e725026 HEAD -- units/BMX-10-gdn-layer.md` shows one changed line, `parallel_with` (commit a2a4339 replaced the `LMX-03` entry by `LMX-04`; commit 26ba761 had added `MTC-04`, which a2a4339 removed). `blocked_by` and **Files** are unchanged since e725026. The unit has no revision note.
- **C-2 Blockers.** `status: done` in `plans/BMX-01.md`, `plans/BMX-05.md` and `plans/BMX-09.md`. `plans/BMX-08.md` is also `status: done` (merged at 83bf96e); BMX-08 is a parallel unit, not a blocker. Every other file in `plans/` is `status: done`; there is no other draft or planned plan.
- **C-3 Tree.** At ce38e19, `git status --short` was empty. `air_llm/airllm/bonsai_mlx/` holds `__init__.py`, `attention.py` (BMX-08), `config.py`, `gated_delta.py`, `hadamard.py`, `keymap.py`, `loader.py` and `rope.py`. `air_llm/tests/` holds `bonsai_fixtures.py` (BMX-02) and `test_bonsai_attention.py` (BMX-08). There is no `gdn.py` and no `test_bonsai_gdn.py`. Since 4c165ed only BMX-08 changed code (`attention.py` and its test); the unit file is unchanged since a2a4339.
- **C-4 Package export.** `__init__.py` maps `BonsaiGatedRMSNorm` and `BonsaiGatedDeltaNet` to `"gdn"` (comment `# gdn.py (BMX-10)`). `__getattr__` imports the submodule and returns the attribute of the same name.
- **C-5 Ownership.** `gdn.py` and `test_bonsai_gdn.py` appear in `units/` only in BMX-10; the test file also in the BMX-18 closure (line 39). `config.py` belongs to BMX-01; `hadamard.py` to BMX-05, with BMX-06 appending the embedding class; `gated_delta.py` to BMX-09. The README table "Files that more than one unit changes" has no row for the files of this unit.
- **C-6 Reference.** `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/models/qwen3_5/language.py`, lines 100 to 130 (`Qwen3_5RMSNormGated`, `_precise_swiglu` with its `mx.compile` decorator) and 1100 to 1260 (`Qwen3_5GatedDeltaNet`: sizes, `conv1d`, the four projections, `dt_bias`, `A_log`, `_normalize_qk`, `_project_gates`, the forward). Every range the unit cites matches the text, including `eps = 1e-6 / k.shape[-1]`.
- **C-7 BMX-24 and the export test.** BMX-24 (`units/BMX-24-package-exports-resolve.md`, line 33): for each submodule file that exists, `getattr(airllm.bonsai_mlx, name)` must be `getattr(<submodule>, name)`; names whose file is absent are skipped.
- **C-8 Config.** `config.py` `from_raw`: `modules` must be a non-empty list; `text_config.layer_types` is optional (checked only `if types is not None`); `packed_blocks` is built from `modules`. The fields of D4 exist on the `BonsaiConfig` dataclass (lines 46 to 69) and `key_dim`, `value_dim`, `conv_dim` are properties (lines 163 to 172).
- **C-9 Gated delta module.** `gated_delta.py` at HEAD: `compute_g_beta` (line 13), `gated_delta_step` (18), `gated_delta_sequential` (28), `_invert_unit_lower` (43), `gated_delta_chunked` (55), `gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None)` (122). The signatures were read by grep; the contract of each is as in the BMX-09 plan.
- **C-10 Pack layout.** V15 (README, read): 402 packed modules, `in_proj_a/b` dense F32, `conv1d.weight` F32 `[10240, 4, 1]`. Arithmetic on the layer types: `(i + 1) % 4 != 0` gives 48 GDN layers and 16 attention layers of 64, and 48 × 6 + 16 × 7 + 2 = 402. So the packed modules of a GDN layer are `in_proj_qkv`, `in_proj_z`, `out_proj` and the three MLP modules, and `in_proj_a/b` are not packed. The pack header was not re-read for this plan.
- **C-11 Downstream text (read).** BMX-11 (whole unit): `linear_attn(input_layernorm(x), state)` returns `(r, new_state)`; the attribute is `linear_attn`; the layer loads with `strict=True`; `A_log` is checked as float32; its real-pack case feeds float16 into the decoder. BMX-14 line 44: `cache.layers[0]` is a GDN state of shapes `(1, 3, 1792)` and `(1, 6, 256, 64)`. BMX-19 lines 36, 37 and 43: the GDN window and state are compared with the reference cache. BMX-20 line 42 and DAM-04 line 32 name only the chunked path of BMX-09. BMX-18 line 39: the closure list.
- **C-12 Symmetry.** BMX-04, BMX-06, BMX-08 and LMX-04 each list BMX-10 on line 9 of their file (`parallel_with`), and BMX-10 lists exactly those four (wave 3, `units/README.md` line 150). BMX-01, BMX-05 and BMX-09 list BMX-10 in `unblocks`; BMX-11 lists it in `blocked_by`.
- **C-13 Docs.** `docs/apple-silicon-limitations.md` section 7.3 (lines 169 to 193) and row B8 (line 233) were read; they agree with D9 and D10. `docs/apple-silicon-review.md` has no GDN content (grep).
- **C-14 Decision log.** `plans/DECISIONS.md` was read in full. OP1, OP3, OP4, OP5 and OP10, and the decision on the shared file `__init__.py`, bind this unit. No entry names BMX-10.
- **C-15 Test style.** The merged `air_llm/tests/test_bonsai_gated_delta.py` imports `from airllm.bonsai_mlx import gated_delta as gd` and keeps its NumPy helpers in the test file. The merged `tests/test_bonsai_attention.py` (BMX-08) builds the tiny config inline, loads random stored-dtype values with `load_weights(..., strict=True)` and uses the same `_rel` measure. The new test follows that style.
- **P1** Probe in the venv `$HOME/.venvs/airllm-bonsai` (`python -I`, script in a scratch directory outside the repository, nothing written into the repository): `BonsaiConfig.from_raw` accepts an inline tiny config with no `layer_types` and one module record; `conv_dim` is 1792, `key_dim` 128, `value_dim` 1536; `packed_blocks` is the given mapping.
- **P2** Same probe: `parameters()` lists the frozen arrays of the packed module (`weight`, `scales`, `biases`, `signs`) and the array attributes (`A_log`, `dt_bias`). `trainable_parameters()` lists only `A_log`, `dt_bias`, `conv1d.weight` and `in_proj_a.weight`. `nn.Conv1d(1792, 1792, 4, groups=1792, bias=False, padding=0).weight.shape` is `(1792, 4, 1)`. `mx.zeros((6,))` is float32.
- **P3** Same probe: a packed linear with uint32 codes from NumPy and float16 scales, applied to a float32 `(1, 5, 512)` input, returns a finite float32 `(1, 5, 1792)`. `make_linear({}, path, 512, 6)` gives a dense float32 weight of shape `(6, 512)`.

- **P4** Probe at ce38e19 (revision), same venv, `PYTHONDONTWRITEBYTECODE=1`, scratch directory outside the repository: the code block of section 4, step 1 was copied into a scratch module and run with the helpers and computations of step 2 (inline `_raw()` config, seeded `_pairs`, strict load). Results: 18 parameter names; strict load of the seeded stored-dtype values accepted; AC2 output `9.8e-7`, window `0`, state `1.5e-7` relative; AC3 window `(1, 3, 1792)` float32 and state `(1, 6, 256, 64)` float32; AC4 output `9.4e-7`, state `9.5e-8`, window `0`; AC5 (70 tokens) output `8.9e-7`, state `1.3e-7`, window `0`, run time a few seconds; AC6 rows 0 to 3 differ by exactly `0`, row 4 by `2.7` (max `|y|` `5.8`); AC1 norms `0.125` and `1.0`; AC8 raises `ValueError`. Also `mx.fast.rms_norm` of a float16 input with a float32 weight returns float32 (finding 7).

### 2.2 Assumed (not run)

- **A-1** The swapped-scale and swapped-gate controls of step 5 fail. Not run; each changes a value the named test compares (AC1 norms become `1` and `1/8` the other way; AC2's NumPy uses `b` for `beta` and `a` for the decay, and the two projections hold different random weights).
- **A-2** The run times on the Apple host are of the same order as in P4.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/gdn.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_gdn.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it and already maps the two names), `air_llm/tests/test_bonsai_package_init.py` (BMX-24 appends to it), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, every other file of `bonsai_mlx/`, everything in `airllm/` outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/` and `plans/` (except this plan, which the orchestrator commits).

### 3.1 Files that other units also touch, and both merge orders

No unit other than BMX-10 changes `gdn.py` or `test_bonsai_gdn.py` (C-5). The shared files this unit depends on or is checked against are these.

- `air_llm/airllm/bonsai_mlx/__init__.py`. Owner BMX-23 (done). This unit adds nothing. The two names resolve to `gdn` before and after `gdn.py` exists.
- `air_llm/tests/test_bonsai_package_init.py`. BMX-24 (no plan yet, not merged; its blockers BMX-23 and BMX-06 are done) appends one test (C-7). If BMX-10 merges first, the gdn names are checked against `gdn.py`; that passes because D1 makes them module-level objects. If BMX-24 merges first, the gdn names are skipped until `gdn.py` exists. Both orders pass.
- `air_llm/airllm/bonsai_mlx/hadamard.py`. BMX-05 (done) creates `make_linear`. BMX-06 appends `HadamardQuantizedEmbedding`. BMX-10 imports only `make_linear` and uses no embedding, so both orders pass. D6 relies on BMX-05's OP-2 (a packed linear returns the input dtype).
- `air_llm/airllm/bonsai_mlx/gated_delta.py`. Owner BMX-09 (done). BMX-10 imports `gated_delta_update` only.
- `air_llm/airllm/bonsai_mlx/config.py`. Owner BMX-01 (done). BMX-10 reads fields only.

## 4. Procedure

The implementer works in the tree of `unit/BMX-10`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` with no deselect. Record passed, failed and skipped.

**Step 1. `air_llm/airllm/bonsai_mlx/gdn.py`.** Imports: `import mlx.core as mx`, `from mlx import nn`, `from airllm.bonsai_mlx.gated_delta import gated_delta_update`, `from airllm.bonsai_mlx.hadamard import make_linear`. Order in the file: `BonsaiGatedRMSNorm`, `_normalize_qk`, `BonsaiGatedDeltaNet`. The shape below fixes the contract (D1 to D14); the implementer may only rename private locals.

```python
class BonsaiGatedRMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dims,))

    def __call__(self, x, gate):
        n = mx.fast.rms_norm(x, self.weight, self.eps)
        return (nn.silu(gate.astype(mx.float32)) * n.astype(mx.float32)).astype(x.dtype)


def _normalize_qk(q, k):
    dk = k.shape[-1]
    eps = 1e-6 / dk
    q = (1.0 / dk) * mx.fast.rms_norm(q, None, eps)
    k = dk ** -0.5 * mx.fast.rms_norm(k, None, eps)
    return q, k


class BonsaiGatedDeltaNet(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        p = f"model.layers.{layer_idx}.linear_attn"
        hidden = config.hidden_size
        self.Hk = config.linear_num_key_heads
        self.Hv = config.linear_num_value_heads
        self.Dk = config.linear_key_head_dim
        self.Dv = config.linear_value_head_dim
        self.K = config.linear_conv_kernel_dim
        self.key_dim, self.value_dim, self.conv_dim = config.key_dim, config.value_dim, config.conv_dim
        pb = config.packed_blocks
        self.in_proj_qkv = make_linear(pb, f"{p}.in_proj_qkv", hidden, self.conv_dim)
        self.in_proj_z = make_linear(pb, f"{p}.in_proj_z", hidden, self.value_dim)
        self.out_proj = make_linear(pb, f"{p}.out_proj", self.value_dim, hidden)
        self.in_proj_b = make_linear(pb, f"{p}.in_proj_b", hidden, self.Hv)
        self.in_proj_a = make_linear(pb, f"{p}.in_proj_a", hidden, self.Hv)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.K, groups=self.conv_dim, bias=False, padding=0)
        self.dt_bias = mx.ones((self.Hv,))
        self.A_log = mx.zeros((self.Hv,))
        self.norm = BonsaiGatedRMSNorm(self.Dv, eps=config.rms_norm_eps)

    def __call__(self, x, state):
        B, S, _ = x.shape
        if state is not None and S != 1:
            raise ValueError(f"a filled GDN state takes one token per call, got S={S}")
        mixed = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(B, S, self.Hv, self.Dv)
        b, a = self.in_proj_b(x), self.in_proj_a(x)
        window = state[0] if state is not None else mx.zeros((B, self.K - 1, self.conv_dim), dtype=mixed.dtype)
        conv_in = mx.concatenate([window, mixed], axis=1)
        new_window = conv_in[:, -(self.K - 1):]
        conv_out = nn.silu(self.conv1d(conv_in))
        q, k, v = mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1)
        q = q.reshape(B, S, self.Hk, self.Dk)
        k = k.reshape(B, S, self.Hk, self.Dk)
        v = v.reshape(B, S, self.Hv, self.Dv)
        q, k = _normalize_qk(q, k)
        out, rec = gated_delta_update(q, k, v, a, b, self.A_log, self.dt_bias,
                                      state=None if state is None else state[1])
        out = self.norm(out, z)
        return self.out_proj(out.reshape(B, S, self.value_dim)), (new_window, rec)
```

Rules for the file: it stores no array other than the parameters of the list in D2 (finding 5); it has no `mx.compile`, no Metal and no `mlx_vlm` import (D15); the projections are built only by `make_linear` (I5).

**Step 2. `air_llm/tests/test_bonsai_gdn.py`.** Imports: `numpy as np`, `pytest`, `import mlx.core as mx`, `from mlx.utils import tree_flatten`, `from airllm.bonsai_mlx.config import BonsaiConfig`, `from airllm.bonsai_mlx.gdn import BonsaiGatedDeltaNet, _normalize_qk`. No `bonsai_fixtures`, no `tiny_pack_dir`, no `mlx_vlm`, no network. Helpers, in this order:

- `_raw()`: the raw config dict. Top level as in the BMX-01 test: `model_type` `"prism_hadamard_qwen35"`, `schema_version` 2, `base_model_type` `"qwen3_5"`, `tensor_namespace` `"mlx-vlm-qwen3_5"`, `gdn_activation_layout` `"grouped"`, `quantization` `{"bits": 2, "group_size": 128, "mode": "affine"}`, `tie_word_embeddings` False. `text_config` holds the I3 values (`hidden_size` 512, `intermediate_size` 1024, `num_hidden_layers` 8, `full_attention_interval` 4, the attention sizes, `linear_num_key_heads` 2, `linear_num_value_heads` 6, `linear_key_head_dim` 64, `linear_value_head_dim` 256, `linear_conv_kernel_dim` 4, `vocab_size` 248320, `rms_norm_eps` 1e-6, `max_position_embeddings` 4096, `attention_bias` False, `tie_word_embeddings` False, `eos_token_id` 248044, `rope_parameters` as in I3). `modules` holds three records for `model.layers.0.linear_attn.in_proj_qkv`, `.in_proj_z` and `.out_proj`, each `block` 512, `embedding` False, `dtype` `"float16"`. The values are copied, not imported (OP-3).
- `_config()`: `BonsaiConfig.from_raw(_raw())`.
- `_pairs(seed)`: the 18 `(name, array)` pairs with the stored dtypes, drawn from `np.random.default_rng(seed)`. Packed modules: `weight` uint32 codes `integers(0, 2**32)` of shape `(out, in // 16)`; `scales` float16 uniform in [0.01, 0.03] of shape `(out, in // 128)`; `biases` float16 normal times 0.01 of the same shape; `signs` float32 of ±1 of shape `(in,)`. The three packed modules: `in_proj_qkv` (512 to 1792), `in_proj_z` (512 to 1536), `out_proj` (1536 to 512). Dense: `in_proj_a.weight` and `in_proj_b.weight` float32 normal times 0.05 of shape `(6, 512)`; `conv1d.weight` float32 normal times 0.3 of shape `(1792, 4, 1)`; `A_log` and `dt_bias` float32 uniform in [-1, 1] of shape `(6,)`; `norm.weight` float32 uniform in [0.5, 1.5] of shape `(256,)`.
- `_layer(seed)`: `BonsaiGatedDeltaNet(_config(), 0)` followed by `layer.load_weights(_pairs(seed), strict=True)`.
- `_rel(a, ref)`: `max |a - ref| / max |ref|` on NumPy arrays, as a float.

The eight tests, one per criterion, each with its own seed, so that no test depends on another:

1. `test_normalization_matches_numpy` (AC1, seed 0). `q`, `k` float32 normal of shape `(1, 3, 2, 64)`, times 3. `q2, k2 = _normalize_qk(...)`. Assert the L2 norm over the last axis is 1 for `k2` and `1/8` for `q2`, within `1e-3`. Also assert `k2` and `q2` equal the NumPy formulas `k / sqrt(mean(k^2) + 1e-6/64) / 8` and `q / sqrt(mean(q^2) + 1e-6/64) / 64` within `1e-5` relative (added; the test name says NumPy).
2. `test_matches_numpy_single_token` (AC2, seed 1). `x` float32 normal of shape `(1, 1, 512)`. A filled state, not zero (OP-5): window `(1, 3, 1792)` float32 normal times 0.5 and recurrent state `(1, 6, 256, 64)` float32 normal times 0.1. `y, (win1, S1) = layer(x, state)`. NumPy, float64, one batch element, with `kh = np.arange(6) // 3` and the module's own outputs taken as inputs: (a) `mixed = in_proj_qkv(x)`, `z = in_proj_z(x)` reshaped to `(6, 256)`, `b = in_proj_b(x)`, `a = in_proj_a(x)`, each as a float64 copy; (b) `conv_in = vstack([window, mixed])` of shape `(4, 1792)`, `conv[c] = sum_j conv_in[j, c] * W[c, j]` with `W = conv1d.weight[:, :, 0]`, then `silu`; (c) split `q = conv[:128].reshape(2, 64)`, `k = conv[128:256].reshape(2, 64)`, `v = conv[256:].reshape(6, 256)`; (d) the normalization of step 6 of the unit with `eps = 1e-6/64`, then `q[kh]` and `k[kh]`; (e) `g = exp(-exp(A_log) * log(1 + exp(a + dt_bias)))` and `beta = 1 / (1 + exp(-b))`; (f) `S = S0 * g[:, None, None]`, `kv = einsum("hvk,hk->hv", S, k)`, `delta = (v - kv) * beta[:, None]`, `S = S + delta[:, :, None] * k[:, None, :]`, `y = einsum("hvk,hk->hv", S, q)`; (g) `n = norm.weight * y / sqrt(mean(y^2, -1) + 1e-6)`, `o = n * silu(z)`. Then `out_proj` of `o` cast to float32 and reshaped to `(1, 1, 1536)` is the module's own call (a black box, as the unit says). Assert `_rel(y, y_np) <= 1e-3`, and also the new window against `conv_in[1:]` and the new state against `S` (`<= 1e-3`).
3. `test_state_shapes_and_dtypes` (AC3, seed 2). `x` `(1, 5, 512)`, state None. Assert output shape `(1, 5, 512)`, window shape `(1, 3, 1792)`, state shape `(1, 6, 256, 64)`, state dtype `mx.float32`; also window dtype `mx.float32` (added).
4. `test_prefill_equals_prefill_plus_decode` (AC4, seed 3). `x` `(1, 6, 512)`. `y6, (w6, s6) = layer(x, None)`; `_, st5 = layer(x[:, :5], None)`; `y1, (w1, s1) = layer(x[:, 5:6], st5)`. Assert `_rel(y1[:, 0], y6[:, 5]) <= 1e-3`, `_rel(s1, s6) <= 1e-3` and `_rel(w1, w6) <= 1e-3` (the window check is added).
5. `test_token_by_token_equals_prefill` (AC5, seed 4). `x` `(1, 70, 512)`. One call `y_all, (w_all, s_all) = layer(x, None)` (chunked path, with a second chunk of 6 tokens after the 64-token chunk). Then 70 calls, each with the state of the previous call, outputs concatenated on axis 1. Assert `_rel` of the outputs, of the state and of the window are each `<= 1e-3` (the state and window checks are added).
6. `test_causal` (AC6, seed 5). `x` `(1, 5, 512)`; `x2` equal to `x` except row 4, which is replaced by a new normal row. `y, _ = layer(x, None)`, `y2, _ = layer(x2, None)`. Assert `max |y[:, :4] - y2[:, :4]| <= 1e-6 * max |y|`, and that row 4 did change, `max |y[:, 4] - y2[:, 4]| > 0` (added, so that the test cannot pass vacuously; OP-8).
7. `test_parameter_names` (AC7). `layer = BonsaiGatedDeltaNet(_config(), 0)` without loading. `names = {f"linear_attn.{n}" for n, _ in tree_flatten(layer.parameters())}` must equal `{f"linear_attn.{n}" for n in EXPECTED}`, where `EXPECTED` is written out in the test: for `m` in `in_proj_qkv`, `in_proj_z`, `out_proj`, the four names `m.weight`, `m.scales`, `m.biases`, `m.signs`; plus `in_proj_a.weight`, `in_proj_b.weight`, `conv1d.weight`, `A_log`, `dt_bias`, `norm.weight`. That is 18 names. The prefix is added by the test (OP-2).
8. `test_filled_state_with_long_input_raises` (AC8, seed 7). `_, st5 = layer(x5, None)` with `x5` `(1, 5, 512)`; `with pytest.raises(ValueError): layer(x5[:, :2], st5)`.

**Step 3. Run the new file.** From `air_llm/`: `T tests/test_bonsai_gdn.py -rs`. Expect `8 passed` and no skip line.

**Step 4. Run the suite.** `T tests -rs`. Expect the baseline of step 0 plus 8 passed, and no new failure. `tests/test_bonsai_package_init.py` must stay green.

**Step 5. Negative controls (not criteria).** Each in its own scratch copy of `air_llm/` under a new empty directory outside the repository; the repository is not edited, and each copy is deleted after its run.
(a) In `_normalize_qk`, give `q` the scale `dk ** -0.5` and `k` the scale `1 / dk`. `test_normalization_matches_numpy` must fail.
(b) In `__call__`, use `conv_in[:, :(self.K - 1)]` as the new window. `test_prefill_equals_prefill_plus_decode` and `test_token_by_token_equals_prefill` must fail.
(c) Pass `b` and `a` swapped to `gated_delta_update`. `test_matches_numpy_single_token` must fail.

**Step 6. Check the tree.** `git status --short` shows, for this unit, only `?? air_llm/airllm/bonsai_mlx/gdn.py` and `?? air_llm/tests/test_bonsai_gdn.py`. `grep -n "mlx_vlm\|bonsai_fixtures\|tiny_pack_dir\|mx.metal\|metal_kernel" air_llm/airllm/bonsai_mlx/gdn.py` prints nothing. `grep -n "mlx_vlm\|bonsai_fixtures\|tiny_pack_dir" air_llm/tests/test_bonsai_gdn.py` prints nothing.

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan or docs file, and no checkbox.

## 5. One test for each acceptance criterion

All eight criteria carry the tag `linux-local`. The tests need no pack, no fixture and no network.

| AC | Test (`T tests/test_bonsai_gdn.py::...`) | Expected | Test is |
|---|---|---|---|
| AC1 | `test_normalization_matches_numpy` | `1 passed`. L2 norms `1` (k) and `1/8` (q) within `1e-3`; NumPy formulas within `1e-5` | new, step 2, item 1 |
| AC2 | `test_matches_numpy_single_token` | `1 passed`. One token with a filled state; output, new window and new state each `<= 1e-3` relative against the NumPy steps 2 to 8 of the unit | new, item 2 |
| AC3 | `test_state_shapes_and_dtypes` | `1 passed`. Window `(1, 3, 1792)` float32; state `(1, 6, 256, 64)` float32; output `(1, 5, 512)` | new, item 3 |
| AC4 | `test_prefill_equals_prefill_plus_decode` | `1 passed`. Position 5 of a 6-token prefill against a 5-token prefill plus one decode call `<= 1e-3`; states `<= 1e-3` | new, item 4 |
| AC5 | `test_token_by_token_equals_prefill` | `1 passed`. 70 tokens in one call (chunked, with a 64 and a 6 chunk) against 70 single-token calls `<= 1e-3` | new, item 5 |
| AC6 | `test_causal` | `1 passed`. Rows 0 to 3 unchanged within `1e-6 * max |y|`; row 4 changed | new, item 6 |
| AC7 | `test_parameter_names` | `1 passed`. Exactly the 18 names under `linear_attn.` | new, item 7 |
| AC8 | `test_filled_state_with_long_input_raises` | `1 passed`. `ValueError` for a filled state with `S = 2` | new, item 8 |

## 6. Agreement with the downstream units and the shared files

**BMX-11 (blocked by BMX-10, so the order is fixed).** BMX-11 imports `BonsaiGatedDeltaNet` (through `block.py`), builds it as `linear_attn`, calls it as `linear_attn(input_layernorm(x), state)` and takes `(out, new_state)`. The attribute names of D2 are the names its `strict=True` load uses (I1), and `A_log` is float32 (D5, D2). The state it stores is the tuple of D12. Its real-pack case passes float16 into the decoder; the input norm returns float32, so the layer sees float32 (finding 7, OP-1).

**BMX-14 (through BMX-11).** `cache.layers[0]` after a 5-token prefill has window `(1, 3, 1792)` and state `(1, 6, 256, 64)` (BMX-14 line 44). Both are the shapes of AC3.

**BMX-19 (parity, tiny pack, CPU).** The reference's GDN window and state (`cache[i][0]`, `cache[i][1]`; V10) have the same orientation as D12: the state `(1, Hv, Dv, Dk)`, and the window holds rows before the convolution, because the reference's `update_window` receives `conv_input` before the conv (C-6, C-7). The parity test compares these, so the layout must not change.

**BMX-09 (done).** This unit passes unit-normalized `k` (D8), which is the input regime of BMX-09's AC3 and AC4 (BMX-09 finding 7). `gated_delta_update` returns `y` in the dtype of `v` for `S > 1` and of `q` for `S = 1`; both are float32 here (BMX-09 D12). The state is float32 in both forms (BMX-09 D8).

**BMX-05 and BMX-06 (`hadamard.py`).** This unit uses `make_linear` only. D6 relies on the packed linear returning the input dtype (BMX-05 OP-2). BMX-06's appended class does not change `make_linear`.

**BMX-23 and BMX-24 (package export).** The two names are module-level in `gdn.py` (D1), so the export resolves and BMX-24's identity check passes once the file exists (C-7). Both merge orders pass (section 3.1).

**BMX-01 (done).** The config fields of D4 exist (C-8). No BMX-01 field is derived here.

**BMX-08 (wave 3, done, merged at 83bf96e).** It created `attention.py` and `tests/test_bonsai_attention.py`; no shared file. Both list each other in `parallel_with`. The two layer types share the same state convention of I6 (a tuple, `None` when empty), and both raise `ValueError` for a filled state with more than one token.

**BMX-04 and LMX-04 (wave 3, parallel).** No shared file. BMX-10 uses neither the loader nor the Llama class.

**BMX-18 (demo gate).** Its closure lists `tests/test_bonsai_gdn.py` (line 39); the file name matches section 3.

**Docs.** `docs/apple-silicon-limitations.md` section 7.3 and the rows B8, B19, N3, N6 and N7 are the sources of D7 to D10 and D12 (C-13).

## 7. Review parts

One part: the plan is two new files and one module.

- **Part 1. The GDN layer and its tests.** Steps 0 to 7, with the eight tests of AC1 to AC8. The reviewer checks that only the two files of section 3 changed; that each AC maps to a test that exists and passes with `-rs` showing no skip; that `gdn.py` imports only `mlx`, `mlx.nn`, `airllm.bonsai_mlx.gated_delta` and `airllm.bonsai_mlx.hadamard`, and defines `BonsaiGatedRMSNorm` and `BonsaiGatedDeltaNet` at module level; that `__call__` raises the `ValueError` before any computation; that `_normalize_qk` uses `1e-6 / Dk` and the two scales; that the window is the last `K - 1` rows; that the module stores no other array (AC7 passes); that the test file uses no fixture, no pack and no network; and that the two controls of step 5 fail as stated.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **OP-1. Input dtype.** The tests use float32 input, as BMX-11 gives. Reason: float32 is the dtype the layer sees in the decoder (finding 7). A float16 call of the layer alone is not tested; the code follows the input dtype, as the reference does.
- **OP-2. The prefix in the name test.** The test adds `linear_attn.` itself. Reason: BMX-11 is downstream and cannot be a blocker of BMX-10.
- **OP-3. Inline config.** The I3 values are copied into `_raw()`. Reason: BMX-02 is not in the blocker closure (although it is merged); importing `bonsai_fixtures` or using `tiny_pack_dir` would add a blocker the unit does not list. The merged BMX-08 test does the same.
- **OP-4. Random parameters through `load_weights`.** Seeded values of the stored dtypes are loaded with `strict=True` (P4). Reason: no pack is needed; the strict load checks the 18 names and the shapes (V8); `A_log` and `dt_bias` are random, so `g` matters in AC2.
- **OP-5. Filled state in AC2.** The one token is passed with a random state. Reason: from a zero state the output does not depend on `g` or on the window (finding 4). The criterion says "one token" and does not forbid a state; I6 allows a filled state with `S = 1`.
- **OP-6. `_normalize_qk` is a private function.** It is not in `_EXPORTS`. Reason: the unit allows "a small exposed helper"; a test through the layer with patched projections would need stubs for the packed modules.
- **OP-7. Relative error and extra checks.** Relative error is `max |a - ref| / max |ref|`, as in BMX-09 OP-11. The states and windows are compared in AC2, AC4 and AC5 in addition to the outputs. Reason: the unit does not define the measure; the state and window are what BMX-11 and BMX-14 keep.
- **OP-8. Causal tolerance.** `1e-6 * max |y|`, and a check that row 4 changed. Reason: the unit gives no tolerance; BMX-08's AC4 uses `1e-6` absolute.
- **OP-9. Placeholder values.** `A_log` is zeros, `dt_bias` ones, the norm weight ones, as the unit says. The reference draws `A_log` at random (C-6). Reason: the pack overwrites every value before use (BMX-11's strict load); no test depends on the defaults.
- **OP-10. Window dtype.** `mixed.dtype` (the unit's text) rather than `x.dtype` (the reference). Reason: the same value here, because the packed projection returns the input dtype (V3, BMX-05 OP-2).
- **OP-11. No batch check in the layer.** `B` comes from the shape. Reason: the unit lists only the `S != 1` error. Batch 1 is enforced one level up (BMX-14, OP10).
- **OP-12. No compile, no Metal.** As in BMX-09 (its OP-1) and OP3. The reference compiles `_precise_swiglu`; the port does not. Speed is DAM-04's question.

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit and its one committed change (C-1); the blockers (C-2); the tree (C-3); the package export (C-4); the ownership of the shared files (C-5); the reference ranges (C-6); the BMX-24 export test (C-7); the config fields and optional `layer_types` (C-8); the merged `gated_delta.py` signatures (C-9); the pack layout and the packed-module count (C-10); the downstream units (C-11); the parallel and blocking symmetry (C-12); the docs (C-13); the decision log (C-14); the test style (C-15); and the probes P1 (inline config), P2 (parameter lists, conv shape, dtype of `mx.zeros`), P3 (packed linear dtype, dense shape) and P4 (the section 4 code against the eight test computations, the strict load, the causal check, the run time and the `rms_norm` dtype).

Assumed or not run: the negative controls of step 5 (A-1); the run time on the Apple host (A-2).
