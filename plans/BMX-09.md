---
id: BMX-09
title: "Gated delta recurrence: compute_g_beta, step, sequential and chunked forms, and the dispatch"
unit: units/BMX-09-gated-delta-recurrence.md
module: bonsai-mlx
phase: phase:layers
milestone: M3
based_on: 423f9b1
status: planned
---

# BMX-09 — Plan: Gated delta recurrence

This plan implements `units/BMX-09-gated-delta-recurrence.md`. It creates exactly two files: `air_llm/airllm/bonsai_mlx/gated_delta.py` (the five names of the `gated_delta.py` row, `modules/bonsai-mlx.md` line 65) and `air_llm/tests/test_bonsai_gated_delta.py` (seven tests, one per acceptance criterion). No other file changes. The package already maps the five names (BMX-23), so BMX-09 adds no export.

Seven findings come first. None changes the unit text. Section 8 settles each one, and the open points.

1. **The reference also compiles the step.** `gated_delta.py` line 253 has `@mx.compile` on `_gated_delta_step_ops`, besides `compute_g` (line 407) and `_compute_g_beta` (line 412). The unit names only line 407. The port compiles none of them, as the unit's last Decisions bullet says (OP-1).
2. **The chunked port must keep its return.** The unit ports lines 434 to 513 and drops the `mx.async_eval` block (514 to 524). The function ends at line 525 with `return Y, S`, which the port keeps (OP-2).
3. **Criterion 5 cannot tell the two dtype rules apart.** It gives float16 to every input. The chunked form returns the dtype of `v` and the sequential form the dtype of `q`, and both are float16 there. The test adds a case with a float32 `v` (OP-3).
4. **The chunked form clips g at 1e-6, the sequential form does not.** A probe (P-A) shows that the clip changes the outputs by less than 2e-6 for g down to 1e-7. The tests draw g in [0.01, 1] (OP-4).
5. **The head repeat happens once, inside the two forms.** `gated_delta_update` passes `q` and `k` with Hk heads unchanged, as BMX-10 supplies them (`units/BMX-10-gdn-layer.md` step 7). Each form repeats them once (OP-5).
6. **Criterion 1 checks only the output.** The test also checks the state, because the state is what BMX-10 keeps between calls (OP-6).
7. **Criteria 1 and 2 need unit-norm `k`.** With standard-normal `k` (`|k|^2` about `Dk` = 8), the factor `1 - beta |k|^2` of the delta rule reaches -7 per step, the values grow to a few hundred over 7 steps, and the float32 error passes the absolute bound of `1e-5` (probe P-D: up to 5.4e-5). With `k` L2-normalized over `Dk`, as BMX-10 supplies it (N7), the error is below 1.1e-6. The tests of AC1 and AC2 normalize `k` (OP-12).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Five public names at module level, with the signatures of the unit's Scope: `compute_g_beta(A_log, a, b, dt_bias)`, `gated_delta_step(q, k, v, g, beta, state)`, `gated_delta_sequential(q, k, v, g, beta, state=None)`, `gated_delta_chunked(q, k, v, g, beta, state, chunk=64)`, `gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None)`. The helper `_invert_unit_lower` is private. | Unit Scope; `modules/bonsai-mlx.md` line 65; `air_llm/airllm/bonsai_mlx/__init__.py` lines 26 to 31 (`_EXPORTS`, `gated_delta` block) | CHECKED (C-4) |
| D2 | Step: the five steps of the unit, which are the reference body at lines 277 to 295 without the mask (lines 292 to 294). The decay is the `g.ndim == 2` branch only (lines 279 and 280). Output cast to `q.dtype` (line 295). | `gated_delta.py` lines 277 to 295; `docs/apple-silicon-limitations.md` section 7.3 (lines 181 to 189) | CHECKED (read) |
| D3 | Sequential: float32 zero state when `state` is None (lines 384 and 385); `mx.repeat(·, Hv // Hk, -2)` on q and k when the factor is above 1 (lines 387 to 389); loop over t with the step; stack on axis 1 (lines 391 to 404). | `gated_delta.py` lines 382 to 404 | CHECKED (read) |
| D4 | `compute_g_beta`: `g = exp(-exp(A_log.astype(float32)) * softplus(a + dt_bias))`, `beta = sigmoid(b)`. The softplus is `nn.softplus` of `mlx.nn`, as line 409 uses. | Unit Decisions bullet 1; `gated_delta.py` lines 408 to 414; N6 | CHECKED (read; P-B shows `nn.softplus` exists) |
| D5 | Chunked: `_invert_unit_lower` (lines 417 to 431) and the chunked body (lines 434 to 513). Dropped: the mask parameter and its branch (451 to 454) and the `mx.async_eval` block (514 to 524). Kept: the head repeat (447 to 449), the padding (456 to 464), the clip of g to [1e-6, 1] (475), the cast of the output to `v.dtype` (513), and `return Y, S` (525). The parameter `C` is named `chunk`. | Unit Decisions bullet 2; `gated_delta.py` lines 417 to 525 | CHECKED (read; V9 and P-A) |
| D6 | Dispatch of `gated_delta_update`: compute g and beta; float32 zero state when None, with `Dk` from `q` and `Hv`, `Dv` from `v` (lines 582 to 585); `gated_delta_chunked` when `q.shape[1] > 1`, else `gated_delta_sequential` (the branch at lines 592 to 594, which the reference takes when its Metal test at line 587 is false). The `g.ndim == 3` test of line 592 is dropped, because `g` is `(B, T, Hv)` here. | Unit Decisions bullet 5; `gated_delta.py` lines 581 to 594 | CHECKED (read) |
| D7 | Value head `h` uses key head `h // (Hv // Hk)`, by `mx.repeat` on the head axis. Real pack: Hk 16, Hv 48, so the factor is 3. | B19; `gated_delta.py` lines 387 to 389 and 447 to 449; unit Decisions bullet 3 | CHECKED for the pack sizes (P-C); `mx.repeat(mx.arange(2), 3, 0)` gives `[0, 0, 0, 1, 1, 1]` (P-D) |
| D8 | State is float32 with shape `(B, Hv, Dv, Dk)`. Real pack: `[1, 48, 128, 128]` per GDN layer. | N3; `gated_delta.py` lines 384, 385, 497 to 501, 582 to 585 | CHECKED (read; P-C) |
| D9 | `A_log` is cast to float32 inside `compute_g_beta`. Its stored dtype is F32 (P-C). | N6; `gated_delta.py` line 409 | CHECKED |
| D10 | No `mx.compile` in the file. | Unit Decisions last bullet; reference decorators at lines 253, 407, 412 (finding 1) | Unit text; finding 1 |
| D11 | No Metal code. Not ported: the Metal kernels at lines 17 to 252, 298 to 356 and 598 to 696, and the intermediate-state functions at lines 698 to 798. The file contains neither `mx.metal` nor `metal_kernel`, comments included. | OP3 (`plans/DECISIONS.md` line 19); `modules/bonsai-mlx.md` line 303; unit Out of scope | CHECKED (line ranges read, C-7) |
| D12 | Output dtype: `gated_delta_step` and `gated_delta_sequential` give `q.dtype`; `gated_delta_chunked` gives `v.dtype`. The state is float32 in all forms. | Unit criterion 5; `gated_delta.py` lines 295 and 513 | Unit text; CHECKED (read) |
| D13 | Not ported (out of scope): the mask arguments; vectorized gating (`g.ndim == 4`, and the `ndim` branches of lines 279 to 284 other than the 2-d one); the `cache`, `state_steps` and `use_kernel` arguments of `gated_delta_update` (lines 528 to 545). | Unit Out of scope; `modules/bonsai-mlx.md` line 303 | Unit text |
| D14 | Shared file: `air_llm/airllm/bonsai_mlx/__init__.py` has one owner, BMX-23. BMX-09 does not change it. | `plans/DECISIONS.md` Navigator entry "Shared file", line 55; `units/README.md` "Files that more than one unit changes" | CHECKED (C-4) |
| D15 | The tests are `linux-local`: no pack, no `tiny_pack_dir`, no network, no write into the repository. The file imports neither `mlx_vlm` nor `bonsai_fixtures`. | `units/README.md` tag table (lines 74 to 80); module Testing principles (lines 307 to 314); module line 7 | Module text |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** Unit history. `git diff e725026 HEAD -- units/BMX-09-gated-delta-recurrence.md` shows three committed changes: `blocked_by` gained BMX-23; `parallel_with` is wave 2 without BMX-09 (`units/README.md` line 149); the `__init__.py` line was removed from **Files**. The file has no revision note. The change of **Files** follows the Navigator entry "Shared file" (`plans/DECISIONS.md` line 55).
- **C-2** Blockers are done: BMX-23 and MXP-01 (`status: done` in `plans/BMX-23.md` and `plans/MXP-01.md`). `plans/QUEUE.md` row 10 lists BMX-09 as available.
- **C-3** Tree at HEAD `423f9b1` (BMX-07 merged at `c5d0334`, done at `0a97ac0`): `air_llm/airllm/bonsai_mlx/` holds `__init__.py`, `config.py`, `hadamard.py`, `keymap.py`, `loader.py` and `rope.py`. There is no `gated_delta.py` and no `test_bonsai_gated_delta.py`.
- **C-4** `air_llm/airllm/bonsai_mlx/__init__.py` (read in full): `_EXPORTS` maps the five names to `"gated_delta"` (lines 27 to 31). `__getattr__` imports the submodule on access and returns the attribute of that module.
- **C-5** `units/BMX-24-package-exports-resolve.md` (blocked by BMX-23 and BMX-06, not merged) appends one test to `tests/test_bonsai_package_init.py`. It checks identity only for a submodule whose file exists. Both merge orders are safe if the five names are module-level objects of `gated_delta.py` (section 6).
- **C-6** `air_llm/tests/conftest.py` (read): on darwin without MLX, `modules_to_ignore` drops every `test_*.py` with a top-level `from airllm` or `import airllm` line. The new test has such a line, so it runs on Linux and is ignored on a Mac without MLX.
- **C-7** Reference `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/models/qwen3_5/gated_delta.py` (798 lines, read by ranges). Map: 17 `_make_gated_delta_kernel` (Metal); 122 `_make_gated_delta_packed_kernel`; 244 to 250 kernel instances; 253 `@mx.compile` on `_gated_delta_step_ops` (body 277 to 295); 298 `gated_delta_kernel` (Metal dispatch); 359 `gated_delta_ops` (body 382 to 404); 407 and 412 `@partial(mx.compile, shapeless=True)` on `compute_g` (408 to 409) and `_compute_g_beta` (413 to 414); 417 `_invert_unit_lower`; 434 `gated_delta_chunked` (mask 451 to 454, padding 456 to 464, clip 475, `try` with `mx.async_eval` 520 to 524, `return Y, S` 525); 528 `gated_delta_update` (cache and `state_steps` 543 to 580, dispatch 581 to 594, Metal return 595); 598 to 696 Metal kernels with states; 698 `_gated_delta_with_states_ops`; 741 `gated_delta_update_with_states`. Every range in the unit matches. The only omission is the decorator at line 253 (finding 1).
- **C-8** Callers and consumers. BMX-10 (read in full): step 7 is `out, rec = gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=...)`. Its inputs are `q` and `k` `(B, S, Hk, Dk)` after its normalization, `v` `(B, S, Hv, Dv)`, `a` and `b` `(B, S, Hv)`. Its tests use the tiny-pack sizes (`rec` `(1, 6, 256, 64)`). BMX-11 and BMX-14 do not name this module (grep). BMX-19 line 36 says the reference takes its chunked path on CPU too (V9). BMX-20 line 42 names "the chunked ops path (BMX-09)". DAM-04 line 32 states the OP3 rule. BMX-18 line 39 lists `tests/test_bonsai_gated_delta.py` in its closure.
- **C-9** Other plans. `plans/BMX-07.md` (`status: done`, merged at `c5d0334`) changed `rope.py` and `test_bonsai_rope.py` only. No plan in `plans/` other than this one has `status: draft` or `status: planned` (grep). `plans/BMX-05.md` (done) is the structure example. `plans/BMX-06.md` (done) changes `hadamard.py` and `test_bonsai_hadamard.py` only. No plan or unit other than BMX-23 (export table) and BMX-18 (closure) names `gated_delta.py` or `test_bonsai_gated_delta.py` (grep of `plans/` and `units/`).
- **C-10** Symmetry. BMX-01, BMX-03, BMX-05, BMX-07, BMX-12, LMX-03 and MTC-04 each list BMX-09 in `parallel_with` (grep). BMX-10 lists BMX-09 in `blocked_by`, and BMX-09's `unblocks` is BMX-10. No unit lists BMX-09 in `blocked_by`.
- **C-11** Docs. `docs/apple-silicon-limitations.md` section 7.3 and rows B19, N3, N4, N6 and N7 (lines 169 to 193) read: the five steps and the decay formula match the unit. `docs/apple-silicon-review.md` has no GDN content (a grep for the GDN terms hits nothing relevant).
- **C-12** Pack, header only. The 8.6 GB weight file was not read: only the first 8 bytes and the JSON header of `model.safetensors`. `config.json` `text_config`: `linear_num_key_heads` 16, `linear_num_value_heads` 48, `linear_key_head_dim` 128, `linear_value_head_dim` 128, `linear_conv_kernel_dim` 4, `full_attention_interval` 4, `num_hidden_layers` 64, `eos_token_id` 248044. Layer 0 `linear_attn`: `A_log` F32 `[48]`; `dt_bias` F32 `[48]`; `in_proj_a.weight` and `in_proj_b.weight` F32 `[48, 5120]`; `conv1d.weight` F32 `[10240, 4, 1]`; `norm.weight` F32 `[128]`; `in_proj_qkv.weight` U32 `[10240, 320]`. These agree with I1 and V15.
- **P-A** Probe, run in `/tmp` with `python -I` and `PYTHONDONTWRITEBYTECODE=1` in the venv `$HOME/.venvs/airllm-bonsai`. The reference file was loaded by path; nothing was written to the repository. Reference `gated_delta_chunked` against `gated_delta_ops`, with T = 150, Hk = 2, Hv = 6, Dk = 64, Dv = 128, unit-norm q and k, zero state. With g uniform in [0.5, 1]: max |y difference| 5.1e-7 and max |state difference| 1.5e-7. With g in [1e-3, 1]: 3.2e-6 and 4.8e-7. With g in [1e-7, 1]: 1.9e-6 and 3.6e-7. Max |y| is about 0.9. The probe covers the reference, not this port.
- **P-B** The same venv: `mlx.nn` has `softplus` and `silu`; the default device is `Device(cpu, 0)`; `mx.__version__` is 0.32.5.
- **P-C** The pack values of C-12 and the head counts of D7 and D8 are the inputs of the tiny-pack tests (I3), which use Hk 2, Hv 6, Dk 64, Dv 256.
- **P-D** Probe (revision; `/tmp`, `python -I`, same venv): the five steps in MLX float32 against the float64 NumPy helper of step 2, at the sizes of AC1 and AC2, five seeds each. Standard-normal `k`: AC1 error up to 3.5e-6 (max |y| up to 34); AC2 error up to 5.4e-5 (max |y| up to 243), above the `1e-5` bound. L2-normalized `k`: AC1 up to 7.6e-7, AC2 up to 1.1e-6. `mx.repeat(mx.arange(2), 3, 0)` is `[0, 0, 0, 1, 1, 1]`.
- **P-E** Probe (revision; reference loaded by path, same venv): the exact inputs of AC3 (seed `T`, tiny-pack sizes, unit-norm `k`, g in [0.01, 1], initial state 0.1 times normal): relative error of chunked against sequential at most 1.8e-6 on `y` and 1.1e-6 on the state over the five `T`. The inputs of AC4 (seed 2, `use_kernel=False`): 1.3e-6 on the state and 6.4e-7 on the last 20 outputs. Dtypes: `g` float32 and `beta` float16 for float16 `a`, `b`; chunked with float32 `v` and float16 `q`, `k` gives `y` float32, sequential gives float16; the state is float32 in all cases.
- **P-F** `mx.array` of a float64 NumPy array is float32 in this venv, so the tests' inputs are float32 unless cast.

### 2.2 Assumed (not run)

- **A-1** The port matches the reference to the criteria's tolerances. P-A and P-E tested the reference only. The tests of this unit decide.
- **A-2** `from airllm.bonsai_mlx import gated_delta as gd` reaches the submodule. `gated_delta` is not a key of `_EXPORTS`, so `__getattr__` raises `AttributeError` and Python imports the submodule (the same rule as BMX-05 A-1).
- **A-3** Float32 errors against float64 NumPy references are about 1e-7 for values of order 1. The tolerances of 1e-5 and 1e-6 leave room. Estimate.
- **A-4** The chunked and sequential forms at `Dk` 64 and `Dv` 256 with T up to 150 take seconds on CPU. Estimate.
- **A-5** On a Mac with MLX the tests would use the default device, which is Metal. No criterion runs there (OP-9).

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/gated_delta.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_gated_delta.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it, and it already maps the five names), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `air_llm/tests/test_bonsai_package_init.py` (BMX-24 appends later), the other files of `bonsai_mlx/`, everything in `airllm/` outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/` and `plans/` (except this plan, which the orchestrator commits).

## 4. Procedure

The implementer works in the tree of `unit/BMX-09`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` with no deselect. Record the passed, failed and skipped counts.

**Step 1. `air_llm/airllm/bonsai_mlx/gated_delta.py`.** Imports: `import mlx.core as mx` and `from mlx import nn`, and nothing else. Order in the file: `compute_g_beta`, `gated_delta_step`, `gated_delta_sequential`, `_invert_unit_lower`, `gated_delta_chunked`, `gated_delta_update`. The rules are D2 to D6 and D10 to D13. Two functions are fixed here:

```python
def compute_g_beta(A_log, a, b, dt_bias):
    g = mx.exp(-mx.exp(A_log.astype(mx.float32)) * nn.softplus(a + dt_bias))
    return g, mx.sigmoid(b)


def gated_delta_update(q, k, v, a, b, A_log, dt_bias, state=None):
    g, beta = compute_g_beta(A_log, a, b, dt_bias)
    if state is None:
        B, _, _, Dk = q.shape
        Hv, Dv = v.shape[-2:]
        state = mx.zeros((B, Hv, Dv, Dk), dtype=mx.float32)
    if q.shape[1] > 1:
        return gated_delta_chunked(q, k, v, g, beta, state)
    return gated_delta_sequential(q, k, v, g, beta, state)
```

The head repeat is inside `gated_delta_sequential` and `gated_delta_chunked`, and `gated_delta_update` passes `q` and `k` unchanged (finding 5). `gated_delta_chunked` ends with `return Y, S` (finding 2). The module's docstring must not contain `mx.metal` or `metal_kernel`.

**Step 2. `air_llm/tests/test_bonsai_gated_delta.py`.** Imports: `numpy as np`, `pytest`, `mlx.core as mx`, and `from airllm.bonsai_mlx import gated_delta as gd`. Inputs are drawn in float64 and passed with `mx.array(x.astype(np.float32))` unless a test names another dtype (P-F). Two NumPy helpers come first, written from the formulas of the unit in float64 with explicit einsum indices, so that the state orientation is visible:

```python
def _step_np(q, k, v, g, beta, S):   # one batch element: q, k (Hv, Dk); v (Hv, Dv); g, beta (Hv,); S (Hv, Dv, Dk)
    S = S * g[:, None, None]                          # step 1
    kv = np.einsum("hvk,hk->hv", S, k)                # step 2
    delta = (v - kv) * beta[:, None]                  # step 3
    S = S + np.einsum("hv,hk->hvk", delta, k)         # step 4
    y = np.einsum("hvk,hk->hv", S, q)                 # step 5
    return y, S


def _g_beta_np(A_log, a, b, dt_bias):                 # float64
    A, x, bb, d = (np.asarray(z, dtype=np.float64) for z in (A_log, a, b, dt_bias))
    return np.exp(-np.exp(A) * np.logaddexp(0.0, x + d)), 1.0 / (1.0 + np.exp(-bb))
```

The seven tests, in criterion order. Each draws its inputs from `np.random.default_rng(<seed>)`, so no test depends on another. No test uses a pack, a fixture or the network.

- `test_step_matches_numpy` (AC1). Seed 0. `B=1, Hv=6, Dk=8, Dv=16`. `q` standard normal `(1, 6, 8)`; `k` standard normal `(1, 6, 8)`, L2-normalized over `Dk` for each head (finding 7, OP-12); `v` standard normal `(1, 6, 16)`; `g` uniform [0.5, 1] `(1, 6)`; `beta` uniform [0, 1] `(1, 6)`; `S` standard normal `(1, 6, 16, 8)`. Assert the output shapes, `max |y - y_np| <= 1e-5` and `max |S_new - S_np| <= 1e-5` (OP-6).
- `test_sequential_matches_numpy_loop` (AC2). Seed 1. `B=1, T=7, Hk=2, Hv=6, Dk=8, Dv=16`. Inputs as in AC1 (unit-norm `k`) with `q`, `k` `(1, 7, 2, 8)`, `v` `(1, 7, 6, 16)`, `g` and `beta` `(1, 7, 6)`, and no initial state (the float32 zero state of `state=None`; the NumPy loop starts from zeros). The NumPy loop takes, for value head `h`, the key head `kh = h // 3` written as `np.arange(Hv) // 3` (not `np.repeat`). Assert `y.shape == (1, 7, 6, 16)` and `max |y - y_np| <= 1e-5`.
- `test_chunked_equals_sequential` (AC3). Parametrized over `T` in `(2, 5, 64, 65, 150)`; seed `T`. `B=1, Hk=2, Hv=6, Dk=64, Dv=256` (the tiny-pack sizes, I3). `q` standard normal; `k` standard normal, L2-normalized over `Dk` for each token and head; `v` standard normal; `g` uniform [0.01, 1]; `beta` uniform [0, 1]; the initial state standard normal times 0.1, passed to both forms. Assert `max |y_chunked - y_seq| <= 1e-4 * max |y_seq|` and `max |S_chunked - S_seq| <= 1e-4 * max |S_seq|` (OP-11).
- `test_state_carries_over` (AC4). Seed 2. `B=1, Hk=2, Hv=6, Dk=64, Dv=256, T=120`. `q` standard normal; `k` L2-normalized as in AC3; `v`, `a`, `b` standard normal `(1, 120, ·, ·)`; `A_log` and `dt_bias` uniform [-1, 1] `(6,)`. Call once with 120 tokens (`y_all`, `S_all`). Call with the first 100 tokens, then one call per token for tokens 100 to 119, passing the state each time. Assert `max |S_split - S_all| <= 1e-4 * max |S_all|` and `max |y_tail - y_all[:, 100:]| <= 1e-4 * max |y_all[:, 100:]|`.
- `test_dtypes` (AC5). Seed 3. `B=1, T=5, Hk=2, Hv=6, Dk=8, Dv=16`. `q`, `k`, `v`, `a`, `b` float16; `A_log` and `dt_bias` float32. Assert: `g` from `compute_g_beta` is float32; `gated_delta_sequential` gives `y` float16 (the dtype of `q`) and a float32 state; `gated_delta_chunked` with a float32 zero state gives `y` float16 (the dtype of `v`) and a float32 state; `gated_delta_update` gives the same at T = 5, and at T = 1 (the first token only) gives `y` float16 and a float32 state. Then, as the added case of OP-3, the same inputs with `v` cast to float32: `gated_delta_chunked` gives `y` float32 and `gated_delta_sequential` gives `y` float16.
- `test_g_beta_formula` (AC6). Seed 4. `a`, `b` standard normal `(2, 5, 6)`; `A_log`, `dt_bias` standard normal `(6,)`; all float32. Assert `g.dtype == mx.float32`, the shapes, and `max |g - g_np| <= 1e-6` and `max |beta - beta_np| <= 1e-6`.
- `test_no_metal_api` (AC7). `text = Path(gd.__file__).read_text(encoding="utf-8")`. Assert `"metal_kernel" not in text` and `"mx.metal" not in text`.

**Step 3. Run the new file.** From `air_llm/`: `T tests/test_bonsai_gated_delta.py -rs`. Expect `11 passed` (six tests, and five cases of the parametrized AC3) and no skip line.

**Step 4. Run the suite.** `T tests -rs`. Expect the baseline of step 0 plus 11 passed, and no new failure. The package-init tests of BMX-23 stay green, because the five names resolve.

**Step 5. Negative controls (not criteria).** In a scratch copy of `air_llm/` under `/tmp`, two edits, each run on its own: (a) in `gated_delta_step`, contract step 5 with `k` instead of `q`; `test_step_matches_numpy` must fail. (b) In `gated_delta_sequential`, replace `mx.repeat(·, rf, -2)` with `mx.tile(·, (1, 1, rf, 1))`, which maps value head `h` to key head `h % Hk`; `test_sequential_matches_numpy_loop` must fail. Delete the copy. The repository is not touched.

**Step 6. Check the tree.** `git status --short` shows, for this unit, only `?? air_llm/airllm/bonsai_mlx/gated_delta.py` and `?? air_llm/tests/test_bonsai_gated_delta.py`; other agents' files are not staged. Then `grep -n "mlx_vlm\|bonsai_fixtures\|mx.metal\|metal_kernel" air_llm/airllm/bonsai_mlx/gated_delta.py` prints nothing, and `grep -n "mlx_vlm\|bonsai_fixtures" air_llm/tests/test_bonsai_gated_delta.py` prints nothing. The test file contains `mx.metal` and `metal_kernel` as the strings of AC7, so it is not part of the second grep.

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan or docs file, and changes no checkbox.

## 5. One test for each acceptance criterion

The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_step_matches_numpy` | `1 passed`. Output error `<= 1e-5`; state error `<= 1e-5` (added, OP-6); the output shape `(1, 6, 16)` | new, step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_sequential_matches_numpy_loop` | `1 passed`. Error `<= 1e-5` over T = 7 with the head map `h // 3` | new |
| AC3 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_chunked_equals_sequential` (5 cases, one per T) | 5 passed. Relative error `<= 1e-4` on `y` and on the state (OP-11) | new |
| AC4 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_state_carries_over` | `1 passed`. Final state and the last 20 outputs agree `<= 1e-4` relative | new |
| AC5 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_dtypes` | `1 passed`. Float16 inputs: state float32, `g` float32, `y` of the dtype of `q` (sequential, T = 1) or of `v` (chunked, T = 5); plus the float32-`v` case (OP-3) | new |
| AC6 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_g_beta_formula` | `1 passed`. `g` and `beta` `<= 1e-6` against the float64 formulas; `g` float32 | new |
| AC7 | `linux-local` | `T tests/test_bonsai_gated_delta.py::test_no_metal_api` | `1 passed`. Neither `metal_kernel` nor `mx.metal` in `gated_delta.py` | new |

Run with `-rs`, so a skip prints its reason. The seven tests need no pack, no network and no `tiny_pack_dir`. They pass on Linux with `mlx[cpu]` (V1).

## 6. Agreement with the downstream units and the shared files

**`air_llm/airllm/bonsai_mlx/gated_delta.py`: no other unit changes it.** BMX-10 imports it and no unit after BMX-10 does so directly.

**BMX-10 (blocked by BMX-09, so the order is fixed).** BMX-10 calls only `gated_delta_update`, in its step 7. The call and the returns agree: `q` and `k` with Hk heads, `v` with Hv heads, `a` and `b` `(B, S, Hv)`; the return is `(y, state)` with `y` of shape `(B, S, Hv, Dv)`, which BMX-10 passes to its gated norm, and a float32 state `(B, Hv, Dv, Dk)`, which BMX-10 keeps as `rec` (`(1, 6, 256, 64)` for the tiny pack). BMX-10 supplies unit-norm `k` (its step 6, N7), which is the input regime of AC3. BMX-10's `test_token_by_token_equals_prefill` (70 tokens chunked against one token at a time) depends on AC3 and AC4 holding. BMX-09 needs nothing from BMX-10.

**BMX-11, BMX-14 and BMX-15.** They do not import this module (grep). They reach it through BMX-10.

**BMX-19 (parity with mlx-vlm on the tiny pack, CPU).** The reference takes the same branches on CPU: chunked for T > 1 and sequential for T = 1 (`gated_delta.py` lines 587 to 594 with the Metal test false). BMX-19's bar is on logits and does not name this module.

**BMX-20 (real-pack check, Mac) and DAM-04 (speed).** BMX-20 names the chunked ops path of this unit (its line 42) and needs no change. DAM-04 applies the OP3 rule, which asks for a later unit that ports the Metal kernel only if this path is too slow. No change here.

**BMX-18 (demo gate).** Its closure lists `tests/test_bonsai_gated_delta.py` (line 39). The name matches section 3.

**BMX-23 (done) and BMX-24 (not merged): the shared file and the export test.** BMX-23 changed `air_llm/airllm/bonsai_mlx/__init__.py` and maps the five names to `gated_delta` (lines 26 to 31). BMX-09 does not change that file. BMX-24 appends one test to `tests/test_bonsai_package_init.py`, which compares each mapped name with the submodule's object when the submodule file exists. Both merge orders pass. Before BMX-09 merges, that test skips `gated_delta`. After it merges, the test passes, because each name is a module-level object of `gated_delta.py` and the package's `__getattr__` returns that same object. The plan therefore requires the five names to be defined at module level under those names.

**Units in the same wave** (`parallel_with`: BMX-01, BMX-03, BMX-05, BMX-07, BMX-12, LMX-03, MTC-04). None changes `gated_delta.py` or the test file (grep), so no file is shared with BMX-09. BMX-07's merged change (`rope.py` and its test) and BMX-05's merged change (`hadamard.py`) do not touch this unit's files either.

## 7. Review parts

One part: the plan is small (two new files, one module).

- **Part 1. The recurrence and its tests.** Steps 0 to 7, with the seven tests of AC1 to AC7 (`test_step_matches_numpy`, `test_sequential_matches_numpy_loop`, `test_chunked_equals_sequential`, `test_state_carries_over`, `test_dtypes`, `test_g_beta_formula`, `test_no_metal_api`). The reviewer checks that only the two files of section 3 changed; that each AC maps to a test that exists and passes with `-rs` showing no skip; that `gated_delta.py` imports neither `mlx_vlm`, `airllm` nor `bonsai_fixtures`, and contains neither `mx.metal` nor `metal_kernel`; that `gated_delta_update` does not repeat heads and the two forms repeat them once each; that `gated_delta_chunked` ends with `return Y, S`; that the dtype test includes the float32-`v` case (OP-3); that AC1 and AC2 use unit-norm `k` (OP-12); and that the two negative controls of step 5 fail as stated.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **OP-1. No compile.** The reference compiles `_gated_delta_step_ops` (line 253), `compute_g` (407) and `_compute_g_beta` (412). The port compiles none of them, as the unit says for `compute_g`. Speed is DAM-04's question (OP3). Reason: the unit's decision, and a compiled step adds a graph-capture risk that the Linux tests cannot see.
- **OP-2. Chunked return.** `gated_delta_chunked` ends with `return Y, S` (line 525). Reason: the unit's port range stops at line 513, which would drop the return.
- **OP-3. Dtype case with float32 `v`.** Criterion 5 gives float16 to every input, and then the chunked and sequential dtype rules cannot be told apart. The test adds a case with a float32 `v` and float16 `q` and `k`. Reason: with one dtype the criterion is satisfied by either rule.
- **OP-4. Range of g in the tests.** g is drawn in [0.01, 1] (AC3, AC4). The chunked form clips g at 1e-6 (line 475) and the sequential form does not. P-A shows a difference of 1.9e-6 for g down to 1e-7, far below the 1e-4 relative bound. The clip stays in the port. Reason: a faithful port, and evidence that the tests do not depend on it.
- **OP-5. Head repeat once, inside the forms.** `gated_delta_update` passes `q` and `k` unchanged. `gated_delta_sequential` and `gated_delta_chunked` each repeat with `mx.repeat(·, Hv // Hk, -2)` when the factor is above 1 (lines 387 to 389 and 447 to 449). Reason: BMX-10 passes Hk heads, and one repeat per form avoids a double repeat.
- **OP-6. State check in AC1.** Criterion 1 checks only the output. The test also checks the state, which BMX-10 keeps between calls. Reason: a state error would otherwise show up only in AC4 or in BMX-10.
- **OP-7. Test sizes.** AC1 and AC2 use the unit's sizes. AC3 and AC4 use the tiny-pack sizes of I3 (Hk 2, Hv 6, Dk 64, Dv 256), so the chunked form runs at the head width of BMX-10's tests. AC5 uses `T` 5, `Dk` 8 and `Dv` 16. Reason: the tiny-pack sizes are the ones used downstream, and the cost on CPU is small (A-4).
- **OP-8. No `ValueError`.** The unit lists no error case. The reference's error for an unsupported gating shape (line 284) belongs to vectorized gating, which is out of scope (D13). Reason: no criterion and no caller passes another shape; BMX-10 fixes the shapes.
- **OP-9. Device.** The tests pass no device argument, as BMX-05 does (its OP-9). On a Mac with MLX they would run on Metal. `units/README.md` assumption A2 covers that. No criterion runs on the host.
- **OP-10. Private helper.** `_invert_unit_lower` is private and not in `_EXPORTS`, so the package file is unaffected. Reason: the unit's public list has five names.
- **OP-11. Relative error.** In AC3 and AC4, "relative" means `max |a - b| / max |ref|`, where `ref` is the sequential form (AC3) or the single 120-token call (AC4). Reason: the unit does not define it.
- **OP-12. Unit-norm `k` in AC1 and AC2.** Finding 7 and P-D. The unit's criteria 1 and 2 do not state the distribution of `k`; unit-norm `k` is the regime of AC3 and of BMX-10 (N7), and keeps the float32 error far below `1e-5`. `q` stays standard normal, so a test that swaps `q` and `k` still fails (step 5 (a)).

## 9. Summary of checked and assumed

Checked by reading, grep or probe: the unit and its committed change (C-1); the blockers (C-2); the tree (C-3); the package file (C-4); BMX-24 (C-5); the conftest guard (C-6); the reference line map (C-7); the callers and downstream units (C-8); the other plans (C-9); the parallel and blocking symmetry (C-10); the docs (C-11); the pack's header and config (C-12); the probes P-A (reference chunked against sequential, with g down to 1e-7), P-B (`nn.softplus` exists in the venv; mlx 0.32.5), P-D (float32 error at the AC1 and AC2 sizes; the `mx.repeat` mapping), P-E (the reference on the exact inputs of AC3, AC4 and the dtype cases) and P-F (float64 NumPy becomes float32).

Assumed or not run: the port against the tolerances (A-1); the submodule import through the lazy package (A-2); the float32 error estimates (A-3); the run time (A-4); the device on a Mac (A-5).
