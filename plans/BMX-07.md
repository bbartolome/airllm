---
id: BMX-07
title: "Partial RoPE: rope_inv_freq and apply_partial_rope on the first rotary_dim dims of each head"
unit: units/BMX-07-partial-rope.md
module: bonsai-mlx
phase: phase:layers
milestone: M3
based_on: c70f8d6
status: planned
---

# BMX-07 — Plan: Partial RoPE

This plan implements `units/BMX-07-partial-rope.md`. It creates exactly two files: `air_llm/airllm/bonsai_mlx/rope.py` (the two names of the `rope.py` row of the package layout, `modules/bonsai-mlx.md` line 63) and `air_llm/tests/test_bonsai_rope.py` (seven tests: one per acceptance criterion, plus one for the two `ValueError`s that the Scope names and no criterion covers). No other file changes. The package already exports both names (BMX-23), so BMX-07 adds no export.

Five findings come first. None changes the unit text. Each is decided in section 8.

1. **The reference casts cos and sin to the input dtype; the unit does not.** The reference does this in the `cast_output` branch of the rotary class's `__call__` (`rope_utils.py` lines 1240 and 1241). The plan keeps the unit's version (OP-2). The two agree on the pack path, where the attention input is float32. They differ only for float16 input, and `test_dtype_kept` checks only the dtype.
2. **The `ValueError`s have no criterion.** The Scope says an odd `rotary_dim` and `R > D` raise. No criterion tests either. The plan adds one test for both (OP-1, OP-4).
3. **A7 is checked by reading, not only assumed.** The README records A7 as assumed. The text path passes three equal position rows with the `interleaved` style. `rope_utils.py` lines 531 to 533 and 1143 to 1151 take the frequency-selection branch, which gives `position * inv_freq` for every frequency index when the rows are equal. That is plain RoPE. BMX-19 still proves it numerically.
4. **The export is already there.** `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23, done) maps `rope_inv_freq` and `apply_partial_rope` to `rope`. BMX-07 does not change that file. BMX-24's export test skips a name whose module file is absent, so both merge orders pass (section 6).
5. **Positions are float32 at every offset.** The reference does the same (`rope_utils.py` line 1141 and line 533). For the highest-frequency pair, whose angle equals the position, the float32 rounding step is 0.016 rad from position 131072 and 0.031 rad from 262144. The tests use offsets up to 13. The plan does not change this (OP-6).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | The formula is the reference's text path: `inv_freq = 1 / theta ** (arange(0, R, 2) / R)` in float32; positions in float32; `emb = concat([freqs, freqs])`; `cos` and `sin` of `emb`; `rotate_half`; the first `R` dims are rotated and the rest are passed through. | Unit Decisions bullet 1; `rope_utils.py` lines 1043 to 1044, 1141, 1236 to 1238, 1290 to 1293, 1339 to 1357 | CHECKED (read) |
| D2 | Pairing is half-split (`rotate_half`), not even/odd. The Qwen3.5 style is `interleaved`, and only `sectioned_even_odd`, `split_select` and `ernie_3d` use even/odd. For the `interleaved` style with `unsqueeze_dim` 1 and `cast_output` set, the text path is `_apply_interleaved_rotary_pos_emb_axis1`, which uses `rotate_half`. | `rope_utils.py` lines 554 to 565, 1468 to 1469, 1339 to 1357 | CHECKED (read) |
| D3 | No mRoPE. For text, the reference gives three equal position rows, and those give plain RoPE. | Module Cross-cutting "Text only"; `rope_utils.py` lines 531 to 533, 536 to 539, 1143 to 1151; `qwen3_5/language.py` lines 1059 to 1066; README A7 (line 240) | CHECKED by reading (A7 is now checked; BMX-19 proves it numerically) |
| D4 | `nn.RoPE` is not used. The explicit formula is written out. | Unit Decisions bullet 3; README V16 (the signature has `partial_rotary_factor`), V18 (its `freqs` is a wavelength) | Unit text; V16 and V18 checked |
| D5 | `inv_freq` is an argument, so a layer computes it once. BMX-08 stores it as `self._inv_freq`. | Unit Decisions bullet 4; BMX-08 Scope (the `_inv_freq` line) | Unit text |
| D6 | The function takes `rotary_dim` and `theta` as arguments and reads no file. The pack values are `rotary_dim` 64 (`head_dim` 256 times 0.25), `rope_theta` 1e7 and rope type `default`. | `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/config.json` lines 12, 98, 107 to 109; `docs/apple-silicon-limitations.md` row B5 (line 163); `qwen3_5/language.py` lines 975 to 979 | CHECKED (grep of `config.json`; no weight file opened) |
| D7 | Every op runs on the CPU backend (`arange`, `cos`, `sin`, `concatenate`, float32 casts). No Metal kernel is ported. | Module Cross-cutting "No Metal-only code"; README A2 | Module text |
| D8 | Errors are plain `ValueError`s whose message names the size. | Module Cross-cutting "Errors"; unit Scope | Module text |
| D9 | The rotated part is cast back to `x.dtype`; the pass-through part is concatenated unchanged. | Unit criteria 3 and 6; `rope_utils.py` lines 1351 and 1352 (the `astype` calls) | CHECKED (read) |
| D10 | The two names are exported by BMX-23. BMX-07 adds no export and does not change `__init__.py`. | Module Package layout (`__init__.py` is BMX-23 only); `plans/DECISIONS.md`, entry "Shared file `air_llm/airllm/bonsai_mlx/__init__.py`" | CHECKED (C-4) |
| D11 | The tests are `linux-local`: no pack, no `tiny_pack_dir` fixture, no network, no write into the repository. | `units/README.md` "Test environments" (lines 70 to 80); module Testing principles | Module and README text |
| D12 | Blockers are done: BMX-23 and MXP-01. The unit is available now. | `plans/BMX-23.md`, `plans/MXP-01.md` (`status: done`); `plans/QUEUE.md` row 9 | CHECKED (C-2) |
| D13 | Out of scope: mRoPE, YaRN, the attention itself (BMX-08). The pack's rope type is `default`, so the YaRN branch of `qwen3_5/language.py` (lines 17 to 22) is not taken. | Unit Out of scope; `config.json` line 109 | Unit text; CHECKED |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** The unit file. `git diff e725026 HEAD -- units/BMX-07-partial-rope.md` shows three committed changes: `blocked_by` gained BMX-23, `parallel_with` now lists the members of its wave, and the `__init__.py` line was removed from **Files**. The file has no revision note. The criteria, Scope, Decisions and Files read as the current text.
- **C-2** Blockers. `plans/BMX-23.md` and `plans/MXP-01.md` have `status: done`. `plans/QUEUE.md` lists BMX-07 as available now (row 9).
- **C-3** Working tree at `c70f8d6` (revision; BMX-06 merged since the draft at `fa9f0de`, changing only `hadamard.py`, `test_bonsai_hadamard.py` and docs). `air_llm/airllm/bonsai_mlx/` holds `__init__.py`, `config.py`, `hadamard.py`, `keymap.py` and `loader.py`. `rope.py` does not exist. `air_llm/tests/test_bonsai_rope.py` does not exist. `git status --short` printed no lines at revision time.
- **C-4** `air_llm/airllm/bonsai_mlx/__init__.py`, read in full. `_EXPORTS` maps `"rope_inv_freq"` and `"apply_partial_rope"` to `"rope"`, under the comment `# rope.py (BMX-07)`. `__getattr__` imports the submodule on access and returns the object from it.
- **C-5** Reference, read: `rope_utils.py` lines 9, 531 to 533, 536 to 543, 554 to 565, 1043 to 1044, 1130 to 1151, 1175, 1185, 1204, 1236 to 1243, 1290 to 1293, 1339 to 1357, 1457 to 1469. `qwen3_5/language.py` lines 17 to 22 (the yarn branch, read in part), 29 to 50 (the rotary class), 975 to 980, 1059 to 1066.
- **C-6** Pack `config.json`, read by grep: `head_dim` 256 (line 12), `partial_rotary_factor` 0.25 (lines 98 and 107), `mrope_interleaved` true (line 101), `rope_theta` 10000000 (line 108), `rope_type` `default` (line 109). The weight file was not opened.
- **C-7** Llama MLX, `air_llm/airllm/airllm_llama_mlx.py` lines 107 to 109: `nn.RoPE(args.head_dim, traditional=..., base=args.rope_theta)`, with no partial factor. The unit's "Why" is correct.
- **C-8** Docs. `docs/apple-silicon-limitations.md` row B5 (line 163) requires the first 64 dims and `rope_theta` 1e7. Row B7 (line 165) marks mRoPE OPTIONAL.
- **C-9** README. V16 (`nn.RoPE` signature, `partial_rotary_factor` present), V18 (its `freqs` is a wavelength), A7 (line 240), traceability row B5 (line 277: BMX-07, BMX-01), the `T` command and the `linux-local` tag (lines 70 to 116).
- **C-10** Shared-file table, `units/README.md` lines 161 to 185. No row names `rope.py` or `test_bonsai_rope.py`. BMX-07 shares no file with any unit.
- **C-11** Other units and plans that name `rope.py`, `test_bonsai_rope`, `apply_partial_rope` or `rope_inv_freq`, by grep over `units/`, `plans/` and `modules/`: BMX-08 (consumer), BMX-18 (closure list, line 39), BMX-23 (export table), `plans/BMX-01.md` (a note on BMX-08), `plans/BMX-23.md` (export names), the module (package layout). `plans/BMX-06.md` (done) does not mention them; its files are `hadamard.py` and `test_bonsai_hadamard.py`. LMX-03 mentions `nn.RoPE` in its own files only.
- **C-12** `parallel_with` symmetry. BMX-07 lists BMX-01, BMX-03, BMX-05, BMX-09, BMX-12, LMX-03 and MTC-04. Each of them lists BMX-07 back (line 9 of each file). None of them is in BMX-07's `blocked_by`.
- **C-13** `air_llm/tests/conftest.py` lines 16 to 32 (`modules_to_ignore`). On darwin without MLX, a test file with a line starting `from airllm` is ignored. The new test file has such a line, as the BMX-05 test file does. On Linux it runs.
- **C-14** BMX-08, read in full. Its Scope step 3 transposes `queries` and `keys` to `(B, H, L, D)` before step 4, `apply_partial_rope(queries, offset, self._inv_freq)`. Its `__init__` sets `self._inv_freq = rope_inv_freq(config.rotary_dim, config.rope_theta)`.
- **C-15** BMX-24 (criterion at line 33): a name whose submodule file does not exist is skipped. BMX-19 (line 16) names A7 among the assumptions it proves. BMX-20 (line 42) says the reference uses its Metal kernels for RoPE on the Mac.
- **C-16** The Linux venv `$HOME/.venvs/airllm-bonsai/bin/python` exists. `airllm` is not installed in it: the tests import it from `air_llm/` (the pytest root), so the scratch copy of step 5 imports the copied code.
- **C-17a** Revision run (scratch script in `/tmp`, deleted; no repository file written): the step 1 code, run in that venv against the `_rope_np` of step 2, gave `rope_inv_freq(64, 1e7)` float32 `(32,)`, first value 1.0, last value relative error 0.0; `test_matches_numpy` data max error 3.7e-7; pass-through dims exactly equal; offset-slice difference 0.0; relative-property difference 4.2e-7; float16 in, float16 out. This checks A-1, A-3 and A-4.
- **C-18** No other plan in `plans/` has status `draft` or `planned` (revision, `grep ^status plans/*.md`), so no other in-flight plan shares a file with this one.
- **C-17** Read in full: the unit; the module (I1, I2, I3, I6, I8, cross-cutting decisions, testing principles, out of scope, package layout); `units/README.md` (tables, test environments, verified facts, assumed list); `plans/DECISIONS.md`; `plans/BMX-05.md`; `units/BMX-08-gated-full-attention.md`; `air_llm/airllm/bonsai_mlx/__init__.py`; `air_llm/tests/conftest.py` lines 1 to 40; `plans/QUEUE.md` lines 1 to 43. The other plans and units named above were read by grep for the lines cited.

### 2.2 Assumed

- **A-1** Tolerances. Checked by the revision run (C-17a): max error 3.7e-7, inside the 1e-5 bound of criterion 2.
- **A-2** `attention_scaling` is 1.0 for rope type `default`. The reference default is 1.0 (`rope_utils.py` line 1175). The branch that sets another value is the yarn branch (`qwen3_5/language.py` lines 17 to 22, read in part, not traced to the end). The pack's rope type is `default` (C-6).
- **A-3** `theta ** mx.array` in MLX gives the same values as the reference expression at `rope_utils.py` line 1044. Checked by the revision run (C-17a); the expression is the same as line 1044.
- **A-4** MLX broadcasts `(L, R)` cos and sin against `(B, H, L, R)` as NumPy does. Checked by the revision run (C-17a).
- **A-5** The baseline suite count. The implementer records it at step 0.
- **A-6** Apple Metal gives the same results for these ops (README A2). No Apple-host check is planned for this unit.

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/rope.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_rope.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 owns it, and it already exports both names), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `air_llm/tests/test_bonsai_package_init.py` (BMX-24 later), the other files of `bonsai_mlx/`, everything in `airllm/` outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/`, `plans/` (except this plan, which the orchestrator commits).

## 4. Procedure

The implementer works in the tree of `unit/BMX-07`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`. The check command is T: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` with no deselect. Record the passed, failed and skipped counts (A-5). Other agents' units may already be in the tree. A failure in a file this unit does not touch is recorded and left alone.

**Step 1. `air_llm/airllm/bonsai_mlx/rope.py`.** Imports are `mlx.core as mx` only.

```python
"""Partial rotary position encoding of the first rotary_dim dims of each head (B5)."""

import mlx.core as mx


def rope_inv_freq(rotary_dim: int, theta: float) -> mx.array:
    if rotary_dim % 2:
        raise ValueError(f"rotary_dim={rotary_dim} must be even")
    exponent = mx.arange(0, rotary_dim, 2).astype(mx.float32) / rotary_dim
    return 1.0 / (theta ** exponent)  # float32, shape (rotary_dim // 2,); rope_utils.py line 1044


def _rotate_half(v, half: int):
    return mx.concatenate([-v[..., half:], v[..., :half]], axis=-1)  # rope_utils.py lines 1290 to 1293


def apply_partial_rope(x, offset: int, inv_freq):
    half = inv_freq.shape[0]  # R / 2
    rot = 2 * half            # R: the rotated dims
    if rot > x.shape[-1]:
        raise ValueError(f"rotary dim {rot} is larger than head dim {x.shape[-1]}")
    pos = mx.arange(offset, offset + x.shape[-2]).astype(mx.float32)
    freqs = pos[:, None] * inv_freq[None, :]       # (L, R / 2)
    emb = mx.concatenate([freqs, freqs], axis=-1)  # (L, R)
    cos, sin = mx.cos(emb), mx.sin(emb)
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    out = (x_rot * cos + _rotate_half(x_rot, half) * sin).astype(x.dtype)
    if x_pass.shape[-1] == 0:
        return out
    return mx.concatenate([out, x_pass], axis=-1)
```

The file has no other top-level name. `rope_inv_freq` and `apply_partial_rope` are module-level objects, which the export test of BMX-24 requires (section 6).

**Step 2. `air_llm/tests/test_bonsai_rope.py`.** Imports: `mlx.core as mx`, `numpy as np`, `pytest`, and `from airllm.bonsai_mlx.rope import apply_partial_rope, rope_inv_freq` (OP-8). The NumPy reference is written in the test from the five steps of the unit, in float64:

```python
def _rope_np(x, offset: int, rotary_dim: int, theta: float):
    """The five steps of the unit, in float64 (no mRoPE: the three position rows are equal)."""
    half = rotary_dim // 2
    inv = 1.0 / theta ** (np.arange(0, rotary_dim, 2, dtype=np.float64) / rotary_dim)
    pos = np.arange(offset, offset + x.shape[-2], dtype=np.float64)
    freqs = pos[:, None] * inv[None, :]
    emb = np.concatenate([freqs, freqs], axis=-1)
    cos, sin = np.cos(emb), np.sin(emb)
    x = np.asarray(x, dtype=np.float64)
    xr, xp = x[..., :rotary_dim], x[..., rotary_dim:]
    rh = np.concatenate([-xr[..., half:], xr[..., :half]], axis=-1)
    return np.concatenate([xr * cos + rh * sin, xp], axis=-1)
```

The seven tests, each with its own `np.random.default_rng(<seed>)` so that the order of the tests does not matter:

- `test_inv_freq` (criterion 1). `inv = rope_inv_freq(64, 1e7)`. Assert `inv.shape == (32,)`, `inv.dtype == mx.float32` (I6), `v[0] == 1.0` and `abs(v[-1] - 1e7 ** (-62 / 64)) <= 1e-6 * 1e7 ** (-62 / 64)`, where `v = np.array(inv)`.
- `test_matches_numpy` (criterion 2). Seed 0. `x = rng.standard_normal((1, 4, 6, 128)).astype(np.float32)`. `out = np.array(apply_partial_rope(mx.array(x), 3, rope_inv_freq(32, 1e7)))`. Assert the shape equals `x.shape` and `max |out - _rope_np(x, 3, 32, 1e7)| <= 1e-5`.
- `test_pass_through_dims_unchanged` (criterion 3). The same `x` and call. Assert `np.array_equal(out[..., 32:], x[..., 32:])`.
- `test_offset_equals_slice` (criterion 4). Seed 1. `x` of shape `(1, 2, 6, 128)`, `inv = rope_inv_freq(32, 1e7)`. `full = np.array(apply_partial_rope(mx.array(x), 0, inv))`; `one = np.array(apply_partial_rope(mx.array(x[..., 5:6, :]), 5, inv))`. Assert `max |full[..., 5:6, :] - one| <= 1e-6` (OP-5).
- `test_relative_property` (criterion 5). Seed 2. `q` and `k` of shape `(1, 1, 1, 128)`. `dot(m, n)` rotates `q` at `m` and `k` at `n` with the same `inv`, and returns the sum of the first 32 dims of the product. Assert `abs(dot(2, 5) - dot(10, 13)) <= 1e-4`.
- `test_dtype_kept` (criterion 6). Seed 3. `x16 = mx.array(rng.standard_normal((1, 2, 3, 128)).astype(np.float16))`. Assert `apply_partial_rope(x16, 3, inv).dtype == mx.float16`. Also assert that a float32 input gives float32.
- `test_invalid_arguments_raise` (extra, from the Scope; OP-4). `pytest.raises(ValueError, match="must be even")` for `rope_inv_freq(63, 1e7)`. `pytest.raises(ValueError, match="larger")` for `apply_partial_rope(mx.zeros((1, 1, 1, 16)), 0, rope_inv_freq(64, 1e7))`.

**Step 3. Run the new file.** `T tests/test_bonsai_rope.py -rs`. Expect `7 passed` and no skip line.

**Step 4. Run the suite.** `T tests -rs`. Expect the baseline of step 0 plus seven passed, and no new failure.

**Step 5. Negative control (not a criterion).** Copy only `air_llm/` to a scratch directory under `/tmp` (not the repository root, which holds the 8.6 GB pack). In the copy, change `x_rot * cos + _rotate_half(x_rot, half) * sin` to `x_rot * cos - _rotate_half(x_rot, half) * sin`. `test_matches_numpy` must fail. `test_relative_property` may still pass, because a sign flip is a rotation by the negated angle and both pairs have `m - n` equal to -3. Delete the copy.

**Step 6. Check the tree and the imports.** `git status --short` must show, for this unit, only `?? air_llm/airllm/bonsai_mlx/rope.py` and `?? air_llm/tests/test_bonsai_rope.py`. Other agents' files are theirs and are not staged. `grep -n "mlx_vlm\|bonsai_fixtures" air_llm/airllm/bonsai_mlx/rope.py air_llm/tests/test_bonsai_rope.py` must print nothing.

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan or docs file, and does not change any checkbox.

## 5. One test for each acceptance criterion

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_rope.py::test_inv_freq` | `1 passed`: shape `(32,)`, float32, first value 1.0, last value `1e7 ** (-62/64)` within `1e-6` relative | new |
| AC2 | `linux-local` | `T tests/test_bonsai_rope.py::test_matches_numpy` | `1 passed`: max error `<= 1e-5` against the NumPy reference for `(1, 4, 6, 128)`, `rotary_dim` 32, `theta` 1e7, `offset` 3 | new |
| AC3 | `linux-local` | `T tests/test_bonsai_rope.py::test_pass_through_dims_unchanged` | `1 passed`: `out[..., 32:]` equals `x[..., 32:]` exactly | new |
| AC4 | `linux-local` | `T tests/test_bonsai_rope.py::test_offset_equals_slice` | `1 passed`: the last row of a 6-row rotation equals a 1-row rotation with `offset=5`, within `1e-6` (OP-5) | new |
| AC5 | `linux-local` | `T tests/test_bonsai_rope.py::test_relative_property` | `1 passed`: the dot products for `(2, 5)` and `(10, 13)` agree within `1e-4` | new |
| AC6 | `linux-local` | `T tests/test_bonsai_rope.py::test_dtype_kept` | `1 passed`: float16 in, float16 out; float32 in, float32 out | new |
| extra | `linux-local` | `T tests/test_bonsai_rope.py::test_invalid_arguments_raise` | `1 passed`: `ValueError` for odd `rotary_dim` and for `R > D` (OP-4) | new |

Notes: run with `-rs` so that a skip prints its reason. The seven tests need no pack, no fixture and no network. They do not use the `tiny_pack_dir` fixture (BMX-02 is not a blocker of this unit).

## 6. Agreement with the downstream units and the shared files

**Shared files.** None. No unit other than BMX-07 changes `rope.py` or `test_bonsai_rope.py` (C-10, C-11). The one shared surface is the package file, and BMX-07 leaves it unchanged. Both merge orders are correct:

| File | Other units | Order | Why both orders are correct |
|---|---|---|---|
| `air_llm/airllm/bonsai_mlx/__init__.py` | BMX-23 (done) owns it and already maps the two names to `rope` (C-4). BMX-07 changes nothing in it. | None needed | No edit by BMX-07 |
| `air_llm/tests/test_bonsai_package_init.py` | BMX-23 (done), then BMX-24 (blocked by BMX-06 and BMX-23) appends `test_every_export_resolves_when_its_module_exists` | Either | BMX-24 skips a name whose file is absent (C-15). If BMX-24 merges first, the rope names are skipped. If BMX-07 merges first, each name is the object of `rope.py`, which defines both at module level (step 1). |
| `air_llm/airllm/bonsai_mlx/hadamard.py` and `test_bonsai_hadamard.py` | BMX-06 (done, merged at `98bf2b5`) | None needed | BMX-06 touches no rope file (C-11). |

**Downstream consumers of this unit.**

- **BMX-08 (blocked by BMX-07).** The call sites agree with the signatures (C-14). `rope_inv_freq(config.rotary_dim, config.rope_theta)`: `rotary_dim` is 64 for the pack and 32 for the tiny pack, both even. `apply_partial_rope(queries, offset, self._inv_freq)`: `queries` and `keys` are `(B, H, L, D)` with `D` 256 for the pack and 128 for the tiny pack, so `R` (64 or 32) is at most `D`. The `offset` argument is an `int`. BMX-08's criterion `test_offset_matters` (decode at offset 5 differs from offset 0) depends on the rotation of this unit.
- **BMX-11 (through BMX-08).** It passes `offset` to the attention layer and calls no rope function itself. No change needed.
- **BMX-14.** `forward` passes `cache.offset`, an `int` (I6). No change needed.
- **BMX-18 (demo gate).** Its closure lists `tests/test_bonsai_rope.py` (line 39). The file exists after BMX-07, which BMX-18 depends on transitively (BMX-18 ← BMX-15 ← BMX-14 ← BMX-11 ← BMX-08 ← BMX-07).
- **BMX-19 (tiny parity).** The reference on Linux takes the non-fused path (`_HAS_METAL` is False, `rope_utils.py` line 9), which is the formula of this unit (D1, D2). BMX-19 proves A7 numerically.
- **BMX-20 and DAM-02 (real pack on the Mac).** On Metal the reference uses its fused RoPE kernel (`rope_utils.py` line 1204). This unit does not port it (OP-7). The parity bar of 0.05 logit (BMX-20 line 42) covers the difference. No test of this unit runs on the Mac.
- **BMX-01, LMX-03, MTC-04 (parallel).** No shared file. BMX-01 supplies `rotary_dim` and `rope_theta` as values. LMX-03 changes the Llama class's own `nn.RoPE` call and nothing in `bonsai_mlx/`. MTC-04 changes `airllm_base.py`.

## 7. Review parts

One part: the plan is small (two new files, one module).

- **Part 1. The rotation and its tests.** Steps 0 to 7. Tests: AC1 `test_inv_freq`, AC2 `test_matches_numpy`, AC3 `test_pass_through_dims_unchanged`, AC4 `test_offset_equals_slice`, AC5 `test_relative_property`, AC6 `test_dtype_kept`, and the extra `test_invalid_arguments_raise`. The reviewer checks that the changes are only the two files of section 3; that each criterion maps to a test that exists and passes with `-rs` showing no skip; that `rope.py` imports only `mlx.core`; that `rope_inv_freq` and `apply_partial_rope` are module-level names; that the formula matches the five steps of the unit and `rotate_half` is half-split; that the tolerances match section 5; and that the tests do not use the pack or a fixture.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **OP-1. Where the `ValueError`s live.** `rope_inv_freq` raises for an odd `rotary_dim`. `apply_partial_rope` raises when `R > D`. Reason: `apply_partial_rope` sees only `inv_freq`, so an odd `R` cannot reach it. A `rotary_dim` of 0 or less is not checked: no path reaches it (the pack gives 64, the tiny pack 32).
- **OP-2. cos and sin stay float32.** The unit's version is kept: the angles, cos and sin are float32, and only the result is cast to `x.dtype`. The reference casts cos and sin to `x.dtype` first (`rope_utils.py` lines 1240 and 1241). Reason: on the pack path the attention input is float32. The input layer norm has a float32 weight, so its output is float32 (V4; the module's "Stored dtypes" note says the residual stream is float32 after the first norm). The two agree there. They differ only for float16 input, where the unit's result is the more precise one. `test_dtype_kept` checks only the dtype.
- **OP-3. No attention scaling.** The reference multiplies cos and sin by `attention_scaling`, which is 1.0 for rope type `default` (A-2). The unit's formula omits the factor. The pack's rope type is `default`, so nothing changes.
- **OP-4. The extra test.** `test_invalid_arguments_raise` covers the Scope's `ValueError`s, which no criterion names. The unit's six criteria give six tests; the file has seven. The test stays: it is cheap, and the Scope names the behaviour.
- **OP-5. Tolerances the criteria do not give.** Criterion 4 says "equals". The plan uses `1e-6`, because the two computations are the same float32 operations and should agree exactly. Criterion 1 is extended with a float32 dtype assertion (I6). Criterion 3 is exact, as written.
- **OP-6. Float32 positions at long offsets.** The reference does the same (`rope_utils.py` line 1141). The angles at long offsets have the rounding step noted in the findings. The tests use offsets up to 13. The parity tests (BMX-19 on short sequences, DAM-02 on the real pack) are the check. No change now. If DAM-02 misses the bar at long context, a later unit can add a long-offset test.
- **OP-7. The fused Metal RoPE is not ported.** The reference's fused kernel (`rope_utils.py` line 9 gate, line 1204) runs only on Metal. This follows the module's "No Metal-only code" rule (D7). BMX-19 uses the same formula on the CPU backend, so it tests the port, and DAM-02 tests the Metal side.
- **OP-8. The import path in the test.** `from airllm.bonsai_mlx.rope import ...` names the submodule. It does not go through the lazy package, so it does not depend on the `from package import submodule` fallback (the uncertainty of BMX-05 A-1).
- **OP-9. The zero-width pass-through branch.** When `R == D`, the code returns `out` without concatenating an empty array. No test covers it, and no pack or fixture reaches it (the head dims are 256 and 128, `R` is 64 and 32).

## 9. Summary of checked and assumed

Checked by reading or grep: the unit and its committed changes (C-1); the blockers (C-2); the working tree (C-3); the package file (C-4); the reference formulas, pairing, mRoPE selection, casts and Metal gate (C-5); the pack's rope fields (C-6); the Llama RoPE call (C-7); the docs rows (C-8); the README facts (C-9); the shared-file and `parallel_with` rules (C-10, C-12); the other units and plans that touch RoPE (C-11); the conftest collection rule (C-13); the downstream units BMX-08, BMX-18, BMX-19, BMX-20 and BMX-24 (C-14, C-15). The venv exists (C-16).

Checked by a revision run on Linux (C-17a): the float32 error bound (A-1), the MLX expression and broadcasting (A-3, A-4). Assumed or not run: `attention_scaling` 1.0 (A-2); the baseline count (A-5); Metal equality (A-6). A7 is now checked by reading (D3) and still proved numerically by BMX-19.
