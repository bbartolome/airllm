---
id: BMX-05
title: "Hadamard transform, packed linear and make_linear: the signed block rotation of the pack's 2-bit linears"
unit: units/BMX-05-hadamard-packed-linear.md
module: bonsai-mlx
phase: phase:packed-modules
milestone: M2
based_on: 58429b1
status: planned
---

# BMX-05 — Plan: Hadamard transform and packed linear

This plan implements `units/BMX-05-hadamard-packed-linear.md`. It creates exactly two files: `air_llm/airllm/bonsai_mlx/hadamard.py` (the first three names of interface I5) and `air_llm/tests/test_bonsai_hadamard.py` (seven tests, one per criterion). No other file changes. No MLX code is written outside `hadamard.py`.

Five findings come first. None changes the unit text. Each is decided in section 8.

1. Criterion 1 gives a bound of `1e-4` and also asks for the dtypes of a float16 and a float32 output. The bound cannot hold for a float16 output: a value of magnitude about 4 is rounded by about 2e-3. The plan applies `1e-4` to the float32 case only. The float16 case is checked by value with `2e-2`, the module's tolerance for float16 inputs (`modules/bonsai-mlx.md` line 311). (OP-1)
2. No criterion checks the dtype of the linear's output. Downstream code depends on it: BMX-10 creates its conv window with `dtype=mixed.dtype` (`units/BMX-10-gdn-layer.md` line 28). The plan adds that assertion to criterion 3. (OP-2)
3. BMX-24 exists and is blocked by BMX-06 (`units/BMX-24-package-exports-resolve.md`). After this unit merges, `hadamard.py` has three of the four `hadamard` names that `__init__.py` maps. Nothing in this unit may reference `HadamardQuantizedEmbedding`. The BMX-23 tests stay green (C-5).
4. The unit gives as its reason for a local dequantizer that BMX-02 is a parallel unit. BMX-02 is now done, so the reason is stale. The local helper stays, because BMX-05 does not list BMX-02 in `blocked_by` (OP-3).
5. The unit's **Files** list no longer names `__init__.py` (a committed edit, C-1). BMX-23 already exports the four `hadamard` names (`__init__.py` lines 16 to 20). BMX-05 adds no export.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Exact port of the transform (`prism.py` lines 11 to 23: sign, normalized Hadamard, sign again on the inverse) and of the linear (`prism.py` lines 26 to 58: `quantized_matmul` with `transpose=True`, `group_size`, `bits`). | Unit Decisions bullet 1; `docs/apple-silicon-limitations.md` rows B10 and N1 (lines 201 and 202) | CHECKED: `prism.py` lines 1 to 60 read (C-6) |
| D2 | The rotation runs in float32; the result is cast back to the input dtype. | `prism.py` lines 14, 15 and 23 | CHECKED (read) |
| D3 | Block whitelist `(0, 512, 1024, 2048, 4096)`; `input_dims % block == 0` when the block is not 0; `input_dims % group_size == 0`. Each violation is a `ValueError`. | `prism.py` lines 31 and 33; `modules/bonsai-mlx.md` line 304 | CHECKED (read) |
| D4 | Parameters: `weight` uint32 `(out, in // 16)`; `scales` and `biases` float16 `(out, in // 128)`; `signs` float32 `(in,)` only when the block is not 0. The names are the local names of I1, so `load_weights` needs no mapping. The module is frozen. | I5; I1; `prism.py` lines 35 to 50 | CHECKED by probe P-1 (names, dtypes, shapes, frozen) |
| D5 | No bias. The dense fallback of `make_linear` is `nn.Linear(input_dims, output_dims, bias=False)`. | I5; I1 has no bias key for packed modules (V15) | CHECKED by probe P-1 (the dense linear has only `weight`) |
| D6 | `mx.hadamard_transform` runs on the CPU backend, and equals `x @ hadamard(n).T / sqrt(n)`. | V2 | CHECKED (README V2) |
| D7 | `quantized_matmul` uses 16 codes per uint32 and one scale and bias per 128 inputs. With float16 scales, the output dtype follows the `x` dtype. | V3 | CHECKED (README V3) |
| D8 | The whitelist is the reference's, not "any power of two". The tiny pack (block 512) and the real pack (block 1024) are both valid. | Unit Decisions; `modules/bonsai-mlx.md` line 304 | CHECKED (read) |
| D9 | The attribute names `block`, `bits`, `group_size`, `weight`, `scales`, `biases` and `signs` are used by BMX-06, by the `strict=True` loads of BMX-11 and BMX-14, and by the dtype checks of BMX-11. | BMX-06 Scope; BMX-14 step 2 and step 5; BMX-11 criteria at lines 39 and 44 | CHECKED (grep and read) |
| D10 | `make_linear(packed_blocks, path, input_dims, output_dims)` decides by whether `path` is a key of `packed_blocks`. Callers pass `config.packed_blocks`. | I5; I2 (`packed_blocks`, `modules/bonsai-mlx.md` line 129) | Module text |
| D11 | Errors are plain `ValueError`s whose message names the field. | `modules/bonsai-mlx.md` line 305 | Module text |
| D12 | The test file imports the module as `hd`: `from airllm.bonsai_mlx import hadamard as hd`. BMX-06 can then append its tests without changing an import line. | Planner choice; section 6 | Planner choice (OP-4) |
| D13 | The NumPy references are written in the test from the formulas of the unit, with `scipy.linalg.hadamard` and a local dequantizer in the V3 layout. The test does not import mlx-vlm or `bonsai_fixtures.py`. | Unit Decisions bullet 6; `modules/bonsai-mlx.md` line 7 (no mlx-vlm import in new code) and lines 309 and 313 | Module text; OP-3 |
| D14 | No pack, no network and no write. All seven tests are `linux-local`. | `units/README.md` tag table (lines 74 to 80); module Testing principles (lines 310 to 314) | Module text |
| D15 | `bonsai_mlx/__init__.py` has one owner, BMX-23. BMX-05 does not change it. | `plans/DECISIONS.md`, Navigator entry "Shared file `air_llm/airllm/bonsai_mlx/__init__.py`"; `units/README.md` line 183 | CHECKED (C-4) |
| D16 | Traceability: B10 and N1 are this unit's. F4 is named in the Why, and the traceability row maps it to BMX-04 and BMX-05. | `units/README.md` lines 282 and 314 | CHECKED (grep) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** The unit file has seven criteria, Scope, Decisions and two new files in **Files**. Its committed changes since `e725026` are: `blocked_by` gained BMX-23; `parallel_with` now matches wave 2 of `units/README.md`; the `__init__.py` line was removed from **Files**. The file has no revision note (`git diff e725026 HEAD`).
- **C-2** Both blockers are done. `plans/QUEUE.md` line 14 reads "Blocked by BMX-23, MXP-01 (both done)". The status commits are `3b89e84` (BMX-23) and `58f1ffb` (MXP-01).
- **C-3** At HEAD `58429b1` (revision): `air_llm/airllm/bonsai_mlx/` holds `__init__.py` (BMX-23) and `keymap.py` (BMX-03, done at `20b14ef`). `hadamard.py` and `test_bonsai_hadamard.py` do not exist. The Bonsai test files in `air_llm/tests/` are `bonsai_fixtures.py`, `conftest.py`, `test_bonsai_fixtures.py`, `test_bonsai_keymap.py`, `test_bonsai_package_init.py` and `test_conftest_guards.py`, next to the older test files of the repository.
- **C-4** `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23, read): `_EXPORTS` maps `hadamard_transform`, `HadamardQuantizedLinear`, `make_linear` and `HadamardQuantizedEmbedding` to `hadamard` (lines 16 to 20). `__getattr__` imports the submodule on access (lines 53 to 59).
- **C-5** `air_llm/tests/test_bonsai_package_init.py` (read): its four tests import no submodule. `test_import_is_lazy` runs a subprocess on the file alone; `test_name_resolves_to_its_module` monkeypatches `config` and `sampling`. They stay green after BMX-05 merges (read, not run).
- **C-6** `mlx-vlm` 0.8.1, `mlx_vlm/models/prism_hadamard_qwen35/prism_hadamard_qwen35.py`, lines 1 to 60 (read): the transform is at lines 11 to 23, with the float32 comment at line 14, the cast at line 15 and the cast back at line 23. `HadamardQuantizedLinear` starts at line 26. Its `input_dims % 128` check is at line 31 and the block whitelist at line 33. `freeze()` is the last statement of `__init__`. The class has no bias. `HadamardQuantizedEmbedding` starts at line 61. The unit's ranges, 11 to 23 and 26 to 58, are correct.
- **C-7** `air_llm/airllm/airllm_llama_mlx.py` line 73 is `# quantization = config.pop("quantization", None)` (read lines 70 to 76). This is the F4 claim in the unit's Why.
- **C-8** Probe P-1: one `python -c` in the Linux venv (`$HOME/.venvs/airllm-bonsai`), run from `/tmp` with `PYTHONDONTWRITEBYTECODE=1`. It wrote nothing in the repository and printed only the lines below. The probe used a stand-in module with the attributes of the planned class, because `hadamard.py` does not exist yet. mlx 0.32.5 and scipy 1.18.1 import. The stand-in for `(1024, 96, 512)` has `parameters()` names `weight, scales, biases, signs`, with `uint32 (96, 64)`, `float16 (96, 8)`, `float16 (96, 8)` and `float32 (1024,)`. Its `trainable_parameters()` is empty. The stand-in for block 0 has the names `weight, scales, biases` and no `signs` attribute. `nn.Linear(8, 4, bias=False)` has the parameter `weight` only. `mx.hadamard_transform(x.reshape(-1, 512), scale=1/sqrt(512))` on the float32 cast of a `(2, 3, 1536)` input gives shape `(18, 512)` and dtype float32. The probe checks shape and dtype only; the values are V2.
- **C-9** Downstream units read: BMX-06 (whole file); BMX-24 (whole file); BMX-08 lines 20, 48, 51 and 56; BMX-10 lines 20, 23, 24, 28 and 55; BMX-11 lines 20, 33, 39 and 44; BMX-14 lines 21 to 26 and 44; BMX-04 lines 16, 22 and 30 to 44; BMX-18 line 39 (its closure names `tests/test_bonsai_hadamard.py`); BMX-19 line 23 (it uses the mlx-vlm classes, not this module).
- **C-10** Symmetry of `parallel_with`: BMX-01, BMX-03, BMX-07, BMX-09, BMX-12, LMX-03 and MTC-04 each list BMX-05 back on line 9. `unblocks` is BMX-06, BMX-08 and BMX-10, and each of them has BMX-05 in `blocked_by`. Grep of `units/` shows no other `blocked_by` naming BMX-05.
- **C-11** Other plans and files. `plans/BMX-03.md` is done; it created `keymap.py` and `test_bonsai_keymap.py` and changed no other file. At revision no other plan is draft or planned, and no plan changes `hadamard.py`, `test_bonsai_hadamard.py` or `__init__.py`. `plans/BMX-02.md` section 6 lists BMX-05 among the units that must not import the fixture.
- **C-12** `docs/apple-silicon-limitations.md` section 7.4 (lines 195 to 210) read. The B10 row cites the reference at "11 to 23, 45 to 65". The N1 row cites "36 to 58". Neither matches the class start at line 26 exactly (OP-6).

### 2.2 Read from the documents, not run

- V2 and V3 in `units/README.md`; the I5 interface (`modules/bonsai-mlx.md` lines 199 to 219); the Testing principles and tolerances (lines 307 to 314).
- `plans/DECISIONS.md`: the Navigator entry on the shared `__init__.py` and the 2026-12-01 entry on the BMX-23 and BMX-24 split.
- `plans/BMX-02.md`, the structure example. Its D20 gives the MXP-01 ignore rule, which this plan relies on (A-5).

### 2.3 Assumed (not run)

- **A-1** `from airllm.bonsai_mlx import hadamard as hd` reaches the submodule. `hadamard` is not in `_EXPORTS`, so `__getattr__` raises `AttributeError`, and Python's `from package import submodule` then imports the submodule. The first run of the test file shows it.
- **A-2** Block 1024 runs on the CPU backend. No test of this unit runs it (OP-5).
- **A-3** The tolerances hold. The estimate: a float32 error of about 1e-6 for values of order 1 (V2 measured 3e-6 at n = 512), and a float16 output rounding of about 2e-3. These are estimates; the tests decide.
- **A-4** The count of the whole suite before this unit. The planner did not run it; the implementer records it at step 0.
- **A-5** (now checked) The MXP-01 rule ignores `test_bonsai_hadamard.py` on macOS without MLX: `modules_to_ignore` in `air_llm/tests/conftest.py` (lines 16 to 32) lists every `test_*.py` whose text matches `^(from|import)\s+(\.\.)?airllm`, and the file's `from airllm.bonsai_mlx import hadamard as hd` matches.
- **A-6** `nn.Module.update` with the four arrays of criterion 3 (not probed).

## 3. Files to change

Exactly two new files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/hadamard.py` (new). Section 4, step 1.
2. `air_llm/tests/test_bonsai_hadamard.py` (new). Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23), `air_llm/tests/conftest.py` (no fixture is used), `air_llm/tests/bonsai_fixtures.py`, `air_llm/tests/test_bonsai_package_init.py` (BMX-24 later), the other files of `bonsai_mlx/`, everything in `airllm/` outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/`, `plans/` (except this plan, which the orchestrator commits).

## 4. Procedure

The implementer works in the tree of `unit/BMX-05`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`.

**Step 0. Baseline.** From `air_llm/`, run `T tests -rs` with no deselect. Record the passed, failed and skipped counts (A-4).

**Step 1. `air_llm/airllm/bonsai_mlx/hadamard.py`.** Imports are `math`, `mlx.core as mx` and `from mlx import nn`, and nothing else. The order in the file is `hadamard_transform`, then `HadamardQuantizedLinear`, then `make_linear`, which stays last so that BMX-06 can append after it.

```python
"""Hadamard-rotated packed linears of the Bonsai pack (interface I5, first three names)."""

import math

import mlx.core as mx
from mlx import nn


def hadamard_transform(x, block: int, signs, *, inverse: bool = False):
    shape, dtype = x.shape, x.dtype
    x = x.astype(mx.float32)  # the pack was calibrated with float32 rotations (prism.py line 14)
    if not inverse:
        x = x * signs
    x = mx.hadamard_transform(x.reshape(-1, block), scale=1 / math.sqrt(block)).reshape(shape)
    if inverse:
        x = x * signs
    return x.astype(dtype)


class HadamardQuantizedLinear(nn.Module):
    def __init__(self, input_dims: int, output_dims: int, block: int, *, bits: int = 2, group_size: int = 128):
        super().__init__()
        if input_dims % group_size:
            raise ValueError(f"input_dims={input_dims} is not a multiple of group_size={group_size}")
        if block not in (0, 512, 1024, 2048, 4096) or (block and input_dims % block):
            raise ValueError(f"block={block} is not valid for input_dims={input_dims}")
        self.block, self.bits, self.group_size = block, bits, group_size
        self.weight = mx.zeros((output_dims, input_dims // (32 // bits)), dtype=mx.uint32)
        self.scales = mx.zeros((output_dims, input_dims // group_size), dtype=mx.float16)
        self.biases = mx.zeros((output_dims, input_dims // group_size), dtype=mx.float16)
        if block:
            self.signs = mx.ones((input_dims,), dtype=mx.float32)
        self.freeze()

    def __call__(self, x):
        if self.block:
            x = hadamard_transform(x, self.block, self.signs)
        return mx.quantized_matmul(x, self.weight, self.scales, self.biases,
                                   transpose=True, group_size=self.group_size, bits=self.bits)


def make_linear(packed_blocks, path: str, input_dims: int, output_dims: int):
    if path in packed_blocks:
        return HadamardQuantizedLinear(input_dims, output_dims, packed_blocks[path])
    return nn.Linear(input_dims, output_dims, bias=False)
```

`input_dims // (32 // bits)` equals I5's `input_dims // 16` for `bits=2` (OP-7).

**Step 2. `air_llm/tests/test_bonsai_hadamard.py`.** Imports: `math`, `mlx.core as mx`, `numpy as np`, `pytest`, `scipy.linalg`, `from mlx import nn`, `from mlx.utils import tree_flatten`, and `from airllm.bonsai_mlx import hadamard as hd`. Two helpers come first, written from the formulas of the unit (the float64 reference of criterion 1 and the V3 dequantizer):

```python
def _rotate_np(x, block, signs=None, inverse=False):   # the formula of the unit, in float64
    H = scipy.linalg.hadamard(block) / math.sqrt(block)
    x = np.asarray(x, dtype=np.float64)
    if signs is not None and not inverse:
        x = x * signs
    x = (x.reshape(-1, block) @ H.T).reshape(x.shape)
    if inverse:
        x = x * signs
    return x


def _dequant_np(weight, scales, biases, group_size=128, bits=2):   # V3 layout, float64
    w = np.asarray(weight, dtype=np.uint32)
    shifts = np.arange(32 // bits, dtype=np.uint32) * np.uint32(bits)
    codes = ((w[..., None] >> shifts) & np.uint32((1 << bits) - 1)).reshape(w.shape[0], -1)
    s = np.repeat(np.asarray(scales, dtype=np.float64), group_size, axis=1)
    b = np.repeat(np.asarray(biases, dtype=np.float64), group_size, axis=1)
    return codes.astype(np.float64) * s + b
```

The seven tests, in this order. Each uses `np.random.default_rng(<seed>)`, so nothing depends on test order.

- `test_transform_matches_numpy` (AC1). `x = rng.standard_normal((2, 3, 1536)).astype(np.float32)`, `signs = rng.choice([-1.0, 1.0], 1536).astype(np.float32)`. For float32: `out = hd.hadamard_transform(mx.array(x), 512, mx.array(signs))`; assert `out.dtype == mx.float32`, the shape, and `max |out - _rotate_np(x, 512, signs)| <= 1e-4`. For float16: `x16 = x.astype(np.float16)`; `out16 = hd.hadamard_transform(mx.array(x16), 512, mx.array(signs))`; assert `out16.dtype == mx.float16` and `max |out16 - _rotate_np(x16, 512, signs)| <= 2e-2` (OP-1).
- `test_inverse_undoes_forward` (AC2). The same `x` and `signs` as AC1, drawn again from the same seed; `s = mx.array(signs)`. `z = hd.hadamard_transform(hd.hadamard_transform(mx.array(x), 512, s), 512, s, inverse=True)`; assert `max |z - x| <= 1e-4`. The signs are ±1, so the two sign products cancel.
- `test_linear_matches_numpy` (AC3). Seed 1. `W = rng.integers(0, 2**32, (96, 64), dtype=np.uint32)`; `S` and `B` are `(0.02 * rng.standard_normal((96, 8))).astype(np.float16)`; `signs` has 1024 entries. `lin = hd.HadamardQuantizedLinear(1024, 96, 512)`; `lin.update({...})` with the four arrays (A-6). For float32 `x` of shape `(1, 5, 1024)`: `out = lin(mx.array(x))`; assert `out.dtype == mx.float32` and `max |out - ref| <= 1e-3`, where `ref = _rotate_np(x, 512, signs) @ _dequant_np(W, S, B).T`. For float16 `x16 = x.astype(np.float16)`: assert `lin(mx.array(x16)).dtype == mx.float16` (OP-2) and the error `<= 2e-2` against the reference built from `x16`.
- `test_block_zero_has_no_rotation` (AC4). `lin0 = hd.HadamardQuantizedLinear(1024, 96, 0)`; update it with `weight`, `scales` and `biases` only. Assert `"signs" not in lin0.parameters()`. For a float32 `x` of shape `(1, 5, 1024)`: `max |lin0(mx.array(x)) - x @ _dequant_np(W, S, B).T| <= 1e-3` (float64 reference; OP-8).
- `test_parameter_names_and_dtypes` (AC5). `lin = hd.HadamardQuantizedLinear(1024, 96, 512)`. `got = {k: (v.dtype, v.shape) for k, v in tree_flatten(lin.parameters())}` must equal `{"weight": (mx.uint32, (96, 64)), "scales": (mx.float16, (96, 8)), "biases": (mx.float16, (96, 8)), "signs": (mx.float32, (1024,))}`. Assert `tree_flatten(lin.trainable_parameters()) == []`. Comparing a dict avoids depending on the order of names.
- `test_invalid_sizes` (AC6). `pytest.raises(ValueError, match="group_size")` for `HadamardQuantizedLinear(100, 96, 0)`. Block 0 isolates the group check, which runs first. `pytest.raises(ValueError, match="block")` for `HadamardQuantizedLinear(1024, 96, 256)` and for `HadamardQuantizedLinear(1536, 96, 1024)`.
- `test_make_linear` (AC7). `packed = {"model.layers.3.self_attn.q_proj": 512}`. `hd.make_linear(packed, "model.layers.3.self_attn.q_proj", 1024, 96)` is an `hd.HadamardQuantizedLinear` with `block == 512`. `hd.make_linear(packed, "model.layers.3.mlp.up_proj", 1024, 96)` is an `nn.Linear`, and `"bias" not in` its `parameters()`.

**Step 3. Run the new file.** From `air_llm/`: `T tests/test_bonsai_hadamard.py -rs`. Expect `7 passed` and no skip line.

**Step 4. Run the suite.** `T tests -rs`. Expect the baseline of step 0 plus seven passed, and no failure. The package-init tests of BMX-23 stay green (C-5).

**Step 5. Negative control (not a criterion).** In a scratch copy of `air_llm/` under `/tmp`, delete the forward `x = x * signs` line of `hadamard_transform`. `test_transform_matches_numpy` and the float32 part of `test_linear_matches_numpy` must fail. Delete the copy. The repository is not touched.

**Step 6. Check the tree.** Among the paths the implementer touched, `git status --short` shows exactly `?? air_llm/airllm/bonsai_mlx/hadamard.py` and `?? air_llm/tests/test_bonsai_hadamard.py` (files of other agents, such as an untracked `prompt.md`, are not this unit's and are not staged). Then `grep -n "mlx_vlm\|bonsai_fixtures\|HadamardQuantizedEmbedding" air_llm/airllm/bonsai_mlx/hadamard.py air_llm/tests/test_bonsai_hadamard.py` must print nothing.

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan or docs file, and does not change the checkboxes.

## 5. One test for each acceptance criterion

The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_transform_matches_numpy` | `1 passed`. float32 error `<= 1e-4`; the output dtype equals the input dtype for float16 and float32; the float16 value error `<= 2e-2` (OP-1) | new, step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_inverse_undoes_forward` | `1 passed`; error `<= 1e-4` | new |
| AC3 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_linear_matches_numpy` | `1 passed`. float32 error `<= 1e-3`; float16 error `<= 2e-2`; output dtype equals the input dtype (OP-2) | new |
| AC4 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_block_zero_has_no_rotation` | `1 passed`; no `signs`; error `<= 1e-3` | new |
| AC5 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_parameter_names_and_dtypes` | `1 passed`; the four names with their dtypes and shapes; no trainable parameter | new |
| AC6 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_invalid_sizes` | `1 passed`; three `ValueError`s | new |
| AC7 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_make_linear` | `1 passed`; a `HadamardQuantizedLinear` with block 512; an `nn.Linear` without bias | new |

Notes: run with `-rs` so that a skip prints its reason. The seven tests need no pack, no network and no `tiny_pack_dir`. They pass on Linux with `mlx[cpu]` (V1).

## 6. Agreement with the downstream units and the shared files

**`air_llm/airllm/bonsai_mlx/hadamard.py`: BMX-05, then BMX-06.** The order is fixed by `blocked_by`: BMX-06 is blocked by BMX-05, so "either merge order" does not arise. Both states are correct, and neither depends on the other's lines.

- After BMX-05 alone, `hadamard.py` has three of the four names. Nothing in it refers to the embedding, so the seven tests pass and the BMX-23 tests stay green. Until BMX-06 merges, `airllm.bonsai_mlx.HadamardQuantizedEmbedding` raises `AttributeError`. BMX-24 is the test that would catch it, and it does not run before BMX-06.
- BMX-06 appends `HadamardQuantizedEmbedding(HadamardQuantizedLinear)` after `make_linear`. It uses only names that BMX-05 defines: `hadamard_transform` with `inverse=True`, `self.weight`, `self.scales`, `self.biases`, `self.signs`, `self.block`, `self.group_size`, `self.bits`, and the `mx` import. No line of BMX-05 changes.

**`air_llm/tests/test_bonsai_hadamard.py`: BMX-05, then BMX-06.** BMX-06 appends its tests after these seven. Its import is `hd.HadamardQuantizedEmbedding`, which needs no edit above (D12). It may reuse `_dequant_np` and `_rotate_np(E, block, signs, inverse=True)`. BMX-06's reference (its Decisions, last bullet) is `(E.reshape(-1, block) @ (H / sqrt(block))).reshape(E.shape) * signs`. This matches `_rotate_np(..., inverse=True)` because the Sylvester matrix is symmetric, so `H.T == H`.

**`air_llm/airllm/bonsai_mlx/__init__.py`: BMX-23 only.** It already exports the four `hadamard` names (C-4). BMX-05 changes nothing in it.

**`air_llm/tests/test_bonsai_package_init.py`: BMX-23, then BMX-24.** BMX-24 appends one test after BMX-06. BMX-05 does not change this file.

**Downstream units that use this unit's output:**

- **BMX-06**: as above.
- **BMX-08**: `make_linear` for `q_proj`, `k_proj`, `v_proj` and `o_proj` (line 20). Its test uses the module's own packed linears, "proven by BMX-05" (line 48), with random data and no fixture. Its parameter names (line 56) are the names of D4.
- **BMX-10**: `in_proj_qkv`, `in_proj_z` and `out_proj` are packed; `in_proj_a` and `in_proj_b` come from the dense branch of `make_linear` (line 24). Its conv window takes `dtype=mixed.dtype` (line 28), so the linear's output dtype must equal its input dtype. AC3 tests this (OP-2).
- **BMX-11**: `gate_proj`, `up_proj` and `down_proj` come from `make_linear`. `load_weights(strict=True)` is applied to the layer, and `gate_proj.weight.dtype == mx.uint32` is checked (criterion at line 39).
- **BMX-14**: `lm_head` is `make_linear(config.packed_blocks, "lm_head", hidden, vocab)` (line 26). The embedding of BMX-06 takes its block from `packed_blocks["model.embed_tokens"]` (line 23).
- **BMX-04**: the loader returns arrays in their stored dtypes (`uint32`, `float16`, `float32`). These match the parameters of D4.
- **BMX-01**: `packed_blocks: Mapping[str, int]` (I2, line 129) is the `packed_blocks` argument. `make_linear` needs only its membership and its value.
- **BMX-18**: the closure list of the demo gate names `tests/test_bonsai_hadamard.py` (line 39). The file exists after this unit.
- **BMX-19** does not import this module. It uses the mlx-vlm classes (line 23).

**Units in the same wave** (`parallel_with`, C-10): BMX-01, BMX-03, BMX-07, BMX-09, BMX-12, LMX-03 and MTC-04 change neither of this plan's files (C-11).

## 7. Review parts

One part: the plan is small (two new files, one module).

- **Part 1. The packed module and its tests.** Steps 0 to 7. Tests: AC1 `test_transform_matches_numpy`, AC2 `test_inverse_undoes_forward`, AC3 `test_linear_matches_numpy`, AC4 `test_block_zero_has_no_rotation`, AC5 `test_parameter_names_and_dtypes`, AC6 `test_invalid_sizes`, AC7 `test_make_linear`. The reviewer checks that the implementer's changes are only the two files of section 3; that each of AC1 to AC7 maps to a test that exists and passes with `-rs` showing no skip; that `hadamard.py` imports no `mlx_vlm`, `airllm` or `bonsai_fixtures`; that `make_linear` is the last definition in `hadamard.py`; that the tolerances match section 5; and that the test file does not refer to `HadamardQuantizedEmbedding`.

## 8. Open points

All are decided by the planner with the simplest option. None needs a person.

- **OP-1. Float16 tolerance of the transform.** The `1e-4` bound applies to the float32 case. The float16 case checks the dtype (criterion) and the value within `2e-2` against the float32 reference of the rounded input (module tolerance, line 311). Reason: a float16 output of magnitude about 4 is rounded by about 2e-3, so `1e-4` would fail for a correct port.
- **OP-2. Output dtype of the linear.** AC3 asserts that the output dtype equals the input dtype. Reason: `hadamard_transform` casts back (`prism.py` line 23), and V3 gives the input dtype for `quantized_matmul` with float16 scales. BMX-10 depends on it (line 28).
- **OP-3. Local dequantizer.** The test keeps its own dequantizer and does not import `dequantize_np` from `bonsai_fixtures.py`. Reason: BMX-05 does not list BMX-02 in `blocked_by`. Importing the fixture would add a dependency that the dependency graph does not record. The unit's sentence "because BMX-02 is a parallel unit" is out of date, but its decision still holds.
- **OP-4. Import as `hd`.** So that BMX-06 can append its tests without editing an import line (D12).
- **OP-5. Block 1024 is not run by this unit.** The packed tests here use block 512, and the pack uses 1024. No criterion covers block 1024 with a valid input. The `linux-local (pack)` tests of BMX-11 (layers 0 and 3) and DAM-02 cover it. The planner adds no test.
- **OP-6. Docs citations (not changed).** The B10 row (`docs/apple-silicon-limitations.md` line 201) cites reference lines 45 to 65, which include the start of `HadamardQuantizedEmbedding` at line 61. The N1 row (line 202) cites 36 to 58, which begins inside `__init__` and misses the class header at line 26. The unit's 26 to 58 is correct. This is a docs wording point; no unit changes.
- **OP-7. Weight width.** The code writes `input_dims // (32 // bits)`, which equals I5's `input_dims // 16` for `bits=2`. Criterion 5 checks `(96, 64)`.
- **OP-8. Added assertions.** The seven tests stay one per criterion. The planner's additions are assertions inside them: the float16 value and dtype checks (OP-1, OP-2), the `match` strings of AC6, and the explicit float64 reference and tolerance of AC4.
- **OP-9. Apple host.** On the Mac (DAM-01), the default device is Metal, which A2 in `units/README.md` covers. These tests use no device argument and compare against NumPy. No macOS-only criterion exists in this unit, so none runs on the host.

## 9. Summary of checked and assumed

Checked by reading or running: the unit file and its committed changes (C-1); the blockers (C-2); the working tree and the file list (C-3); `__init__.py` (C-4); `test_bonsai_package_init.py` (C-5); the reference `prism.py` lines 1 to 60 (C-6); the F4 line (C-7); the probe of names, dtypes, freezing, the dense fallback and the transform's shape and dtype (C-8, on a stand-in); the downstream units and the other plans (C-9 to C-11); the docs section 7.4 (C-12).

Assumed or not run: the submodule import through the lazy package (A-1); block 1024 on CPU (A-2); the tolerances (A-3); the baseline count (A-4); `nn.Module.update` (A-6). The MXP-01 ignore rule (A-5) was checked by reading at revision.
