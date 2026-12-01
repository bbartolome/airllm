---
id: BMX-06
title: "Packed embedding: dequantize the selected rows, then the inverse rotation"
unit: units/BMX-06-packed-embedding.md
module: bonsai-mlx
phase: phase:packed-modules
milestone: M2
based_on: fa9f0de
status: planned
---

# BMX-06 — Plan: packed embedding

This plan implements `units/BMX-06-packed-embedding.md`. It changes exactly two files: `air_llm/airllm/bonsai_mlx/hadamard.py` (one docstring line, and the class `HadamardQuantizedEmbedding` appended after `make_linear`) and `air_llm/tests/test_bonsai_hadamard.py` (a helper and four tests appended after `test_make_linear`). No other file changes. The four criteria map to four tests.

Five findings come first. Findings 1 and 2 change how the test is written, not what the unit asks. Each is decided in section 8.

1. **The psutil RSS reading of criterion 2 does not discriminate in the test process.** Measured on the Linux venv with the 248320 x 512 table, built by `mx.random` and evaluated, block 512, three rows. The lookup grew the RSS by 0.9 MB. A materialized full-table `mx.dequantize` (about 1.2 GB of MLX peak memory) also grew it by 0.9 MB: the process already held about 470 MB of resident memory from table generation, and the allocator reuses it. MLX's own peak counter separates the two paths: 0.02 MB for the lookup, 1212 MB for the full table. The test keeps the criterion's psutil check and adds the peak check inside the same test (OP-1). A stand-alone script that kept the expanded table alive did show 243 MB of RSS growth; that is not the test's shape.
2. **The 2e-3 bounds of criteria 1 and 3 hold only at the scale of the BMX-05 test data.** The packed scales and biases are drawn as `0.02 * N(0, 1)`, as in `_random_linear_data`. Measured max error against the float64 reference, for the selected rows: 1.9e-4 at that scale (max magnitude of those rows 0.14); 2.2e-2 at unit scale (max magnitude 6.9). The float16 spacing is 2e-3 for magnitudes in [2, 4) and 3.9e-3 in [4, 8), so the rounding of the dequantized values and of the output is the likely cause (the mechanism was not separated). The test uses the BMX-05 scale. (OP-2)
3. **The docstring of `hadamard.py` becomes stale.** Line 1 reads "(interface I5, first three names)". After this unit the file holds four names. The plan changes that line. It is the one edit above the appended code. The README note "BMX-06 only appends" exists for the merge chain BMX-05 then BMX-06; BMX-05 is merged and no other unit changes the file, so the edit conflicts with no merge (OP-8, decided).
4. **One citation in the unit is not in the README.** Decision bullet 4 of the unit cites "V14: three real rows in 0.66 s, including the load". `units/README.md` V14 (line 222) has no such fact; it gives `layers.0.mlp.gate_proj` in 0.9 s and `lm_head` in 2.1 s. No criterion depends on the timing, and the planner did not reproduce it (A-4, OP-10). This plan does not change the unit.
5. **Candidate tests pass against a stand-in.** A scratch copy of the four tests (section 4, step 2, final form) with a stand-in class written from the unit's Scope runs `4 passed` in 2.2 s under the Linux venv, with a measured RSS growth of 0.004 MB and MLX peak growth of 0.03 MB. The files are under `/tmp/bmx06-probe/`, outside the repository. The implementer must still run the tests against the real class.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Exact port of the lookup: dequantize the selected rows, reshape to `(*shape, -1)`, cast to float16, then `hadamard_transform(..., inverse=True)` when `block != 0`. `as_linear(x)` is the parent's `__call__`. | Unit Scope, steps 1 to 4 and the `as_linear` bullet; `prism.py` lines 61 to 83 | CHECKED: `prism.py` read, lines 1 to 136 (C-5) |
| D2 | The constructor is inherited unchanged: `HadamardQuantizedEmbedding(input_dims=hidden, output_dims=rows, block)`. No `__init__` override. | Unit Decisions bullet 2; `prism.py` lines 117 and 118; I5 (`input_dims` hidden width, `output_dims` vocab rows) | CHECKED (read) |
| D3 | The output is float16. The inverse transform returns its input dtype, so the cast to float16 comes before it and survives it. | Unit Decisions bullet 3; `prism.py` line 76; BMX-05 `hadamard_transform` casts back (`prism.py` line 23) | CHECKED (read); output dtype CHECKED by probe (C-7) |
| D4 | Only the selected rows are read and expanded: `self.weight[indices]`, `self.scales[indices]`, `self.biases[indices]`. No `mx.dequantize` of the whole table. | Unit Why and criterion 2; I5 | CHECKED by probe: MLX peak 0.02 MB for three rows; 1212 MB for a materialized full table (C-7) |
| D5 | Indices are flattened for the gather and the output is reshaped to `(*indices.shape, -1)`. For `[[7, 0, 299]]` and width 1024 the output is `(1, 3, 1024)`. | `prism.py` lines 65, 66 and 75 | CHECKED by probe (C-7) |
| D6 | The class does not read the config and does not choose the block. The caller passes the block of `model.embed_tokens`: `packed_blocks["model.embed_tokens"]` (BMX-14 step 2). | BMX-14 step 2 (read); I2 `packed_blocks`; `modules/bonsai-mlx.md` line 129 | CHECKED: real pack record `{"path": "model.embed_tokens", "block": 1024, "embedding": true, "dtype": "float16"}` (C-6) |
| D7 | The parameters of the real pack's embedding match D4 of BMX-05 with input width 5120 and 248320 rows: `weight` U32 `[248320, 320]`, `scales` and `biases` F16 `[248320, 40]`, `signs` F32 `[5120]`. | I1; `units/README.md` V15 | CHECKED: header read (C-6). The 8.6 GB body was not read |
| D8 | Criterion 2: the table is built with MLX (`mx.random` with explicit keys) and `mx.eval(emb.parameters())` runs before the first reading. The test keeps the psutil RSS check of the criterion and adds MLX's peak-memory check during the lookup (`mx.get_active_memory()`, `mx.reset_peak_memory()`, `mx.get_peak_memory()`), because RSS alone does not discriminate (finding 1). The block is 512, which divides the table width 512 and exercises the inverse rotation. | Unit criterion 2; finding 1 | CHECKED by probe (C-7). Planner choice (OP-1, OP-3) |
| D9 | Criteria 1 and 3: the test data draw scales and biases as `0.02 * N(0, 1)`, as `_random_linear_data` does in the file. | Finding 2; `plans/BMX-05.md` finding 1 and OP-1 (the float16 bound at unit scale) | CHECKED by probe (C-7). Planner choice (OP-2) |
| D10 | The NumPy reference of criterion 1 is `_rotate_np(E, block, signs, inverse=True)` on `E = _dequant_np(W, S, B)[idx]`. It equals the unit's `(E.reshape(-1, block) @ H / sqrt(block)) * signs`, because the Sylvester matrix is symmetric (`H.T == H`). | Unit Decisions bullet 5; BMX-05 plan section 6, last paragraph | CHECKED: `scipy.linalg.hadamard` of the Sylvester type; the probe passes with it |
| D11 | Criterion 4 compares `as_linear` with a `HadamardQuantizedLinear` of the same parameters within `1e-6`. | Unit criterion 4; planner choice (OP-4) | CHECKED by probe: max diff 0.0 (C-7) |
| D12 | `psutil` is imported inside the test function, so the import block of the test file does not change. | `units/README.md` table "Files that more than one unit changes": BMX-06 "only appends the embedding tests"; BMX-05 plan D12 | Planner choice (OP-5) |
| D13 | Tests are `linux-local`: no pack, no network, no write, no `tiny_pack_dir` fixture and no `bonsai_fixtures` import. | `units/README.md` tag table (lines 74 to 80); module Testing principles (`modules/bonsai-mlx.md` lines 309 to 314) | Module text |
| D14 | Gather and dequantize run on the CPU backend in the tests. No device argument is passed. | `units/README.md` V3 (CPU, `bits=2`, `group_size=128`); A2 (Metal on the Mac) | CHECKED on Linux (V3); Metal is DAM-01 (OP-9) |
| D15 | The class has no index range check. The reference has none. | `prism.py` lines 61 to 83 (no check) | Planner choice (OP-6) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 Repository state.** At revision, `HEAD` is `fa9f0de` (planning was at `5626f42`; since then only BMX-01 merged: `ba1e7bf`, status done `596e25f`, which adds `config.py` and `test_bonsai_config.py`). `air_llm/airllm/bonsai_mlx/` holds `__init__.py` (BMX-23), `config.py` (BMX-01), `keymap.py` (BMX-03), `loader.py` (BMX-04) and `hadamard.py` (BMX-05). `air_llm/tests/` holds `test_bonsai_hadamard.py` (BMX-05, seven tests). `hadamard.py` has 47 lines: `hadamard_transform` at lines 9 to 17, `HadamardQuantizedLinear` at lines 20 to 41, `make_linear` at lines 44 to 47 (the last definition, as BMX-05 plan step 1 requires). The test file has 131 lines; `test_make_linear` is its last test (lines 123 to 131). Both were read in full; neither changed since `5626f42`.
- **C-2 Blockers and status.** `units/BMX-06-packed-embedding.md` has `blocked_by: [BMX-05]`, `unblocks: [BMX-14, BMX-24]`. BMX-05 is done (`plans/BMX-05.md` status done; code `feebf89`, status commit `84cdbc1`). `units/BMX-14-streaming-forward.md` line 8 lists BMX-06 in `blocked_by`; `units/BMX-24-package-exports-resolve.md` line 8 lists BMX-06 in `blocked_by`. Both sides agree.
- **C-3 Unit history.** Since `e725026` the unit file's committed changes are in the front matter only: `parallel_with` (`26ba761`, `a2a4339`) and `unblocks` gained BMX-24 (`cd47bf9`). Its Scope, Decisions and criteria are unchanged. The file has no revision note.
- **C-4 Package exports.** `air_llm/airllm/bonsai_mlx/__init__.py` line 20 maps `"HadamardQuantizedEmbedding": "hadamard"`; lines 16 to 20 map the four `hadamard` names. This unit defines the fourth name. Until it merges, `airllm.bonsai_mlx.HadamardQuantizedEmbedding` raises `AttributeError`; that is the window of BMX-24 (`plans/DECISIONS.md`, 2026-12-01 entry; `plans/BMX-23.md` C-8).
- **C-5 Reference.** `mlx-vlm` 0.8.1, `mlx_vlm/models/prism_hadamard_qwen35/prism_hadamard_qwen35.py`, lines 1 to 136 read. The class is at lines 61 to 83 (`__call__` lines 64 to 80, `as_linear` lines 82 to 83). Lines 117 and 118 build the embedding with `cls(width, rows, record["block"])`. Line 76 is the float16 cast. `sanitize` (lines 121 to 135) requires `language_model.<path>.signs` for every record with a non-zero block, so the embedding's `signs` key is required.
- **C-6 Real pack and config (header and JSON only).** The `model.safetensors` header was read with an 8-byte length and the JSON header (no tensor body). It has 2390 tensors. `language_model.model.embed_tokens.weight` is U32 `[248320, 320]`; `.scales` and `.biases` are F16 `[248320, 40]`; `.signs` is F32 `[5120]`. `language_model.lm_head.*` has the same shapes. `config.json` has 402 `modules` records; the only embedding record is `{"path": "model.embed_tokens", "block": 1024, "embedding": true, "dtype": "float16"}`. `tie_word_embeddings` is false at the top level and in `text_config`.
- **C-7 Probe, scratch only.** Run with the Linux venv `$HOME/.venvs/airllm-bonsai` (mlx 0.32.5, NumPy, scipy, psutil), `PYTHONDONTWRITEBYTECODE=1`, from `/tmp/bmx06-probe`. Nothing was written under the repository; `git status --short` was empty afterwards.
  - Criterion 1 shape: `Emb(1024, 300, 512)`, indices `[[7, 0, 299]]`, output `(1, 3, 1024)` float16; max error 1.9e-4 at scale 0.02 and 2.2e-2 at scale 1.0.
  - Criterion 3: `hadamard_transform(emb(idx), 512, signs)` float16; max error against the float64 rows 4.6e-5.
  - Criterion 4: `as_linear` and `HadamardQuantizedLinear` with the same parameters: shapes `(1, 5, 300)`, dtypes float32, max difference 0.0. A float16 input to `as_linear` gives float16.
  - Criterion 2, MLX-built table 248320 x 512, block 512, inside the test flow: RSS growth 0.9 MB and MLX peak growth 0.02 MB for the three-row lookup. For a materialized full-table expansion: RSS growth 0.9 MB and peak 1212 MB; the lazy one-line form `mx.dequantize(self.weight, ...)[indices]` also peaks at 1212 MB. RSS before the lookup was 470 MB with 95 MB active (finding 1).
  - Stand-alone script `rss2.py` (the expanded table kept alive, not the test's shape): RSS growth 0.9 MB for rows and 243.3 MB for the full table. With a NumPy-built table and the same stand-alone flow: 2.1 MB and 165.8 MB.
  - The final four candidate tests of section 4, step 2, against the stand-in: `4 passed in 2.2 s`; RSS growth 0.004 MB; MLX peak growth 0.03 MB. With a materialized full-table stand-in, the lookup test fails on the peak assertion. With the inverse-false stand-in (`inverse=False` in the embedding's call), `test_embedding_matches_numpy` and `test_embedding_then_forward_rotation` fail (`2 failed, 2 passed`).
- **C-8 Downstream text read.** BMX-14 lines 8, 21 to 26 (embedding step), 44 to 49 (criteria). BMX-24 (whole file). `plans/BMX-01.md` section 3 (file list). BMX-19 (whole file, at revision; lines 23 and 44 use the embedding), BMX-18 line 39 and BMX-11 line 27 (at revision). BMX-08 and BMX-10 are taken from `plans/BMX-05.md` C-9.
- **C-9 Other plans.** At revision, this plan is the only plan in `plans/` with status draft or planned (`plans/BMX-01.md` is now done; it changed `config.py` and `test_bonsai_config.py` only). No plan changes `hadamard.py` or `test_bonsai_hadamard.py` apart from BMX-05 (done) and this plan. `plans/QUEUE.md` line 17 says BMX-06 is blocked by BMX-05.
- **C-10 Docs.** `docs/apple-silicon-limitations.md` row N2 (line 203): "Port `HadamardQuantizedEmbedding` ... lines 61 to 80; `config.json` manifest". Line 213 lists the embedding among the packed modules. `docs/apple-silicon-review.md` has no statement about the embedding that conflicts with the unit (its line 39 says the rotation runs on the inputs at run time, which is the linear's behaviour).
- **C-11 Decisions log.** `plans/DECISIONS.md` has no entry that changes the embedding. The 2026-12-01 BMX-23/BMX-24 entry (line 68) records the window of C-4. OP5 (no split) and OP1 (greedy) do not touch this unit.
- **C-12 Host split.** No criterion of this unit is macOS-only. The Mac check is DAM-01 (the full suite on the host).
- **C-13 Revision re-run, scratch only.** The class of section 4, step 1 appended to a copy of the current `hadamard.py`, and the tests of step 2 appended to a copy of the current test file (import pointed at the copy), under `/tmp`, Linux venv: `11 passed`. With the lazy full-table form `mx.dequantize(self.weight, ...)[indices]`, `test_embedding_reads_only_selected_rows` fails on the peak assertion (1.27e9 bytes) while the RSS assertion passes. The copies were deleted. The installed reference `mlx_vlm/models/prism_hadamard_qwen35/prism_hadamard_qwen35.py` lines 61 to 83 were re-read: the class of step 1 is the same code apart from formatting.

### 2.2 Assumed (not run)

- **A-1** The class in the repository is written as in section 4, step 1. The stand-in of C-7 is the same code, but the repository file is not yet written. The implementer's test run decides.
- **A-2** `mx.dequantize` accepts keyword arguments `group_size` and `bits` on mlx 0.32.5. The call succeeded in the probe; the signature is `(*args, **kwargs)` and cannot be introspected.
- **A-3** `mx.random.key`, `mx.random.split`, and the `key=` keyword of `mx.random.randint` and `mx.random.normal` exist on mlx 0.32.5. The candidate tests ran with them.
- **A-4** The "three real rows in 0.66 s" timing cited in the unit is not checked. No criterion depends on it.
- **A-5** The Metal backend on the Mac gives the same results and RSS behaviour as the CPU backend for these ops (A2 of `units/README.md`). Not run; DAM-01.
- **A-6** The real-pack embedding is not exercised by any test of this unit. The planner judged that the unit has no pack criterion and that the 8.6 GB rule forbids loading it here.

## 3. Files to change

Exactly two files. The implementer changes no other file.

1. `air_llm/airllm/bonsai_mlx/hadamard.py` (modified). Line 1 changes. The class is appended at the end of the file, after `make_linear`. Section 4, step 1.
2. `air_llm/tests/test_bonsai_hadamard.py` (modified). A helper `_random_packed` and four tests are appended after `test_make_linear`. No line of the existing imports changes. Section 4, step 2.

Not changed: `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 only), `loader.py`, `keymap.py`, `air_llm/tests/test_bonsai_package_init.py` (BMX-24 later), `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, everything in `airllm/` outside `bonsai_mlx/`, and `units/`, `modules/`, `docs/`, `plans/` (except this plan, which the orchestrator commits).

## 4. Procedure

The implementer works in the tree of `unit/BMX-06`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, as in `units/README.md`. Commands are run from `air_llm/`.

**Step 0. Baseline.** `T tests -rs`, with no deselect. Record the passed, failed and skipped counts. The count is the reference for step 4.

**Step 1. `air_llm/airllm/bonsai_mlx/hadamard.py`.**

- Line 1 becomes:

```python
"""Hadamard-rotated packed linears and embedding of the Bonsai pack (interface I5)."""
```

- Append at the end of the file (after `make_linear`):

```python
class HadamardQuantizedEmbedding(HadamardQuantizedLinear):
    """Dequantize the selected rows, then undo the rotation: the Hadamard transform, then signs (N2)."""

    def __call__(self, indices):
        shape = indices.shape
        indices = indices.reshape(-1)
        out = (
            mx.dequantize(
                self.weight[indices], self.scales[indices], self.biases[indices],
                group_size=self.group_size, bits=self.bits,
            )
            .reshape(*shape, -1)
            .astype(mx.float16)
        )
        if self.block:
            out = hadamard_transform(out, self.block, self.signs, inverse=True)
        return out

    def as_linear(self, x):
        return super().__call__(x)
```

No `__init__` is written. The class must not read the config, must not import `mlx_vlm`, and must not call `mx.dequantize` on `self.weight` without the index.

**Step 2. `air_llm/tests/test_bonsai_hadamard.py`.** Append after `test_make_linear`. The helper `_random_packed` is new; `_random_linear_data` and the helpers of BMX-05 stay as they are. The import block is unchanged (D12).

```python
def _random_packed(rows, width, seed):
    # scales and biases are 0.02 * N(0, 1), as in _random_linear_data; at unit scale the float16
    # output of the lookup misses the 2e-3 bound (finding 2)
    rng = np.random.default_rng(seed)
    W = rng.integers(0, 2**32, (rows, width // 16), dtype=np.uint32)
    S = (0.02 * rng.standard_normal((rows, width // 128))).astype(np.float16)
    B = (0.02 * rng.standard_normal((rows, width // 128))).astype(np.float16)
    signs = rng.choice([-1.0, 1.0], width).astype(np.float32)
    return W, S, B, signs


def test_embedding_matches_numpy():
    W, S, B, signs = _random_packed(300, 1024, 4)
    emb = hd.HadamardQuantizedEmbedding(1024, 300, 512)
    emb.update({"weight": mx.array(W), "scales": mx.array(S), "biases": mx.array(B), "signs": mx.array(signs)})
    idx = np.array([[7, 0, 299]])
    out = emb(mx.array(idx))
    assert out.shape == (1, 3, 1024)
    assert out.dtype == mx.float16
    ref = _rotate_np(_dequant_np(W, S, B)[idx], 512, signs, inverse=True)
    assert np.max(np.abs(np.array(out, dtype=np.float64) - ref)) <= 2e-3


def test_embedding_reads_only_selected_rows():
    import psutil  # imported here so that the file's import block does not change (D12)

    rows, width = 248320, 512
    k1, k2, k3, k4, k5 = mx.random.split(mx.random.key(0), 5)
    hi = mx.random.randint(0, 65536, (rows, width // 16), dtype=mx.uint32, key=k1)
    lo = mx.random.randint(0, 65536, (rows, width // 16), dtype=mx.uint32, key=k2)
    W = (hi << 16) | lo
    S = (0.02 * mx.random.normal((rows, width // 128), key=k3)).astype(mx.float16)
    B = (0.02 * mx.random.normal((rows, width // 128), key=k4)).astype(mx.float16)
    signs = (2 * mx.random.randint(0, 2, (width,), key=k5) - 1).astype(mx.float32)
    emb = hd.HadamardQuantizedEmbedding(width, rows, 512)
    emb.update({"weight": W, "scales": S, "biases": B, "signs": signs})
    mx.eval(emb.parameters())  # the table exists before the first measurement

    proc = psutil.Process()
    active0 = mx.get_active_memory()
    mx.reset_peak_memory()
    before = proc.memory_info().rss
    out = emb(mx.array([[7, 0, 299]]))
    mx.eval(out)
    growth = proc.memory_info().rss - before
    peak = mx.get_peak_memory() - active0  # MLX's own peak during the lookup (added, OP-1)
    assert out.shape == (1, 3, width)
    assert growth < 200 * 2**20
    assert peak < 200 * 2**20


def test_embedding_then_forward_rotation():
    W, S, B, signs = _random_packed(300, 1024, 4)
    emb = hd.HadamardQuantizedEmbedding(1024, 300, 512)
    emb.update({"weight": mx.array(W), "scales": mx.array(S), "biases": mx.array(B), "signs": mx.array(signs)})
    idx = np.array([[7, 0, 299]])
    z = hd.hadamard_transform(emb(mx.array(idx)), 512, mx.array(signs))
    assert z.dtype == mx.float16
    assert np.max(np.abs(np.array(z, dtype=np.float64) - _dequant_np(W, S, B)[idx])) <= 2e-3


def test_as_linear():
    W, S, B, signs = _random_packed(300, 1024, 4)
    params = {"weight": mx.array(W), "scales": mx.array(S), "biases": mx.array(B), "signs": mx.array(signs)}
    emb = hd.HadamardQuantizedEmbedding(1024, 300, 512)
    emb.update(params)
    lin = hd.HadamardQuantizedLinear(1024, 300, 512)
    lin.update(params)
    x = mx.array(np.random.default_rng(5).standard_normal((1, 5, 1024)).astype(np.float32))
    a, b = emb.as_linear(x), lin(x)
    assert a.shape == b.shape == (1, 5, 300)
    assert a.dtype == b.dtype
    assert np.max(np.abs(np.array(a) - np.array(b))) <= 1e-6
```

`hd.HadamardQuantizedEmbedding` resolves because step 1 defines it. `_rotate_np` and `_dequant_np` are the BMX-05 helpers, unchanged.

**Step 3. Run the new file.** `T tests/test_bonsai_hadamard.py -rs`. Expect `11 passed` (seven of BMX-05 and four of this unit) and no skip line.

**Step 4. Run the suite.** `T tests -rs`. Expect the step 0 counts plus four passed, and no failure. The BMX-23 tests in `test_bonsai_package_init.py` stay green: none of them names the embedding (C-4, BMX-05 C-5).

**Step 5. Negative controls (not criteria).** In scratch copies under `/tmp`, never in the repository:

- Replace the row gather with a materialized full-table expansion: `full = mx.dequantize(self.weight, self.scales, self.biases, group_size=self.group_size, bits=self.bits)`, `mx.eval(full)`, then `out = full[indices]`, reshaped and cast as before. `test_embedding_reads_only_selected_rows` must fail on the peak assertion (probe: 1212 MB; the RSS assertion alone still passes in this process, which is why the peak check exists). The lazy one-line form `mx.dequantize(self.weight, ...)[indices]` also peaks at 1212 MB and fails the same way.
- In `HadamardQuantizedEmbedding.__call__`, call `hadamard_transform(out, self.block, self.signs)` (`inverse=False`) instead of `inverse=True`. `test_embedding_matches_numpy` and `test_embedding_then_forward_rotation` must fail.

Delete the copies afterwards.

**Step 6. Check the tree.** `git status --short` shows exactly ` M air_llm/airllm/bonsai_mlx/hadamard.py` and ` M air_llm/tests/test_bonsai_hadamard.py` for this unit's paths; other agents' files are not staged by this unit. `grep -n "mlx_vlm\|bonsai_fixtures" air_llm/airllm/bonsai_mlx/hadamard.py air_llm/tests/test_bonsai_hadamard.py` prints nothing. No `__pycache__` appears under `air_llm/` (PYTHONDONTWRITEBYTECODE and `-p no:cacheprovider`).

**Step 7. Review and commit.** The orchestrator reviews and commits the two files by path. The implementer changes no unit, module, plan or docs file, and does not change the checkboxes.

## 5. One test for each acceptance criterion

The check command is T of `units/README.md`: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider -rs <path>`.

| # | Tag | Test | Expected | Test is |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_embedding_matches_numpy` | `1 passed`; shape `(1, 3, 1024)`; dtype float16; max error `<= 2e-3` against `_rotate_np(..., inverse=True)` of the float64 rows (probe: 1.9e-4) | new, step 2 |
| AC2 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_embedding_reads_only_selected_rows` | `1 passed`; RSS growth `< 200 MB` measured with `psutil` around the lookup (the criterion), and MLX peak growth `< 200 MB` during the lookup (added in the same test, OP-1); the MLX-built table is evaluated before the first reading (probe: RSS 0.9 MB and peak 0.02 MB for the lookup; peak 1212 MB for a materialized full table, which the test rejects) | new, step 2 |
| AC3 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_embedding_then_forward_rotation` | `1 passed`; `hadamard_transform(emb(idx), 512, signs)` float16 and within `2e-3` of the float64 rows (probe: 4.6e-5) | new |
| AC4 | `linux-local` | `T tests/test_bonsai_hadamard.py::test_as_linear` | `1 passed`; `as_linear(x)` equals `HadamardQuantizedLinear` with the same parameters within `1e-6` (probe: 0.0) | new |

Notes: run with `-rs` so that a skip prints its reason. The four tests need no pack, no network and no fixture; they pass on Linux with `mlx[cpu]` (V1, V3).

## 6. Agreement with the downstream units and the shared files

**`air_llm/airllm/bonsai_mlx/hadamard.py` and `air_llm/tests/test_bonsai_hadamard.py`: BMX-05, then BMX-06.** The order is fixed by `blocked_by`, and BMX-05 is already merged. So "either merge order" does not arise as a choice; both states are still correct on their own:

- After BMX-05 alone, the file has three names and a docstring that says "first three names" (correct for that state). The seven tests pass.
- After BMX-06, the file has four names, the class sits after `make_linear` (the last definition of BMX-05), and the docstring says "interface I5". The eleven tests pass.

BMX-06 uses only names that BMX-05 defines: `hadamard_transform` with `inverse=True`, `HadamardQuantizedLinear` (its parameters and `__call__`), `make_linear` as the last definition, and the `mx` import. No line of BMX-05's code changes. The test file's import of `hd` (D12 of BMX-05) is used as it is.

**`air_llm/airllm/bonsai_mlx/__init__.py`: BMX-23 only.** It already maps `HadamardQuantizedEmbedding` to `hadamard` (C-4). This unit changes nothing in it.

**`air_llm/tests/test_bonsai_package_init.py`: BMX-23, then BMX-24.** BMX-24 is blocked by BMX-06 so that its export test does not run in the window of C-4. This unit does not change the file.

**Downstream units that use this unit's output:**

- **BMX-14** (blocked by BMX-06): step 2 builds `HadamardQuantizedEmbedding(hidden, vocab, block)` with `block = packed_blocks["model.embed_tokens"]`. That is the inherited constructor (D2). It loads `self.weights.load("embed")` with `strict=True`; the local names `weight`, `scales`, `biases` and `signs` (I1) are the parameters of D4 of BMX-05 and of this class, so the strict load matches for the pack's block 1024 and the tiny pack's block 512. `h = emb(input_ids)` with `input_ids` of shape `(1, L)` gives `(1, L, hidden)` float16, which is what BMX-14 expects ("The embedding returns float16", its Decisions). BMX-14's own criteria (float32 logits, the state shapes, the load order) do not depend on this unit's internals.
- **BMX-24** (blocked by BMX-06): after this merge, `_EXPORTS` resolves for all four `hadamard` names. BMX-24's test then passes for `hadamard.py` (the other submodules are skipped while their files are missing).
- **BMX-18** (demo gate): its closure names `tests/test_bonsai_hadamard.py`, which exists after this unit (BMX-05 plan C-9 read this).
- **BMX-19** (parity with mlx-vlm on the tiny pack) builds its reference from the mlx-vlm classes (line 23 of BMX-19) and compares this port with it: the whole forward pass, and `::test_embedding_matches` (line 44) compares the embedding output for ids `[1, 2, 248046]` with `lm.model.embed_tokens(ids)` to `1e-4`. The class of step 1 performs the same ops in the same order as the reference (C-13), so on the same CPU backend the two outputs agree; that is why no op of D1 may be reordered or replaced (for example, the float16 cast must stay before the inverse transform).
- **DAM-02** (real pack on Metal against mlx-vlm) covers the real embedding (block 1024, width 5120) end to end. No test here reads the real embedding (A-6).
- **BMX-04** (done): the loader returns the embedding's arrays in their stored dtypes (U32, F16, F32), which are the parameter dtypes of D4 (BMX-05) and D7 of this plan. Its `_check_arrays` accepts the embedding's `signs` (values in ±1) and its `scales` and `biases` (float16).
- **BMX-01** (done): `packed_blocks` and `embedding_paths` (I2) are the config fields this unit's caller reads. `config.py` is not a file of this unit.
- **BMX-08, BMX-10, BMX-11**: use `make_linear`, not the embedding (BMX-05 plan section 6). Not affected.

**Units in the same wave** (`parallel_with`): BMX-04 (done), BMX-08, BMX-10, LMX-04. None changes `hadamard.py` or the test file (C-9), so the wave needs no order.

## 7. Review parts

One part: the change is two files and one class.

- **Part 1. The packed embedding and its tests.** Steps 0 to 7. Tests: AC1 `test_embedding_matches_numpy`, AC2 `test_embedding_reads_only_selected_rows`, AC3 `test_embedding_then_forward_rotation`, AC4 `test_as_linear`. The reviewer checks: the only changed files are the two of section 3; line 1 of `hadamard.py` is the new docstring and the class is the last definition; no `__init__` is written for the embedding; the lookup indexes the rows before `mx.dequantize`; the table of AC2 is built with MLX and evaluated before the first reading, and the test has both the RSS assertion and the MLX peak assertion; each of AC1 to AC4 maps to a test that exists and passes with `-rs` showing no skip; the test file's import block is unchanged; the tolerances match section 5; `mlx_vlm` and `bonsai_fixtures` are not imported.

## 8. Open points

All are decided by the planner with the simplest option that keeps the unit's criteria. None needs a person.

- **OP-1. The RSS check is kept, and an MLX peak check is added in the same test.** The psutil RSS growth of the criterion passes a materialized full-table expansion in this test process (0.9 MB, with 470 MB resident from table generation). MLX's peak counter during the lookup separates the paths (0.02 MB against 1212 MB). The unit's wording is kept; the addition follows the precedent of BMX-05 OP-8 (assertions added inside the one test).
- **OP-2. Test data scale.** Scales and biases are `0.02 * N(0, 1)`, as in the BMX-05 helper. At unit scale the float16 output misses the 2e-3 bound (2.2e-2 measured). The bound is the unit's and is kept.
- **OP-3. Block of the RSS table.** The unit does not give one. Block 512 divides the width 512 and exercises the inverse rotation. Block 0 would test less.
- **OP-4. `as_linear` tolerance.** `<= 1e-6` instead of bitwise equality. The probe measured 0.0; the tolerance avoids depending on the device's bitwise behaviour.
- **OP-5. `psutil` import inside the test.** The file's import block stays unchanged, as the README's "only appends" rule and BMX-05 D12 require.
- **OP-6. No index range check.** The reference has none. A token id beyond the vocabulary is not validated in the class; the ids come from the tokenizer (BMX-14). Not tested, because no criterion asks for it. A later hardening unit could add it.
- **OP-7. No real-pack test in this unit.** The unit has no pack criterion, and the 8.6 GB body must not be loaded. The real embedding is covered by DAM-02, and the tiny pack by BMX-14. The planner adds no pack test.
- **OP-8. Docstring change against the README note.** `units/README.md` says "BMX-06 only appends the embedding class". Line 1 of `hadamard.py` would otherwise say "first three names" after this merge, which would be false. Decided: the line changes as in step 1. The README note guards the merge chain BMX-05 then BMX-06; BMX-05 is merged and no other unit or plan changes `hadamard.py`, so the edit is correct in every merge order. No test depends on it.
- **OP-9. Apple host.** DAM-01 runs the whole suite on the Mac, where the default device is Metal (A2). These tests pass no device argument and compare with NumPy. No criterion of this unit is macOS-only. If the RSS test behaves differently on Metal, DAM-01 records it; this plan makes no code change for it.
- **OP-10. The unit's V14 citation.** The unit cites "V14: three real rows in 0.66 s" (Decisions bullet 4). `units/README.md` V14 does not contain it (it gives 0.9 s and 2.1 s for other modules). The fact is not used by any criterion. The orchestrator may correct the citation in the unit; this plan does not.
- **OP-11. Block 0 embedding.** The inherited constructor accepts block 0 (no `signs`), as the reference does. The pack and the tiny pack use blocks 1024 and 512, so no test covers block 0 for the embedding (the linear's block 0 is covered by BMX-05 AC4).
