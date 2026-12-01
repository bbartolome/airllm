---
id: LMX-03
unit: units/LMX-03-llama3-rope-scaling.md
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
based_on: 1653bcb
status: planned
---

# LMX-03 — Plan: llama3 rope_scaling

This plan implements `units/LMX-03-llama3-rope-scaling.md`. It changes three files: `air_llm/airllm/airllm_llama_mlx.py` (the scaling dict, the frequency function, one line in `get_model_args_from_config`, and the RoPE branch of `Attention.__init__`), `air_llm/tests/test_mlx_rope_theta.py` (five tests) and `air_llm/tests/test_mlx_llama_generate.py` (six tests). No other file changes. The plan is `linux-local` only. Both blockers are done: `plans/LMX-01.md` and `plans/LMX-02.md` are `status: done`.

The main finding behind the plan: on transformers 5.24.1 `config.rope_scaling` is a property that returns `config.rope_parameters`, so it is always a dict. A plain checkpoint gives `{"rope_type": "default", "rope_theta": ...}`, not `None` (probe P-2). Copying "`config.rope_scaling` when present", as the unit's Scope literally says, would therefore copy a dict for every checkpoint. This plan copies only a dict whose `rope_type` is `llama3` (decision D14, open point OP-2).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The frequency rule is the unit's steps 1 to 3: `inv_freq[i] = 1 / base ** (2 i / head_dim)`, then divide by `factor` when `wavelen > original / low_freq_factor`, keep when `wavelen < original / high_freq_factor`, and interpolate otherwise. There are `head_dim // 2` values. | Unit LMX-03, Scope bullets 2 and 3; transformers `modeling_rope_utils.py` lines 636 to 661 (read, CHECKED); probe P-1 (max relative error 3.2e-7 against the transformers output) |
| D2 | `nn.RoPE(freqs=...)` takes the wavelength of each pair. The inverse frequencies are passed as `1.0 / f`. | Unit LMX-03, Decisions bullet 2; `modules/llama-mlx.md` line 56; `units/README.md` V18; mlx `nn/layers/positional_encoding.py` lines 29 to 33 (read, CHECKED) |
| D3 | `base` is still passed to `nn.RoPE`. mlx ignores it when `freqs` is given: `__call__` passes `base=None` to `mx.fast.rope` (lines 108 to 116, read) and a probe gives the same output for two different bases (probe P-3). | mlx source (read); probe P-3 |
| D4 | The pairing is the half split (`traditional` False). `get_model_args_from_config` sets `rope_traditional` to False at line 64 of the current file. Tests that build `ModelArgs` directly must pass `rope_traditional=False` (its default is True, line 34). | Unit LMX-03, Decisions bullet 3; `units/README.md` V18; `airllm_llama_mlx.py` lines 34 and 64 (read) |
| D5 | The frequencies are per `args.head_dim`, as the `nn.RoPE(args.head_dim, ...)` call at line 119 of the current file. | Unit LMX-03, Decisions last bullet |
| D6 | `llama3_rope_inv_freqs` uses only `math`. `get_model_args_from_config` and the helper it calls use no `mlx`, so the mock path of `test_mlx_rope_theta.py` (lines 22 to 51) can run them. `mx.array` is created only in `Attention.__init__`, which the mock path never runs. | Unit LMX-03, Decisions bullet 4; `modules/llama-mlx.md` line 54 ("The mock path must keep working") |
| D7 | Numbers are checked against a reference computed in the test: transformers for the frequencies (AC1), NumPy for the rotation (AC3). | `modules/llama-mlx.md` lines 61 and 62 ("A fix that changes numerics ... compares ... with a NumPy or Hugging Face reference computed in the test") |
| D8 | Behaviour changes only the listed ID. Greedy decoding stays; no EOS stop; weights stay float16 (`modules/llama-mlx.md` lines 55 and 57). | `modules/llama-mlx.md` "Cross-cutting decisions" |
| D9 | The output dtype of the rope equals its input dtype (float16 in, float16 out; probe P-3). This keeps the float16 residual stream that LMX-05 and fault L3 rely on. A test checks it on the llama3 path. | Probe P-3; LMX-05 unit, Why and AC 2 |
| D10 | The llama3 path reads `args.rope_theta`. LMX-02 sets it from `rope_parameters` (`airllm_llama_mlx.py` lines 68 to 81 now). | `plans/LMX-02.md` D1 and D4; the current file |
| D11 | Order: LMX-03 is the second link of the chain for `airllm_llama_mlx.py` and `test_mlx_rope_theta.py`, after LMX-02 and before LMX-04. For `test_mlx_llama_generate.py` it is the second link, after LMX-01. | `units/README.md` "Files that more than one unit changes" (lines 176, 177 and 180); `blocked_by` of LMX-03 and LMX-04 |
| D12 | Test environment `linux-local`: the venv `$HOME/.venvs/airllm-bonsai`, mlx 0.32.5 with `mlx[cpu]`, transformers 5.24.1. Command T as in `units/README.md` line 98. | `units/README.md` lines 82 to 98 and V13 |
| D13 | `plans/DECISIONS.md` has no entry that names LMX-03 (searched). The entries that touch this module are OP2 (lines 8 and 9, module stays, no BMX unit depends on an LMX unit) and S2 (lines 10 and 11, the 10000 fallback is kept with a warning, which LMX-02 implements). The "Unit changes" section (line 36) records nothing for this unit. | `plans/DECISIONS.md` (read in full) |
| D14 | **Planner choice.** `get_model_args_from_config` copies the scaling dict only when its `rope_type` is `llama3`. A dict whose `rope_type` is `default`, or absent, gives `None`. A dict with another `rope_type` gives `None` and one `UserWarning`. Reason: on transformers 5.x the dict is always present (P-2), so this is the only reading that makes the unit's AC 2 ("`None` for one that does not [set rope_scaling]") hold for a real `LlamaConfig`. The constructor branch is the same in either reading, because it acts only on `llama3`. | Probe P-2; unit LMX-03 AC 2; LMX-01 plan section 7 and LMX-02 plan section 7 (both ask that LMX-03 branch on `rope_type`, not on presence) |
| D15 | **Planner choice.** The `UserWarning` for an unsupported `rope_type` is emitted in `get_model_args_from_config` (through the helper `_rope_scaling_from_config`), not in `Attention`. `Attention` is silent. Reason: the config is read only there, so the warning is given once per model load, not once per layer (`Attention` is built for every layer in `model_generate`). The unit's bullet does not name a place. The AC 6 test is in `test_mlx_llama_generate.py`, because the unit's AC 6 starts with `::` after AC 5, which names that file (the `::` convention of the units: it continues the last named file, as in LMX-01 and LMX-02). It calls `get_model_args_from_config` on a `SimpleNamespace` config, so it needs no checkpoint. | Unit LMX-03, Scope bullet 4 and AC 3 to AC 6; decision D6 |
| D16 | **Planner choice.** When the dict has no `original_max_position_embeddings`, the helper copies `config.max_position_embeddings` into the copy (not into the config). transformers does the same with `setdefault` (`modeling_rope_utils.py` line 843, read; probe P-2 shows 256 filled for a 256 maximum). The helper reads the attribute with `getattr`, because the test double `_base_config` has no `max_position_embeddings` attribute. | `modeling_rope_utils.py` line 843; probe P-2; `air_llm/tests/test_mlx_rope_theta.py` lines 57 to 68 |
| D17 | **Planner choice.** The `type` key is read as a fallback for `rope_type` (transformers 4.x dict layout). It is not tested (see OP-4). | Assumed, A-2 |
| D18 | **Planner choice.** The tiny checkpoint of AC 5 uses `original_max_position_embeddings` 128, not 8192, which is above its `max_position_embeddings` of 256 and makes transformers log a message. With head dimension 16 and base 10000, 128 gives all three regimes: pairs 0 and 1 are unchanged, pair 2 is interpolated, pairs 3 to 7 are divided by 8. This answers the open point of `plans/LMX-01.md` section 8 (OP-a and section 7). | Probe P-1 style arithmetic on the formula (D1); `plans/LMX-01.md` section 7 (the tiny `max_position_embeddings` 256 note) |
| D19 | **Planner choice.** The RuntimeError for an mlx whose `nn.RoPE` takes no `freqs` is checked with `inspect.signature(nn.RoPE.__init__)`. The message names the checked version. No AC tests this branch (OP-8). | Unit LMX-03, Scope bullet 5 (`RuntimeError` when `freqs` is not accepted); `docs/apple-silicon-limitations.md` line 135 (L12: "needs a checked mlx version"); probe P-3 (`freqs` present in 0.32.5) |
| D20 | **Planner choice.** In the red step of Step 1 the new tests import the new names inside the test body. A file-level import would fail collection and hide which guard tests stay green. | Procedure choice; the guards are the existing tests listed in section 4 |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** The unit file, read in full: front matter (`blocked_by` LMX-01 and LMX-02, `unblocks` LMX-04, wave 2 of `units/README.md` line 149), Why, Scope (5 bullets), Out of scope, Decisions (7 bullets), 7 acceptance criteria, Files (3 entries). It has no revision note. `git log -- units/LMX-03-llama3-rope-scaling.md` gives three commits (`e725026`, `26ba761`, `a2a4339`); the last one changed `parallel_with` only (the same history that `plans/BMX-10.md` C-1 records).
- **C-2** `modules/llama-mlx.md`, read in full: ordering (lines 5 to 7), the graph (lines 11 to 21), the chain, J1 (lines 30 to 49), cross-cutting decisions (lines 53 to 57), testing principles (lines 59 to 63), out of scope (lines 65 to 69).
- **C-3** `units/README.md`, read: venv and command T (lines 82 to 98), wave 2 (line 149), the shared-file rows (lines 176, 177, 180), V16 (line 224), V18 (line 227), A9 (line 242), the L12 traceability row (line 292), the Llama rows of the phases (lines 132 and 133).
- **C-4** `plans/DECISIONS.md`, read in full (see D13). Navigator decisions (lines 45 to 60) name no LMX unit.
- **C-5** `air_llm/airllm/airllm_llama_mlx.py`, current state (read). Line 5 `import gc`, line 6 `import warnings` (from LMX-02). No `import inspect`, no `import math`, no `rope_scaling` (grep of `air_llm/`). `ModelArgs` lines 23 to 34 (`rope_theta` line 33, `rope_traditional: bool = True` line 34). `sanitize_config` lines 36 to 52. `get_model_args_from_config` lines 54 to 87: line 64 `rope_traditional = False`; lines 68 to 81 the LMX-02 block, with line 81 `params["rope_theta"] = rope_theta`; line 83 `sconfig = sanitize_config(params)`; line 86 `model_args = ModelArgs(**sconfig)`. `class RMSNorm` at line 89. `class Attention` lines 103 to 121; lines 119 to 121 are `self.rope = nn.RoPE(args.head_dim, traditional=args.rope_traditional, base=args.rope_theta)`. The only caller of `get_model_args_from_config` is line 271. `ModelArgs(...)` is constructed only at line 86 in the source.
- **C-6** `air_llm/tests/test_mlx_rope_theta.py`, current state (read): line 9 `import unittest`, line 10 `import warnings`; lines 22 to 51 the mock; line 52 `_ensure_mlx_mocked()`; line 54 the import of `get_model_args_from_config`; lines 57 to 68 `_base_config(**overrides)` (a `SimpleNamespace` with the Llama 3 8B fields, no rope attribute, no `max_position_embeddings`); line 71 the class; lines 72 to 123 eight tests (the three original ones at 72 to 84, the five of LMX-02 at 86 to 123); lines 126 and 127 `if __name__`. The mock provides `mx.array`, `mx.ones`, `nn.Module`, `nn.Linear`, `nn.RoPE` only.
- **C-7** `air_llm/tests/test_mlx_llama_generate.py`, current state (read): 80 lines; imports at lines 8 to 20 (`pytest.importorskip("mlx.core")` at line 13); `PROMPT` line 22; `SPLIT_FILES` line 23; `tiny_dir` fixture lines 26 to 29; `_ids` lines 32 to 35; six LMX-01 tests lines 38 to 80. It does not import `Attention`.
- **C-8** `air_llm/tests/mlx_llama_fixtures.py` (read): `build_tiny_llama(dst, *, seed=0, config_overrides=None, extra_tensors=None)` merges `config_overrides` into `TINY_LLAMA_CONFIG` and writes it verbatim (lines 27 to 32). No change is needed: AC 5 uses `config_overrides`. The tiny config has `rope_theta` 10000.0 at the top level and `max_position_embeddings` 256.
- **C-9** mlx `nn.RoPE`, mlx 0.32.5, `mlx/nn/layers/positional_encoding.py` (read): the docstring (lines 25 to 33: `base` and `freqs`; "When given it takes precedence over `base`"); `__init__` lines 40 to 89; the `freqs` and `partial_rotary_factor` exclusion (lines 59 to 62); `freqs` must be 1-D of size `dims // 2` (lines 64 to 70); `self._freqs = freqs` (line 89); `__call__` lines 97 to 116: with `freqs`, `mx.fast.rope(..., base=None, freqs=freqs)`.
- **C-10** transformers 5.24.1, `transformers/modeling_rope_utils.py` (read, the venv of the planning host): `_compute_llama3_parameters(config, device=None, seq_len=None, layer_type=None)` (lines 581 to 586) returns `(inv_freq, attention_factor)`. Lines 636 to 639: `base = rope_parameters["rope_theta"]`, `dim = head_dim * partial_rotary_factor`, `head_dim` from the config or hidden size over heads. Line 643: `inv_freq = 1 / base ** (arange(0, dim, 2) / dim)`. Lines 645 to 648: `factor`, `low_freq_factor`, `high_freq_factor`, `original_max_position_embeddings`. Lines 650 to 661: the three wavelength cases, the same as D1. `standardize_rope_params` at line 806; line 843 fills `original_max_position_embeddings` with `max_position_embeddings` when it is absent (Case 1, for `llama3`, `yarn` and `longrope`).
- **P-1 (probe, CHECKED).** Run with `$HOME/.venvs/airllm-bonsai/bin/python -I -B -c` from `/tmp`, nothing written to the repository. `LlamaConfig(hidden_size=4096, num_attention_heads=32, rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})` and `_compute_llama3_parameters(cfg)`: output dtype float32, length 64, attention factor 1.0. Compared with the formula of D1 in float64: **max relative error 3.2e-7** (pair 33), which is under the 1e-6 of AC 1. First element 1.0. Last element 3.0689e-7, which equals the unscaled last frequency 2.4551e-6 divided by 8 (the AC's fixed point). Two log lines appeared, both from transformers and not raised: the default `max_position_embeddings` of 2048 is smaller than 8192. The test should pass `max_position_embeddings=131072`.
- **P-2 (probe, CHECKED).** `AutoConfig.from_pretrained` on temporary configs under `/tmp` (the tiny Llama config plus a scaling entry): `llama3` with `original_max_position_embeddings` 128 gives `rope_parameters` `{rope_type: llama3, factor, low_freq_factor, high_freq_factor, original_max_position_embeddings: 128, rope_theta: 10000.0}`; `llama3` without the key gives the key filled with 256 (`max_position_embeddings`); `yarn` is kept as `yarn`; no scaling key gives `{rope_theta: 10000.0, rope_type: default}`; a `type: linear` entry gives `rope_type` `linear` and keeps `type`. In every case `config.rope_scaling is config.rope_parameters` (True), and `hasattr(config, "rope_theta")` is False (C-10 and `plans/LMX-02.md` C-10 agree).
- **P-3 (probe, CHECKED).** mlx 0.32.5, CPU: `inspect.signature(nn.RoPE.__init__)` has `freqs`; `nn.RoPE(16, traditional=False, base=500000, freqs=f)` gives float16 output for float16 input and float32 output for float32 input; plain `nn.RoPE` gives float16 for float16 input; `nn.RoPE(16, freqs=f, base=500000)` and `nn.RoPE(16, freqs=f, base=2.0)` give the same output (`mx.allclose` True).
- **C-11** Downstream units, read in full: LMX-04 (`units/LMX-04-attention-and-mlp-bias.md`: `blocked_by` LMX-03 at line 8; `ModelArgs` gets bias fields; `Attention` and `FeedForward` use `bias=`; tests appended to both test files), LMX-05 (`units/LMX-05-generate-input-handling.md`: `blocked_by` LMX-04 at line 8; `_coerce_to_mlx_array`, the mask cast after `tok_embeddings.update`, `max_new_tokens` default; AC 2 `test_residual_stream_stays_float16` on the default config; Files lines 46 to 49), LMX-06 (`units/LMX-06-constructor-checks-cleanup.md`: `blocked_by` LMX-05 at line 8; `device`, `dtype`, `compression`, the `sentencepiece` import, `_layer_weights`; Demo at line 43 includes "llama3 scaling"), MTC-09 (`units/MTC-09-mlx-llama-requires-mlx-persister.md`: `blocked_by` LMX-06, MTC-01, MTC-03; one `require("mlx")` call in the constructor; a new test file).
- **C-12** Plans that touch the same three files. `grep` over `plans/` for `airllm_llama_mlx.py`, `test_mlx_rope_theta` and `test_mlx_llama_generate`: the done plans LMX-01 and LMX-02; MTC-01, MTC-02, MTC-03 and MTC-05 mention the constructor or `get_persister` lines only (no Files overlap); MXP-01 line 262 says LMX-03 relies on the mock path, which this plan keeps. `ls plans/` shows no plan file for LMX-04, LMX-05, LMX-06 or MTC-09. The MTC-04 plan changes `airllm_base.py` and `test_compression_guard.py` only.
- **C-13** Parallel units of wave 2 (`units/README.md` line 149): BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12 and MTC-04. The BMX plans (BMX-07 C-7, BMX-05 C-10) and the MTC-04 plan name LMX-03 only as a `parallel_with` entry. None of them changes a file of this plan.
- **C-14** Docs, read by grep: `docs/apple-silicon-limitations.md` line 102 ("`rope_scaling` is never read"), line 103 (`rope_theta` top level only), line 124 (L1), line 135 (L12: "The MLX `nn.RoPE` call must accept custom frequencies, which needs a checked mlx version"); `docs/apple-silicon-review.md` lines 35 and 62 ("`rope_scaling` is never read"; "Llama 3.1 uses plain RoPE"). These describe the state before this unit. DAM-06 (`units/DAM-06-llama-section-10-points.md` lines 16 and 23) compares logits before and after LMX-03 on a real Llama 3.1 checkpoint (deferred; no change here).
- **C-15** Packaging: `air_llm/setup.py` line 40 is `mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"` (grep). The floor is set by MXP-04 (its A11 is ASSUMED there).
- **C-16** Tree state at planning time: HEAD `1653bcb`. `git status --short` shows ` M plans/MTC-05.md`, which another agent changed. This plan does not touch it. The only new file is `plans/LMX-03.md`.

### 2.2 Assumed (not run)

- **A-1** transformers other than 5.24.1 (4.49 to 5.x) has `_compute_llama3_parameters` under that name (A9 of `units/README.md`). AC 1 skips when it does not, and then the fixed-point test decides.
- **A-2** transformers 4.x stores the scaling dict with the key `type` (D17). The helper's fallback to `type` is not tested.
- **A-3** mlx 0.32.4 (the floor of `setup.py`, line 40) has `nn.RoPE(freqs=...)`. Not checked. Only 0.32.5 is installed (see OP-3).
- **A-4** Under `--noconftest` (mock `mlx`), `from transformers import LlamaConfig` and `transformers.modeling_rope_utils` import without touching the mock. The implementer's run decides.
- **A-5** `LlamaConfig(max_position_embeddings=131072, ...)` gives no log line. Not run; it does not change any value.
- **A-6** No test of this unit was run by the planner. Every expected result in sections 4 and 5 is from reading the code and the probes P-1 to P-3.

## 3. Files to change

Exactly three files. The implementer changes no other file. The orchestrator commits by path.

1. `air_llm/airllm/airllm_llama_mlx.py` (changed):
   - (a) two imports, `import inspect` and `import math`, after line 5 (`import gc`); line 6 (`import warnings`, LMX-02) stays;
   - (b) one field `rope_scaling: Optional[dict] = None` after the last field of `ModelArgs` (line 34 today);
   - (c) two module-level functions, `llama3_rope_inv_freqs` and `_rope_scaling_from_config`, between `sanitize_config` (ends line 52) and `get_model_args_from_config` (line 54);
   - (d) one statement in `get_model_args_from_config`, `params["rope_scaling"] = _rope_scaling_from_config(config)`, after `params["rope_theta"] = rope_theta` (line 81) and before `sconfig = sanitize_config(params)` (line 83);
   - (e) the three statements of `Attention.__init__` that build `self.rope` (lines 119 to 121) are replaced by the branch of step 2.
   - Not changed: `sanitize_config`, the LMX-02 block (lines 68 to 81), the other fields of `ModelArgs`, `RMSNorm`, `TransformerBlock`, `AirLLMLlamaMlx`, `model_generate`.
2. `air_llm/tests/test_mlx_rope_theta.py` (changed):
   - (a) one module-level constant `LLAMA3_SCALING`, between `_base_config` (ends line 68) and the class (line 71);
   - (b) five new methods appended to `TestMlxRopeTheta` after `test_no_warning_when_present` (line 123), before the blank lines and `if __name__`.
   - The eight existing tests are not changed.
3. `air_llm/tests/test_mlx_llama_generate.py` (changed):
   - (a) one module-level constant `LLAMA3_SCALING` (the same value as in item 2, which the file does not import from the other test module), after `SPLIT_FILES` (line 23);
   - (b) two helpers `_llama3_args` and `_numpy_rope`, and six new test functions, appended after `test_persister_patch_is_undone` (line 80).
   - The six LMX-01 tests are not changed.

Not changed: `air_llm/tests/mlx_llama_fixtures.py`, `plans/DECISIONS.md`, `units/`, `modules/`, `docs/`, `README.md`. This plan file is committed by the orchestrator.

## 4. Procedure

The implementer works in the worktree of `unit/LMX-03`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. T is `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -rs -p no:cacheprovider <path>`.

**Step 0. Baseline.** Run `T tests/test_mlx_rope_theta.py --noconftest` (expect `8 passed`), `T tests/test_mlx_rope_theta.py` (expect `8 passed`), `T tests/test_mlx_llama_generate.py` (expect `6 passed`) and `T tests --deselect tests/test_automodel.py`. Record the counts.

**Step 1. Add the tests first, and run them before the code change.**

In `test_mlx_rope_theta.py`, after line 123, with four spaces of indent, and the constant `LLAMA3_SCALING` after line 68:

```python
LLAMA3_SCALING = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                  "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}
```

Methods (each imports the product name it needs inside its body, D20):

- `test_llama3_inv_freqs_match_transformers` (AC 1). Import `llama3_rope_inv_freqs`. Inside `try:` import `LlamaConfig` from `transformers` and `_compute_llama3_parameters` from `transformers.modeling_rope_utils`; on `ImportError`, `self.skipTest` with the message. Build `LlamaConfig(hidden_size=4096, num_attention_heads=32, max_position_embeddings=131072, rope_parameters={**LLAMA3_SCALING, "rope_theta": 500000.0})`. Then `ref, _ = _compute_llama3_parameters(cfg)`; `ref = ref.double().tolist()`; `ours = llama3_rope_inv_freqs(128, 500000.0, LLAMA3_SCALING)`; assert `max(abs(a - b) / abs(b) for a, b in zip(ours, ref)) <= 1e-6`. Also assert `len(ours) == 64`.
- `test_llama3_freqs_fixed_points` (AC 1, the fallback). It does not import transformers. `ours[0]` is 1.0 (assert `assertAlmostEqual(ours[0], 1.0, places=12)`); `ours[-1] / (unscaled / 8.0)` is 1.0 to 9 places, where `unscaled = 1.0 / 500000.0 ** (126 / 128)`.
- `test_rope_scaling_is_copied` (AC 2). `args = get_model_args_from_config(_base_config(rope_theta=500000, rope_scaling=dict(LLAMA3_SCALING)))`; assert `args.rope_scaling["rope_type"] == "llama3"`. Then `get_model_args_from_config(_base_config(rope_theta=500000)).rope_scaling` is `None`.
- `test_rope_parameters_llama3_is_copied` (extra, not an AC). `_base_config(rope_theta=500000, rope_parameters=dict(LLAMA3_SCALING))` gives `args.rope_scaling["rope_type"] == "llama3"`.
- `test_default_rope_type_is_none` (extra, not an AC). `_base_config(rope_theta=500000, rope_scaling={"rope_type": "default", "rope_theta": 500000.0})` gives `args.rope_scaling is None`, and no warning.

In `test_mlx_llama_generate.py`, after line 80, with the constant `LLAMA3_SCALING` after line 23:

```python
def _llama3_args(rope_scaling, rope_theta=500000.0):
    from ..airllm.airllm_llama_mlx import ModelArgs
    return ModelArgs(dim=64, n_layers=1, head_dim=16, hidden_dim=128, n_heads=4,
                     n_kv_heads=2, norm_eps=1e-5, vocab_size=128, rope_theta=rope_theta,
                     rope_traditional=False, rope_scaling=rope_scaling)


def _numpy_rope(x, offset, inv):
    """Half-split rotation (dim i pairs with i + d/2) by pos * inv_freq, pos = offset + l."""
    half = x.shape[-1] // 2
    pos = offset + np.arange(x.shape[-2])
    ang = pos[:, None] * np.asarray(inv, dtype=np.float64)[None, :]
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c], axis=-1)
```

Tests (each imports the product names it needs, `Attention`, `llama3_rope_inv_freqs`, `get_model_args_from_config`, inside its body, D20; the existing top-level imports of the file are not changed):

- `test_llama3_rope_rotation_matches_numpy` (AC 3). `inv = llama3_rope_inv_freqs(16, 500000.0, LLAMA3_SCALING)`; `x = np.random.default_rng(0).standard_normal((1, 4, 6, 16)).astype(np.float32)`; `y = np.array(Attention(_llama3_args(LLAMA3_SCALING)).rope(mx.array(x), offset=5))`; `err = np.abs(y - _numpy_rope(x, 5, inv))`. Assert `err.max() <= 1e-4`, and `err[..., dims].max() <= 1e-4` where `dims = [i for i in range(8) if i >= 1] + [i + 8 for i in range(8) if i >= 1]`.
- `test_wrong_inversion_is_detected` (AC 3). The same `inv` and `x` as in the previous test (built again in this test). `wrong = nn.RoPE(16, traditional=False, freqs=mx.array(inv))` (the frequencies are not inverted; `import mlx.nn as nn` inside the body). Assert `np.abs(np.array(wrong(mx.array(x), offset=5)) - _numpy_rope(x, 5, inv)).max() > 0.1`.
- `test_llama3_scaling_changes_generation_inputs` (AC 4). `x = mx.array(rng standard normal of shape (1, 4, 1, 16), float32)`; `a = Attention(_llama3_args(LLAMA3_SCALING)).rope(x, offset=200)`; `b = Attention(_llama3_args(None)).rope(x, offset=200)`. Assert `float(mx.max(mx.abs(a - b)).item()) > 1e-3`. The expected difference is about 0.18 times the input at pair 4 (OP-9).
- `test_tiny_model_with_llama3_scaling_generates` (AC 5). `use_mlx_persister(monkeypatch)`; `path = build_tiny_llama(tmp_path / "tiny", config_overrides={"rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 128}})`; `model = AirLLMLlamaMlx(str(path))`; assert `model.model_args.rope_scaling["rope_type"] == "llama3"` (extra, so the config reached the class); `assert isinstance(model.generate(PROMPT, max_new_tokens=3), str)`.
- `test_unsupported_rope_type_warns` (AC 6; D15). Imports `warnings` and `SimpleNamespace` inside the body. `cfg = SimpleNamespace(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2, num_hidden_layers=2, vocab_size=128, rms_norm_eps=1e-5, rope_theta=10000.0, rope_scaling={"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128})`. Inside `warnings.catch_warnings(record=True)` with `warnings.simplefilter("always")`, `args = get_model_args_from_config(cfg)`. Exactly one `UserWarning`, whose text contains `yarn`; `args.rope_scaling` is `None`. (`rope_theta` is set so that the LMX-02 warning does not add a second `UserWarning`.)
- `test_llama3_rope_keeps_input_dtype` (extra, D9). `y = Attention(_llama3_args(LLAMA3_SCALING)).rope(mx.ones((1, 4, 6, 16)).astype(mx.float16), offset=5)`; assert `y.dtype == mx.float16`.

Expected result before the code change (Step 1):

| Test | Before Step 2 | Reason |
|---|---|---|
| `test_llama3_inv_freqs_match_transformers` | fails | `ImportError` of `llama3_rope_inv_freqs` |
| `test_llama3_freqs_fixed_points` | fails | same |
| `test_rope_scaling_is_copied` | fails | `AttributeError`: no `rope_scaling` on `args` |
| `test_rope_parameters_llama3_is_copied` | fails | `AttributeError` |
| `test_default_rope_type_is_none` | fails | `AttributeError` |
| `test_unsupported_rope_type_warns` (generate file) | fails | no warning |
| `test_llama3_rope_rotation_matches_numpy` | fails | `ImportError` |
| `test_wrong_inversion_is_detected` | fails | `ImportError` (passes after Step 2) |
| `test_llama3_scaling_changes_generation_inputs` | fails | `TypeError`: `ModelArgs` has no `rope_scaling` |
| `test_tiny_model_with_llama3_scaling_generates` | fails | `AttributeError` on `model_args.rope_scaling` |
| `test_llama3_rope_keeps_input_dtype` | fails | `TypeError`, as above |

The guards must stay green before the change: the eight existing tests of `test_mlx_rope_theta.py` (both modes) and the six LMX-01 tests. Record this output in the report.

**Step 2. Change the code.** In `air_llm/airllm/airllm_llama_mlx.py`:

(a) After line 5 add `import inspect` and `import math`.

(b) In `ModelArgs`, after `rope_traditional: bool = True`, add `rope_scaling: Optional[dict] = None`.

(c) Between `sanitize_config` and `get_model_args_from_config`:

```python
def llama3_rope_inv_freqs(head_dim, base, rope_scaling):
    """Inverse frequencies (radians per position) of rope_type llama3, one per rotated pair (L12).

    The same rule as transformers' _compute_llama3_parameters; the tests compare the two.
    """
    factor = rope_scaling["factor"]
    low_freq_factor = rope_scaling["low_freq_factor"]
    high_freq_factor = rope_scaling["high_freq_factor"]
    orig = rope_scaling["original_max_position_embeddings"]
    low_wavelen = orig / low_freq_factor
    high_wavelen = orig / high_freq_factor
    out = []
    for i in range(head_dim // 2):
        inv = 1.0 / base ** (2 * i / head_dim)
        wavelen = 2 * math.pi / inv
        if wavelen > low_wavelen:
            out.append(inv / factor)
        elif wavelen < high_wavelen:
            out.append(inv)
        else:
            smooth = (orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
            out.append((1 - smooth) * inv / factor + smooth * inv)
    return out


def _rope_scaling_from_config(config):
    """The llama3 scaling dict of the config, or None for plain RoPE (L12)."""
    scaling = getattr(config, "rope_scaling", None)
    if not isinstance(scaling, dict):
        scaling = getattr(config, "rope_parameters", None)
    if not isinstance(scaling, dict):
        return None
    rope_type = scaling.get("rope_type", scaling.get("type", "default"))
    if rope_type in (None, "default"):
        return None
    if rope_type != "llama3":
        warnings.warn(f"rope_type {rope_type!r} is not supported; plain RoPE is used",
                      UserWarning, stacklevel=3)
        return None
    scaling = dict(scaling)
    if "original_max_position_embeddings" not in scaling:
        scaling["original_max_position_embeddings"] = getattr(config, "max_position_embeddings", None)
    return scaling
```

(d) In `get_model_args_from_config`, after `params["rope_theta"] = rope_theta`:

```python
    params["rope_scaling"] = _rope_scaling_from_config(config)
```

(e) In `Attention.__init__`, replace the statement at lines 119 to 121:

```python
        scaling = args.rope_scaling
        if scaling is not None and scaling.get("rope_type") == "llama3":
            # nn.RoPE takes wavelengths in freqs, so pass 1 / inv_freq (V18); base is ignored then (P-3)
            if "freqs" not in inspect.signature(nn.RoPE.__init__).parameters:
                raise RuntimeError("llama3 rope_scaling needs an mlx whose nn.RoPE accepts freqs "
                                   "(checked with mlx 0.32.5)")
            inv = llama3_rope_inv_freqs(args.head_dim, args.rope_theta, scaling)
            self.rope = nn.RoPE(args.head_dim, traditional=args.rope_traditional,
                                base=args.rope_theta, freqs=mx.array([1.0 / f for f in inv]))
        else:
            self.rope = nn.RoPE(args.head_dim, traditional=args.rope_traditional,
                                base=args.rope_theta)
```

The other lines of `Attention.__init__` are not changed.

**Step 3. Green.** `T tests/test_mlx_rope_theta.py` and `T tests/test_mlx_rope_theta.py --noconftest` each give `13 passed`, with no skip. `T tests/test_mlx_llama_generate.py` gives `12 passed`, with no skip. If `test_llama3_inv_freqs_match_transformers` skips, the report says so and the fixed-point test must pass.

**Step 4. Regression.** `T tests --deselect tests/test_automodel.py` gives the Step 0 result plus 11 passed and no new failure. `T tests/test_mlx_input_types.py` is unchanged.

**Step 5. Reviewer checks** (Section 6).

**Step 6. Tree.** `git status --short` must show exactly these three lines, and nothing else from this unit:

```
 M air_llm/airllm/airllm_llama_mlx.py
 M air_llm/tests/test_mlx_llama_generate.py
 M air_llm/tests/test_mlx_rope_theta.py
```

No `__pycache__` or `.pytest_cache` may appear (`PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` are in T). The implementer does not commit.

## 5. One test for each acceptance criterion

All tests are `linux-local`. Counts: `test_mlx_rope_theta.py` has 8 tests before this unit and 13 after; `test_mlx_llama_generate.py` has 6 before and 12 after.

| AC | Test | Before Step 2 | After Step 2 |
|---|---|---|---|
| AC 1 | `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_llama3_inv_freqs_match_transformers` (max relative error 3.2e-7 by P-1, bound 1e-6) | fails (`ImportError`) | passes, or skips with the reason if transformers lacks the function (A-1) |
| AC 1 (fallback) | `::test_llama3_freqs_fixed_points` | fails | passes |
| AC 2 | `::test_rope_scaling_is_copied` | fails | passes, with and without `rope_scaling`, under `--noconftest` too |
| AC 3 | `T tests/test_mlx_llama_generate.py::test_llama3_rope_rotation_matches_numpy` (max error 1e-4, over all pairs and over pairs of index at least 1) | fails | passes |
| AC 3 (negative) | `::test_wrong_inversion_is_detected` (error above 0.1) | fails (`ImportError`) | passes |
| AC 4 | `::test_llama3_scaling_changes_generation_inputs` (difference above 1e-3 at position 200) | fails | passes |
| AC 5 | `::test_tiny_model_with_llama3_scaling_generates` | fails | passes |
| AC 6 | `T tests/test_mlx_llama_generate.py::test_unsupported_rope_type_warns` (the unit's `::` continues the file of AC 3 to AC 5; D15) | fails (no warning) | passes: one `UserWarning` containing `yarn` |
| AC 7 | `T tests/test_mlx_rope_theta.py --noconftest` | 8 passed (the eight existing) | 13 passed |

Extra tests, not criteria: `test_rope_parameters_llama3_is_copied`, `test_default_rope_type_is_none` (both in the rope test file, D14) and `test_llama3_rope_keeps_input_dtype` (in the generate file, D9). Each fails before Step 2 and passes after it.

The eight existing rope tests stay green in every state, because the warnings of the new code do not fire for them (for `_base_config()` the `rope_scaling` attribute is missing, so `_rope_scaling_from_config` returns `None` with no warning). The LMX-01 tests stay green because the fixture's config has no scaling (its `rope_type` is `default`, P-2, so the helper returns `None`).

## 6. Review parts

The plan is small, so it has one part.

**Part 1: llama3 scaling in the frequencies, the config copy, the unsupported-type warning.**
- Steps: Step 0 (baseline), Step 1 (tests and red run), Step 2 (code), Step 3 (green), Step 4 (regression), Step 5 (reviewer checks), Step 6 (tree).
- Tests: AC 1 to AC 7 of section 5, plus the three extra tests.
- The reviewer checks: the diff touches only the three files, and the code changes are exactly (a) to (e) of Step 2; `llama3_rope_inv_freqs`, `_rope_scaling_from_config` and `get_model_args_from_config` use no `mlx` (the mock path runs them, and `--noconftest` passes); a plain config and a config with `rope_type` `default` both give `rope_scaling` None; the `freqs` passed to `nn.RoPE` are `1.0 / f`; `test_llama3_rope_rotation_matches_numpy` fails when that inversion is removed from `Attention.__init__` (a mutation check is optional, the implementer records it), and `test_wrong_inversion_is_detected` shows that the comparison separates the two (error above 0.1); `test_llama3_rope_keeps_input_dtype` passes; no test writes inside the repository.

## 7. Agreement with the other units

**Shared file `air_llm/airllm/airllm_llama_mlx.py`.** The chain is LMX-02 (done), LMX-03 (this plan), LMX-04, LMX-05, LMX-06, MTC-09 (`units/README.md` line 176). Each is a blocker of the next, so the orchestrator never merges them in another order. The edits of this plan are anchored on content, so that either order gives correct code:

- imports: `import inspect` and `import math` go after `import gc`. LMX-06 removes the `sentencepiece` import (line 14) and adds nothing; no unit adds `import warnings` again;
- `ModelArgs`: the field is added after the last field, whatever it is. LMX-04 adds `attention_bias` and `mlp_bias` with defaults; the order of defaults does not matter;
- the two functions sit between `sanitize_config` and `get_model_args_from_config`. No other unit adds a module-level function there;
- `get_model_args_from_config`: one line after `params["rope_theta"] = rope_theta`. LMX-04 adds `getattr(config, "attention_bias", False)` and `mlp_bias` copies at another place in the same function. Both are `params[...]` assignments, so either order works;
- `Attention.__init__`: lines 119 to 121 are replaced. LMX-04 changes the `bias=` argument of `wq`, `wk`, `wv` and `wo` (lines 115 to 118), which is directly above. The two hunks are adjacent but do not overlap; a textual conflict, if any, is resolved by keeping both.

**LMX-04 (chain, `blocked_by` LMX-03).** Its `test_mlx_rope_theta.py` tests and its `test_mlx_llama_generate.py` tests are appended. They do not use `LLAMA3_SCALING`, `_llama3_args` or `_numpy_rope`. Its bias test on `TransformerBlock` is not affected by the rope branch, because `Attention` builds the same `Linear` modules either way.

**LMX-05 (chain, `blocked_by` LMX-04).** Its mask and `generate` changes are in `model_generate` and `generate`. No line of this plan is in them. Its AC 2 `test_residual_stream_stays_float16` uses the default config (no scaling), so it is not affected. Its float16 residual stream on the llama3 path is covered by `test_llama3_rope_keeps_input_dtype` (D9). LMX-05 also replaces `test_missing_max_new_tokens_raises_today` by name, which this plan does not touch.

**LMX-06 (chain, `blocked_by` LMX-05).** It adds `device` and `dtype` warnings, the `compression` check and `_layer_weights`. It must not add a second `import warnings`; LMX-02 added it. Its Demo (`units/LMX-06-constructor-checks-cleanup.md` line 43) runs "the llama3 scaling" case, which this plan provides. It must not change `get_model_args_from_config`.

**MTC-09 (chain, after LMX-06).** One `require("mlx")` call in the constructor. It does not touch `get_model_args_from_config` or `Attention`. Its new test file is not one of this plan's files.

**LMX-01 and LMX-02 (done).** LMX-01's fixture writes a top-level `rope_theta` 10000.0 and no scaling; on transformers 5.24.1 `config.rope_scaling` is then `{"rope_type": "default", "rope_theta": 10000.0}` (P-2), which the helper maps to `None` with no warning, so its six tests stay green (Step 3). LMX-02's eight tests stay green: the new branch raises no warning for them (section 5).

**DAM-06 (deferred, `apple-manual`).** It compares logits before and after LMX-03 on a real Llama 3.1 checkpoint. This plan gives it the change it needs; the DAM unit needs no edit.

**Parallel units (wave 2).** BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12 and MTC-04 change no file of this plan (C-13). BMX-07 states that LMX-03 "changes the Llama class's own `nn.RoPE` call and nothing in `bonsai_mlx/`", which is what this plan does.

**Docs (not changed here).** `docs/apple-silicon-limitations.md` lines 102 and 135 and `docs/apple-silicon-review.md` lines 35 and 62 say that `rope_scaling` is never read. After the merge they are stale. The orchestrator may correct them (OP-7).

## 8. Open points

- **OP-1. Where the unsupported-type warning is emitted.** The unit does not name the place. The plan uses `get_model_args_from_config` (D15), because only there is the config read, once per model load (`Attention` is built once per layer, line 357). `Attention` is silent.
- **OP-2. The copy rule differs from the literal Scope text.** The unit says "copies `config.rope_scaling` when present". On transformers 5.x that is always a dict (P-2), so the plan copies only `llama3` (D14). The constructor result is the same for plain checkpoints either way. The orchestrator may update the unit text; the planner does not edit units.
- **OP-3. The mlx floor.** `air_llm/setup.py` line 40 requires `mlx>=0.32.4` on darwin arm64 (C-15). Whether 0.32.4 has `nn.RoPE(freqs=...)` is not checked (A-3). The guard of D19 turns an old mlx into a clear `RuntimeError`, but it runs only on a Mac with the old version. This unit does not change `setup.py` (not in its Files). The owner may raise the floor in a later packaging change, after a check of 0.32.4.
- **OP-4. Other transformers versions.** `_compute_llama3_parameters` may not exist in 4.49 to 4.5x (A-1), and the `type` fallback of D17 is not tested (A-2). AC 1 skips in the first case; the second has no test.
- **OP-5. No `max_position_embeddings` guard.** If a config has neither `original_max_position_embeddings` nor `max_position_embeddings`, the helper passes `None` and `llama3_rope_inv_freqs` fails with a `TypeError`. transformers 5.x always fills the key (P-2), so this does not arise for real checkpoints. No guard is added.
- **OP-6. The tiny checkpoint's original length is 128.** `plans/LMX-01.md` section 7 left this choice to this plan (D18). The value is below the tiny model's `max_position_embeddings` of 256, so transformers logs nothing, and it exercises the three regimes of the formula at head dimension 16 and base 10000.
- **OP-7. Docs drift.** See section 7. This plan changes no file under `docs/`.
- **OP-8. The RuntimeError branch is untested.** Testing it needs a patched `nn.RoPE` signature. No AC asks for it, so it stays untested; the branch is three lines.
- **OP-9. Thresholds.** AC 3 uses 1e-4 and AC 4 uses 1e-3 (the unit's values for AC 3; AC 4 gives no number, so the plan chooses 1e-3). The predicted difference at pair 4, position 200, is about 0.18 radians of angle, so 1e-3 has a wide margin (the arithmetic of D1 with base 500000, head dimension 16 and original length 8192).
- **OP-10. Test file of AC 6 (corrected in review).** The unit's AC 6 starts with `::` right after AC 5, so by the units' convention it continues `tests/test_mlx_llama_generate.py` (AC 3 names it; LMX-01 and LMX-02 use `::` the same way). The draft put it in `test_mlx_rope_theta.py`; the plan now puts it in `test_mlx_llama_generate.py` (D15). The warning itself is still emitted in `get_model_args_from_config`, which that test calls on a `SimpleNamespace` config.

## 9. Summary of checked and assumed

Checked (section 2.1): the unit, the module, the units README (venv, command T, waves, shared-file rows, V16, V18, A9), DECISIONS (all of it), the current `airllm_llama_mlx.py`, both test files and the fixture; the mlx `nn.RoPE` source (C-9); the transformers `_compute_llama3_parameters` and `standardize_rope_params` source (C-10); the downstream units LMX-04, LMX-05, LMX-06 and MTC-09 in full; the docs rows (C-14); the packaging floor (C-15). Probes: P-1 (the formula against transformers, max relative error 3.2e-7), P-2 (`AutoConfig` `rope_scaling` handling, five configs), P-3 (mlx dtype and `base` behaviour).

Assumed (section 2.2): transformers layout outside 5.24.1 (A-1, A-2), mlx 0.32.4 (A-3), mock-path imports (A-4), `LlamaConfig` log behaviour (A-5), and that no test of this unit was run by the planner (A-6).
