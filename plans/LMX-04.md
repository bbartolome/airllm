---
id: LMX-04
unit: units/LMX-04-attention-and-mlp-bias.md
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
based_on: 2be8e45
status: planned
---

# LMX-04 — Plan: attention_bias and mlp_bias

This plan implements `units/LMX-04-attention-and-mlp-bias.md`. It changes three files: `air_llm/airllm/airllm_llama_mlx.py` (two fields of `ModelArgs`, two `params` lines in `get_model_args_from_config`, four `bias=` arguments in `Attention.__init__`, three in `FeedForward.__init__`), `air_llm/tests/test_mlx_rope_theta.py` (one test) and `air_llm/tests/test_mlx_llama_generate.py` (four tests and three helpers). No other file changes. The plan is `linux-local` only. Its blocker LMX-03 is done (`plans/LMX-03.md`, `status: done`). The LMX files are unchanged between `cb14d68` and `based_on`.

The main finding: the unit's "Why" and its ASSUMED decision are wrong. On the installed mlx (0.32.5), `Module.update` is strict by default, so today a checkpoint that carries bias tensors fails at load with `ValueError: Module does not have parameter named "bias".`. The fault is loud, not silent. The fix is the same (pass the flags to the linear layers), and the tests below fail before the change for that reason. Section 8 records the one hazard the fix leaves open: a checkpoint that sets the flags but has no bias tensors.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | `ModelArgs` gets `attention_bias: bool = False` and `mlp_bias: bool = False`. `get_model_args_from_config` copies them with `getattr(config, name, False)`. `Attention` passes `bias=args.attention_bias` to `wq`, `wk`, `wv`, `wo`; `FeedForward` passes `bias=args.mlp_bias` to `w1`, `w2`, `w3`. | Unit LMX-04, Scope |
| D2 | No change to the persister or the split. The key map already turns `self_attn.q_proj.bias` into `attention.wq.bias` and `mlp.gate_proj.bias` into `feed_forward.w1.bias`. | Unit LMX-04, Decisions bullet 1; `air_llm/airllm/persist/mlx_model_persister.py` `map_torch_to_mlx`, lines 16 to 55 (traced by reading, section 2.1 F7) |
| D3 | The HF placement: `attention_bias` applies to q, k, v and o; `mlp_bias` applies to gate, up and down. The output head and the embedding get no bias. | `transformers` 5.24.1 `models/llama/modeling_llama.py` lines 158 to 160 (MLP) and 220 to 229 (attention), read; `lm_head` is outside the unit's Scope |
| D4 | Tests use `build_tiny_llama` and `use_mlx_persister` from `air_llm/tests/mlx_llama_fixtures.py`. Bias tensors come in through `extra_tensors`, the flags through `config_overrides`. The fixture is not changed. | `modules/llama-mlx.md`, J1; fixture lines 27, 32 and 65 (read) |
| D5 | Every fix has a test that fails before the change. Each test of this plan has a predicted failure (section 5). | `modules/llama-mlx.md`, "Testing principles", bullet 1 |
| D6 | A numeric fix is checked against a NumPy reference computed from the same weights. The attention check (AC 3) covers `wq`. This plan adds the same check for `w1` inside that test, so the FFN bias is covered too, without a new test name. | `modules/llama-mlx.md`, "Testing principles", bullet 2 |
| D7 | The mock path of `tests/test_mlx_rope_theta.py` keeps working. The new code in `get_model_args_from_config` uses only `getattr` and the dataclass. No new `mlx` attribute is used at import time. The new rope test runs with `--noconftest`. | `modules/llama-mlx.md`, "Cross-cutting decisions", bullet 2 |
| D8 | The bias tensors in the shard are float16, because the persister casts every tensor to float16 when it saves. No dtype code is needed. | `modules/llama-mlx.md`, "Cross-cutting decisions" (weights stay float16); `persist_model` in `mlx_model_persister.py` |
| D9 | No guard for a checkpoint that sets a flag and has no bias tensors. The unit's Scope asks for the flags only. The hazard is recorded as OP-1. | Simplest option; `units/LMX-04` Scope |
| D10 | The "Why" is corrected in this plan: today the load raises `ValueError`, it is not silent. The unit's "Why" is left as it is (it is neither a scope item nor a decision). The unit's Decisions bullet 2 (the ASSUMED non-raising `update`) was reworded by the revision (commit `4cc5bee`) to the CHECKED strict behaviour. | Probe (section 2.1 F2, F14) and mlx `nn/layers/base.py` lines 305 and 326 to 342 (F3) |
| D11 | Chain order: LMX-03 (done), then LMX-04, LMX-05, LMX-06, MTC-09, one file (`airllm_llama_mlx.py`). The two test files form their own chains (`units/README.md` lines 177 and 180). Section 7 shows that the edits are correct in either order. | `units/README.md`, "Files that more than one unit changes" |
| D12 | The module stays off the Bonsai critical path, and no BMX file is shared with this unit. | `plans/DECISIONS.md`, 2026-12-01, OP2; `units/README.md` line 185 |
| D13 | Test environment `linux-local`, command `T` from `air_llm/` with the venv at `$HOME/.venvs/airllm-bonsai`. Nothing is installed. | `units/README.md`, "Test environments" and "The Linux venv" |

## 2. Facts checked and assumed

### 2.1 Checked

- **F1, the merged code (read at HEAD `2be8e45`).** `ModelArgs` is lines 25 to 37, with `rope_scaling` on line 37. `get_model_args_from_config` is lines 101 to 135; `params["rope_scaling"] = _rope_scaling_from_config(config)` is line 129 and `sconfig = sanitize_config(params)` is line 131. `Attention` is lines 151 to 179: the four linears are lines 163 to 166, and the llama3 branch of the RoPE is lines 167 to 179. `FeedForward` is lines 220 to 229, with `w1`, `w2`, `w3` on lines 224 to 226. In `model_generate` the layer is built and loaded at lines 415 to 419 (`l.update(...)` on line 416) and again at lines 506 to 508. The unit's line numbers (103 to 106, 154 to 156, 345 to 351) are from before LMX-01 to LMX-03.
- **F2, probe in the existing venv (run, nothing installed or written).** `mlx` 0.32.5 and `mlx-cpu` 0.32.5. `nn.Linear(4, 4, bias=False)` has keys `['weight']`. `lin.update({"weight": ..., "bias": ...})` raises `ValueError: Module does not have parameter named "bias".`. `nn.Linear(4, 4, bias=True)` has keys `['weight', 'bias']`.
- **F3, mlx source.** `Module.update(self, parameters, strict=True)` at `mlx/nn/layers/base.py` line 305. The inner `apply` (lines 326 to 342) raises for an unknown key when `strict` is true. `TransformerBlock.update` reaches `attention.wq` through nested `apply` calls, so the same error is raised for a bias key under `layers.<i>.attention.wq`. The nested path is read, not run.
- **F4, mlx init.** `nn.Linear.__init__` with `bias=True` draws the bias from `uniform(-scale, scale)` with `scale = sqrt(1 / input_dims)`. Read from `inspect.getsource`.
- **F5, config probe (run).** `AutoConfig.from_pretrained` on a `config.json` with `attention_bias: true` and `mlp_bias: true` gives `attention_bias == True` and `mlp_bias == True` (transformers 5.24.1).
- **F6, HF source (read).** `configuration_llama.py` lines 80 and 82 define `attention_bias: bool = False` and `mlp_bias: bool = False`. `modeling_llama.py` line 158 to 160 give `gate_proj`, `up_proj`, `down_proj` `bias=config.mlp_bias`; lines 220 to 229 give `q_proj`, `k_proj`, `v_proj`, `o_proj` `bias=config.attention_bias`.
- **F7, key map (traced by reading, not run).** The seven replacements of `map_torch_to_mlx` turn `model.layers.0.self_attn.q_proj.bias` into `layers.0.attention.wq.bias`, `model.layers.0.mlp.gate_proj.bias` into `layers.0.feed_forward.w1.bias`, and likewise `o_proj` to `wo`, `up_proj` to `w3`, `down_proj` to `w2`. `load_model` then calls `tree_unflatten`, which gives `layers` as a list (persister line 102), so `["layers"][0]` is the entry of layer 0.
- **F8, split (read).** The single-file path keeps every key of a layer: `wanted = [k for k in index if layer_owner(k, layers) == layer ...]` (`air_llm/airllm/utils.py` line 819), and the single-file index is every key of the file (line 617). The bias keys of the fixture therefore reach the layer shard.
- **F9, fixture (read).** `build_tiny_llama(dst, *, seed=0, config_overrides=None, extra_tensors=None)`. `config_overrides` is merged into the config (line 32). `torch.manual_seed(seed)` runs before the random tensors (line 42). `extra_tensors` is added after them (line 65) and every tensor is saved as float32 (line 67). Two checkpoints built with the same seed and different `extra_tensors` differ only in those tensors. Tensors built with `torch.full` draw no random numbers.
- **F10, test files (read).** `air_llm/tests/test_mlx_llama_generate.py` has 162 lines. Imports are lines 8 to 20, `PROMPT` is line 22, `tiny_dir` is lines 28 to 31, `test_missing_max_new_tokens_raises_today` is lines 70 to 74, the last test is `test_llama3_rope_keeps_input_dtype` (lines 159 to 162). `air_llm/tests/test_mlx_rope_theta.py` has 187 lines. `_base_config` (a `SimpleNamespace`) is lines 57 to 68, the class `TestMlxRopeTheta` starts at line 75, its last method `test_default_rope_type_is_none` is lines 175 to 183, and `if __name__` is line 186.
- **F11, other units (grep of `units/` and `plans/`).** The only units or plans that change the three files are the LMX chain and MTC-09 (`units/MTC-09-...`, one constructor line, after LMX-06). MXP-01 keeps the mock file unchanged. MTC-05 states that it does not change `airllm_llama_mlx.py`. Nothing else is shared.
- **F12, the venv.** `$HOME/.venvs/airllm-bonsai/bin/python` exists (Python 3.12, mlx 0.32.5, transformers 5.24.1).
- **F13, git.** `git diff cb14d68 HEAD` is empty for the three LMX test and class files, the fixture, and units LMX-04 to LMX-06. `git status --short` is empty at planning time. At revision (HEAD `c00eede`), `git diff 2be8e45 HEAD` touches only MTC-05 files and this plan, so the line numbers of F1 and F10 still hold.
- **F14, revision probe (run in `/tmp`, deleted afterwards; nothing installed, no repo write).** Confirms F2 and F3 end to end on mlx 0.32.5: `TransformerBlock.update` with a nested `attention.wq.bias` or `feed_forward.w1.bias` raises `ValueError: Module does not have parameter named "bias".`; `inspect.signature(nn.Module.update)` is `(self, parameters, strict=True)`. Two tiny checkpoints built as in step 6 (`BIAS_FLAGS`, `_bias_tensors(0.0)` and `_bias_tensors(0.5)`, same seed): `AutoConfig` gives both flags True, the layer-0 shard has `attention.wq` keys `['bias', 'weight']` in float16, the block update raises the `ValueError` above for both, and `generate(PROMPT, max_new_tokens=3)` raises it too (the predicted failures of AC 4 and AC 5). With the seven linears replaced by `bias=True` ones (simulating the fix), block 0 of the two checkpoints on the step-6 input `x` differs by 1.69 at most, far above `1e-2` (A2).

### 2.2 Assumed (not run)

- **A1.** After the change, all six acceptance criteria pass on Linux. The implementer runs them (section 4, step 7).
- **A2.** The zero-bias and 0.5-bias checkpoints differ by more than 1e-2 in block 0. Checked by simulation in the revision probe (F14: max difference 1.69); still to be confirmed with the real change in step 7.
- **A3.** `np.array(mx_array)` and `mx.array(np_float16)` work in this mlx, as the existing tests already use them.
- **A4.** Other families served by this class (Mistral) may set `attention_bias`; whether their HF code puts biases on the projections was not checked. The tests cover Llama only (OP-4).
- **A5.** `Module.update` is strict by default in mlx 0.32.4 (the floor of MXP-04) too. Only the wording of the "Why" depends on it (OP-5).

## 3. Files to change

1. `air_llm/airllm/airllm_llama_mlx.py` (changed, four places):
   - (a) `ModelArgs`: after `rope_scaling: Optional[dict] = None` (line 37), add `attention_bias: bool = False` and `mlp_bias: bool = False`.
   - (b) `get_model_args_from_config`: after `params["rope_scaling"] = _rope_scaling_from_config(config)` (line 129), add `params["attention_bias"] = getattr(config, "attention_bias", False)` and `params["mlp_bias"] = getattr(config, "mlp_bias", False)`.
   - (c) `Attention.__init__`: `bias=args.attention_bias` on the four linears `wq`, `wk`, `wv`, `wo` (lines 163 to 166).
   - (d) `FeedForward.__init__`: `bias=args.mlp_bias` on `w1`, `w2`, `w3` (lines 224 to 226).
   - Not changed: the constructor, `generate`, `model_generate`, `_coerce_to_mlx_array`, the RoPE branch (lines 167 to 179), `TransformerBlock`, `RMSNorm`.
2. `air_llm/tests/test_mlx_rope_theta.py` (changed): one method `test_bias_flags_are_copied` added to `TestMlxRopeTheta`, after `test_default_rope_type_is_none` (line 183) and before `if __name__`. No other line changes.
3. `air_llm/tests/test_mlx_llama_generate.py` (changed): appended after the last test (line 162). It holds one constant `BIAS_FLAGS`, three helpers `_bias_args`, `_bias_tensors`, `_block0_output`, and four tests. No line above line 162 changes.

Not changed: `air_llm/tests/mlx_llama_fixtures.py` (it already supports the need), `air_llm/airllm/persist/*`, `air_llm/airllm/utils.py`, `units/`, `modules/`, `docs/`, `plans/` other than this file. This plan file (`plans/LMX-04.md`) is the only file the planner writes; the orchestrator commits it.

## 4. Procedure

Step 0. Check the start state: `git status --short` prints nothing (except other agents' files, which are not touched), and `plans/LMX-03.md` says `status: done`. Set `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Do not install anything.

Step 1. Write the tests first (steps 5 and 6), then run them. Expect the failures of section 5 (before the code change, this is the fail-first check of D5). Record the observed error text.

Step 2. Code (a): in `ModelArgs`, add after line 37:
```python
    attention_bias: bool = False
    mlp_bias: bool = False
```

Step 3. Code (b): in `get_model_args_from_config`, add after line 129:
```python
    params["attention_bias"] = getattr(config, "attention_bias", False)
    params["mlp_bias"] = getattr(config, "mlp_bias", False)
```

Step 4. Code (c) and (d): change the seven constructions to pass the flags, for example `self.wq = nn.Linear(args.dim, args.n_heads * args.head_dim, bias=args.attention_bias)`; the same for `wk`, `wv`, `wo` (`bias=args.attention_bias`) and for `w1`, `w2`, `w3` (`bias=args.mlp_bias`). `Attention` and `FeedForward` both name the parameter `args`.

Step 5. Test in `test_mlx_rope_theta.py`, a method of `TestMlxRopeTheta`:
```python
    def test_bias_flags_are_copied(self):
        """AC 1 (L2): the bias flags are copied from the config; False when absent."""
        args = get_model_args_from_config(_base_config(rope_theta=500000, attention_bias=True, mlp_bias=True))
        self.assertIs(args.attention_bias, True)
        self.assertIs(args.mlp_bias, True)
        args = get_model_args_from_config(_base_config(rope_theta=500000))
        self.assertIs(args.attention_bias, False)
        self.assertIs(args.mlp_bias, False)
```

Step 6. Tests and helpers appended to `test_mlx_llama_generate.py`. Imports are local to the helpers, so the file's top lines do not change.
```python
BIAS_FLAGS = {"attention_bias": True, "mlp_bias": True}


def _bias_args(attention_bias=False, mlp_bias=False):
    from ..airllm.airllm_llama_mlx import ModelArgs
    return ModelArgs(dim=64, n_layers=1, head_dim=16, hidden_dim=128, n_heads=4,
                     n_kv_heads=2, norm_eps=1e-5, vocab_size=128, rope_theta=10000.0,
                     rope_traditional=False, rope_scaling=None,
                     attention_bias=attention_bias, mlp_bias=mlp_bias)


def _bias_tensors(value):
    """Bias tensors of the tiny Llama (two layers), all equal to value. Shapes from TINY_LLAMA_CONFIG."""
    import torch
    shapes = {"self_attn.q_proj": 64, "self_attn.k_proj": 32, "self_attn.v_proj": 32,
              "self_attn.o_proj": 64, "mlp.gate_proj": 128, "mlp.up_proj": 128, "mlp.down_proj": 64}
    return {f"model.layers.{i}.{name}.bias": torch.full((n,), value)
            for i in range(2) for name, n in shapes.items()}


def _block0_output(path, x):
    from ..airllm.airllm_llama_mlx import TransformerBlock
    from ..airllm.persist import ModelPersister
    model = AirLLMLlamaMlx(str(path))
    block = TransformerBlock(args=model.model_args)
    # ["layers"][0] is written directly, not through the LMX-06 helper, which does not exist yet
    block.update(ModelPersister.get_model_persister().load_model("model.layers.0", model.checkpoint_path)["layers"][0])
    out, _ = block(x)
    return np.array(out.astype(mx.float32))
```
The four tests:
- `test_modules_have_bias_when_flag_set()` (no fixture): `Attention(_bias_args(True, True))` and `FeedForward(...)`; `"bias" in m` for `wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3` (all true). With `_bias_args()`, all false. (AC 2.)
- `test_attention_bias_matches_numpy()`: random `W` (64 by 64) and `b` (64) as float32, set with `attn.wq.update({"weight": ..., "bias": ...})`, one token `x` of shape `(1, 1, 64)`; `np.abs(np.array(attn.wq(mx.array(x))) - (x @ W.T + b)).max() <= 1e-4`. Then the same for `FeedForward` with `ff.w1` (`W1` of shape 128 by 64, `b1` of length 128) against `x @ W1.T + b1`, same tolerance (D6). (AC 3.)
- `test_bias_changes_output(tmp_path, monkeypatch)`: `use_mlx_persister(monkeypatch)`; `x = mx.array(np.random.default_rng(3).standard_normal((1, 3, 64)).astype(np.float16))`; two checkpoints `tmp_path / "zero"` and `tmp_path / "half"`, each `build_tiny_llama(..., config_overrides=BIAS_FLAGS, extra_tensors=_bias_tensors(v))` with `v` equal to 0.0 and 0.5 (same seed, so only the biases differ); `assert np.abs(_block0_output(zero, x) - _block0_output(half, x)).max() > 1e-2`. (AC 4.)
- `test_tiny_model_with_bias_generates(tmp_path, monkeypatch)`: `use_mlx_persister(monkeypatch)`; the checkpoint with `BIAS_FLAGS` and `_bias_tensors(0.5)`; `assert isinstance(AirLLMLlamaMlx(str(path)).generate(PROMPT, max_new_tokens=3), str)`. (AC 5.)

Step 7. Run, from `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider`:
- `tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_bias_flags_are_copied`;
- `tests/test_mlx_llama_generate.py -k bias` (AC 2 to 5);
- `tests/test_mlx_llama_generate.py` (whole file, LMX-01 to LMX-03 tests too);
- `tests/test_mlx_rope_theta.py --noconftest` and `tests/test_mlx_rope_theta.py` (with the conftest).
Then `git status --short` must list only the three files of section 3 (plus `plans/LMX-04.md` for the planner).

Step 8 (optional mutation, as LMX-03 did). Put `bias=False` back on `wq`. AC 2, 3, 4 and 5 must fail. Revert.

## 5. One test for each acceptance criterion

Predicted failures before the change are from F2 and F3; those of AC 3 (a `Linear` without bias, F2), AC 4 and AC 5 (F14) were reproduced by probe. Step 1 records the real ones.

| AC | Test (T path) | Before the change (predicted) | After the change |
|---|---|---|---|
| 1 | `tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_bias_flags_are_copied`, with `--noconftest` | `AttributeError`: `ModelArgs` has no `attention_bias` | passes |
| 2 | `tests/test_mlx_llama_generate.py::test_modules_have_bias_when_flag_set` | assertion: no `bias` key in `wq` | passes; without the flags, no `bias` key |
| 3 | `::test_attention_bias_matches_numpy` | `ValueError: Module does not have parameter named "bias"` on `wq.update` | error at most `1e-4` for `wq` and for `w1` |
| 4 | `::test_bias_changes_output` | `ValueError` at the block update (both checkpoints) | outputs differ by more than `1e-2` |
| 5 | `::test_tiny_model_with_bias_generates` | `ValueError` at the first layer load | `generate` returns a `str` |
| 6 | `T tests/test_mlx_llama_generate.py` and `T tests/test_mlx_rope_theta.py --noconftest` | the existing tests pass | all pass |

## 6. Review parts

The plan is small, so it has one part.

- **Part 1 (the whole unit).** Steps 0 to 8 and the tests of AC 1 to AC 6 (`test_bias_flags_are_copied`, `test_modules_have_bias_when_flag_set`, `test_attention_bias_matches_numpy`, `test_bias_changes_output`, `test_tiny_model_with_bias_generates`, and the two whole-file runs). The reviewer checks:
  - The diff of `airllm_llama_mlx.py` has exactly four hunks, at `ModelArgs`, `get_model_args_from_config`, `Attention.__init__` (the four `bias=` arguments) and `FeedForward.__init__` (three). No other line changes, and nothing is imported.
  - The two test files only gain lines (the method at the end of `TestMlxRopeTheta`; the block appended after the last test of `test_mlx_llama_generate.py`).
  - Each test of section 5 fails with the code change reverted (step 1) and passes with it applied; the mutation of step 8 shows that the tests bind to the flags.
  - `test_mlx_rope_theta.py --noconftest` passes, which shows that the new code uses no `mlx` attribute the mock lacks.

## 7. Agreement with the other units

The chain on `air_llm/airllm/airllm_llama_mlx.py` is LMX-03 (done), LMX-04 (this plan), LMX-05, LMX-06, MTC-09. Each is a blocker of the next. Each edit below is anchored on content, so the result is correct in either order of two adjacent units.

- **LMX-03 (done).** The new `ModelArgs` fields go after `rope_scaling`, and the two `params` lines go after `params["rope_scaling"]`. The four `bias=` edits (lines 163 to 166) sit above the RoPE branch (lines 167 to 179), which this plan does not touch. The hunks are disjoint.
- **LMX-05 (after LMX-04).** It changes `_coerce_to_mlx_array`, the signature and the check of `generate` (default `max_new_tokens=20`), the two mask lines in `model_generate` (about lines 379 and 387), and it replaces `test_missing_max_new_tokens_raises_today` (lines 70 to 74). None of these overlaps with this plan. Its tests use the default config and `PROMPT`. This plan's tests pass `max_new_tokens=3` explicitly, so they hold with either default. Both append to the end of `test_mlx_llama_generate.py`: keep both blocks, LMX-04 first.
- **LMX-06 (after LMX-05).** It rewrites the constructor (`device=None`, the `compression` check, a `UserWarning` for `device` and `dtype`), removes the `sentencepiece` import, and adds `_layer_weights` at the two `["layers"][...]` sites in `model_generate`. `test_bias_changes_output` reads `["layers"][0]` directly. For layer 0 the shard gives a one-entry list, and the helper returns the same entry, so the test holds in both orders. This plan builds the model with no `device` or `dtype` argument, so LMX-06's warnings do not fire. The LMX-06 demo asks for "bias terms", which `test_tiny_model_with_bias_generates` provides. LMX-06 keeps the `import warnings` that LMX-02 added, and this plan does not use `warnings`.
- **MTC-09 (after LMX-06).** It adds `ModelPersister.require("mlx")` to the constructor, before the split. Every test of this plan calls `use_mlx_persister` before it constructs `AirLLMLlamaMlx`, so the global is an `MlxModelPersister` and `require("mlx")` accepts it. MTC-09 depends on no line this plan changes.
- **LMX-01, LMX-02 (done).** Their tests use the default config and are not affected. The new `getattr` lines do not warn, so LMX-02's warning tests keep their counts.
- **`test_mlx_rope_theta.py` chain (`units/README.md` line 177).** LMX-02, then LMX-03, then LMX-04. The new method is added at the end of `TestMlxRopeTheta`. In either order, the method is added after the last method present.
- **MXP-01.** It relies on the mock path of `test_mlx_rope_theta.py` (`--noconftest`). D7 keeps that path intact.
- **DAM-06 (deferred).** It runs a real Llama 3.1 checkpoint, which has no bias tensors, so the change is a no-op there.
- **BMX units, MTC units other than MTC-09.** No shared file (`units/README.md` lines 183 to 185; D12).

Unit text: the unit's "Why" says the output is wrong, which is not the observed failure; it is left unchanged and corrected here (D10). Its Decisions bullet 2, which marked `Module.update` as ASSUMED non-raising, was reworded by the revision (commit `4cc5bee`) to the CHECKED strict behaviour (F2, F3, F14). Its line numbers predate LMX-01 to LMX-03 (OP-3). The acceptance criteria do not depend on the "silent" claim: AC 4 asserts that the outputs differ after the fix, which holds either way.

## 8. Open points

- **OP-1. Missing bias tensors with a flag set.** A checkpoint that sets `attention_bias` or `mlp_bias` but has no matching tensors builds the module with mlx's random bias (F4), and the update does not touch it (the update only sets keys the shard has). The output is then wrong and no error is raised. D9 decides: no guard in this unit, because the unit's Scope asks for the flags only, and HF writes the tensors whenever it writes the flag. Options for later: raise when a layer shard lacks a bias key that the flag asks for, or zero the bias at construction. Both need a decision from the owner, and the first would be a loader check, which is out of this unit's scope.
- **OP-2. Dtype of a missing bias.** If OP-1 happens, the random bias is float32 while the shard weights are float16, so the linear output is promoted. Not checked. Part of the same hazard as OP-1.
- **OP-3. Stale line numbers.** The unit (lines 103 to 106, 154 to 156, 345 to 351), and the L2 row of `docs/apple-silicon-limitations.md` (lines 53 to 75, 103 to 106, 154 to 156), refer to the file before LMX-01 to LMX-03. This plan uses the current lines (F1) and anchors edits on content.
- **OP-4. Other families.** Mistral and other families served by `AirLLMLlamaMlx` are not tested for `attention_bias` (A4). The `getattr` default of `False` keeps their behaviour unchanged when the config does not set the flag.
- **OP-5. The mlx floor.** `Module.update` strictness was probed on 0.32.5 only (A5; F2, F14). The "Why" correction in D10 depends on it. The code change does not.
- **OP-6. `lm_head`.** Not in scope (unit Out of scope). Llama's `lm_head` has no bias in HF (not checked here).

## 9. Summary of checked and assumed

- Checked by probe in the existing venv (no install, no repo write): F14 (revision: nested strict update, predicted failures of AC 4 and AC 5, size of the bias effect), F2 (`Module.update` raises for a bias key on a bias-less `Linear`; `Linear(bias=True)` has a bias key), F5 (`AutoConfig` keeps both flags).
- Checked by reading: F1 (current lines), F3 (mlx `update`, strict default), F4 (mlx `Linear` init), F6 (HF placement), F7 (key map trace), F8 (split keeps bias keys), F9 (fixture), F10 (test files), F11 (other units), F13 (git state).
- Assumed: A1 to A5 (section 2.2).
