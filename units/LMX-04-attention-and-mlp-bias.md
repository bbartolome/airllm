---
id: LMX-04
title: Pass attention_bias and mlp_bias to the linear layers
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
deferred: false
blocked_by: [LMX-03]
parallel_with: ["Bonsai MLX component loader (BMX-04)", "Bonsai MLX packed embedding (BMX-06)", "Bonsai MLX gated full attention (BMX-08)", "Bonsai MLX GDN layer (BMX-10)"]
unblocks: [LMX-05]
---

# LMX-04 — Bias flags

## Why
The MLX class builds every projection with `bias=False` and never reads `attention_bias` or `mlp_bias` (`air_llm/airllm/airllm_llama_mlx.py` lines 103 to 106 and 154 to 156, CHECKED). A checkpoint that sets one of the flags has bias tensors; today they are loaded into modules that have no bias, so the output is wrong (L2, NECESSARY for checkpoints that set the flags).

## Scope
- `ModelArgs` gets `attention_bias: bool = False` and `mlp_bias: bool = False`. `get_model_args_from_config` copies `config.attention_bias` and `config.mlp_bias` with `getattr(config, name, False)`.
- `Attention`: `wq`, `wk`, `wv`, `wo` use `bias=args.attention_bias`. `FeedForward`: `w1`, `w2`, `w3` use `bias=args.mlp_bias`.
- Tests appended to `air_llm/tests/test_mlx_llama_generate.py` and one to `air_llm/tests/test_mlx_rope_theta.py` (the config copy, mock path).

## Out of scope
- A bias on the output head or the embedding. A logit comparison with a real checkpoint (DAM-06).

## Decisions
- The key map already carries bias names: `map_torch_to_mlx` replaces substrings, so `model.layers.0.self_attn.q_proj.bias` becomes `layers.0.attention.wq.bias` (`persist/mlx_model_persister.py` lines 16 to 55, CHECKED by reading). No persister change is needed.
- `l.update(weights)` at the two `TransformerBlock` load sites of `model_generate` sets whatever keys the shard has. With `bias=True` the module owns a `bias` parameter that the update replaces. CHECKED (mlx 0.32.5): `Module.update` is strict by default, so today a shard with bias keys loaded into a module without a `bias` parameter raises `ValueError: Module does not have parameter named "bias".` (the fault is a load failure, not a silent one); the test `test_bias_changes_output` proves the fix. Reworded by revision of LMX-04 on 2026-12-01. The old text was: "`l.update(weights)` at lines 346 to 349 sets whatever keys the shard has. With `bias=True` the module owns a `bias` parameter that the update replaces. ASSUMED: `Module.update` on a module without a `bias` attribute does not raise today (that is why the fault is silent); the test `test_bias_changes_output` proves the fix either way.". See plans/DECISIONS.md.
- The fixture adds bias tensors through `extra_tensors` and the flags through `config_overrides` (J1).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_bias_flags_are_copied` asserts `args.attention_bias is True` and `args.mlp_bias is True` for a config that sets them, and False by default. Passes with `--noconftest`.
- [ ] `linux-local` `T tests/test_mlx_llama_generate.py::test_modules_have_bias_when_flag_set` builds `Attention(args)` and `FeedForward(args)` with both flags and asserts `"bias" in module.wq` and `"bias" in module.w1`; without the flags, neither.
- [ ] `linux-local` `::test_attention_bias_matches_numpy` sets random weights and biases on an `Attention` with one token and compares `wq(x)` with `x @ W.T + b` in NumPy: `<= 1e-4`.
- [ ] `linux-local` `::test_bias_changes_output` builds two tiny checkpoints with `attention_bias` and `mlp_bias` true: one with zero bias tensors, one with bias tensors of value 0.5. It runs the first block of each (`TransformerBlock` loaded from the shard of layer 0, as lines 345 to 351 do) on the same input and asserts the outputs differ by more than `1e-2`.
- [ ] `linux-local` `::test_tiny_model_with_bias_generates` asserts `generate(ids, max_new_tokens=3)` returns a `str` for the checkpoint with biases.
- [ ] `linux-local` `T tests/test_mlx_llama_generate.py` and `T tests/test_mlx_rope_theta.py --noconftest` pass.

## Files
- `air_llm/airllm/airllm_llama_mlx.py`
- `air_llm/tests/test_mlx_llama_generate.py`
- `air_llm/tests/test_mlx_rope_theta.py`
