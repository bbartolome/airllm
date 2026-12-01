---
id: LMX-02
title: Read rope_theta from rope_parameters and warn on the 10000 fallback
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: ["Bonsai MLX config reader (BMX-01)", "Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX key map and key index (BMX-03)", "Bonsai MLX Hadamard transform and packed linear (BMX-05)", "Bonsai MLX partial RoPE (BMX-07)", "Bonsai MLX gated delta recurrence (BMX-09)", "Bonsai MLX sampler and generation defaults (BMX-12)", LMX-01, "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [LMX-03]
---

# LMX-02 — rope_theta from rope_parameters

## Why
`get_model_args_from_config` reads `rope_theta` only from the top level of the config (`air_llm/airllm/airllm_llama_mlx.py` lines 67 to 69, CHECKED). Newer transformers versions store it in `rope_parameters`. When it is missing, `sanitize_config` sets 10000 without a word (lines 46 and 47, CHECKED). For a Llama 3 checkpoint that is a wrong base and silently wrong output (L1; doc section 5.4).

## Scope
- In `get_model_args_from_config`: when the top-level `rope_theta` is None or absent, read `config.rope_parameters["rope_theta"]` (`rope_parameters` may be a dict, None or absent).
- When neither exists: `warnings.warn` a `UserWarning` that says `rope_theta` was not found and 10000 is used, then use 10000.
- Append tests to `air_llm/tests/test_mlx_rope_theta.py`.

## Out of scope
- `rope_scaling` (LMX-03). The head dimension (F5).

## Decisions
- A missing value warns and falls back; it does not raise. Source: L1 ("Do not default to 10000 silently"); the existing test `test_missing_theta_falls_back_to_10000` (lines 76 to 79, CHECKED) pins the fallback value, and it stays green.
- The top-level value wins when both exist, as today.
- Only `warnings` from the standard library is used, so the mocked-`mlx` path keeps working (module decision).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_theta_from_rope_parameters` asserts `rope_theta == 500000` for a config with `rope_parameters={"rope_theta": 500000, "rope_type": "default"}` and no top-level value.
- [ ] `linux-local` `::test_top_level_wins` asserts the top-level 500000 is used when `rope_parameters` says 10000.
- [ ] `linux-local` `::test_missing_theta_warns` asserts one `UserWarning` whose text contains `rope_theta`, and the value 10000.
- [ ] `linux-local` `::test_no_warning_when_present` asserts no warning for a config with a top-level value.
- [ ] `linux-local` `T tests/test_mlx_rope_theta.py` passes with the conftest, and `T tests/test_mlx_rope_theta.py --noconftest` passes too (mock path).

## Files
- `air_llm/airllm/airllm_llama_mlx.py`
- `air_llm/tests/test_mlx_rope_theta.py`
