---
id: BMX-03
title: Map the pack keys to components without renaming, and ignore vision keys
module: bonsai-mlx
phase: phase:foundations
milestone: M2
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-01, BMX-02, BMX-05, BMX-07, BMX-09, BMX-12, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [BMX-04]
---

# BMX-03 — Key map and key index

## Why
The existing key map is a chain of global text replacements (`air_llm/airllm/persist/mlx_model_persister.py` lines 16 to 55, CHECKED). It turns `language_model.model.layers.0.linear_attn.in_proj_qkv.weight` into `language_layers.0.linear_attn.in_proj_qkv.weight` and renames `mlp`, `up_proj`, `q_proj` and the norms to Llama names (F12; doc section 7.5). The Bonsai pack needs its own key map (B18) that keeps the names and assigns each key to one component, and that leaves the vision and MTP tensors out (B11, B16).

## Scope
- New `air_llm/airllm/bonsai_mlx/keymap.py` with the `keymap.py` part of interface **I4**: `component_names`, `component_prefix`, `BonsaiKeyIndex` with `from_keys`, `components`, `ignored`, `keys_for`.
- `from_keys(keys, num_hidden_layers)`:
  - A key that starts with a component prefix of I1 belongs to that component; its local name is the key without the prefix.
  - A key that does not start with `language_model.` goes to `ignored`.
  - A key that starts with `language_model.` and matches no component raises `ValueError` naming the key (this includes `language_model.model.layers.<i>.` with `i >= num_hidden_layers`, and any `mtp` key under `language_model.`).
  - A component with no key raises `ValueError` naming the component.
- New test `air_llm/tests/test_bonsai_keymap.py`.

## Out of scope
- Reading the file (BMX-04). Checking shapes or dtypes (BMX-04, BMX-11). Any change to `mlx_model_persister.py`.

## Decisions
- Prefixes end with a dot, so `layers.1.` never matches `layers.10.`. Source: I1.
- Local names are the pack's own names (`mlp.up_proj.weight`, `self_attn.q_proj.signs`, `linear_attn.A_log`). The layer modules of BMX-08, BMX-10 and BMX-11 use the same attribute names, so no renaming table exists anywhere. Source: B18 ("Do not use the global replacement").
- An unknown `language_model.` key is an error, not ignored: a silent skip would hide a pack variant the class cannot run.
- `keymap.py` is pure Python: no `mlx`, no `safetensors`. The test passes literal key lists; its real-pack test reads the header with `safetensors.safe_open(framework="numpy")` and finds the pack as BMX-01 does.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_keymap.py::test_component_names_and_prefixes` asserts `component_names(2) == ["embed", "layers.0", "layers.1", "norm", "lm_head"]` and the four prefix forms of I1.
- [ ] `linux-local` `T tests/test_bonsai_keymap.py::test_names_are_kept` builds an index from a literal list and asserts `keys_for("layers.0")["linear_attn.in_proj_qkv.weight"] == "language_model.model.layers.0.linear_attn.in_proj_qkv.weight"` and that `mlp.up_proj.weight`, `self_attn.q_proj.weight` and `input_layernorm.weight` appear as local names unchanged (regression for F12).
- [ ] `linux-local` `T tests/test_bonsai_keymap.py::test_layer_1_does_not_take_layer_10` uses 11 layers and asserts `keys_for("layers.1")` holds no key of layer 10.
- [ ] `linux-local` `T tests/test_bonsai_keymap.py::test_vision_keys_are_ignored` asserts `vision_tower.pos_embed.weight` is in `ignored` and in no component.
- [ ] `linux-local` `T tests/test_bonsai_keymap.py::test_errors` asserts `ValueError` for: a key `language_model.mtp.x.weight`; a key of layer 2 when `num_hidden_layers` is 2; a key list without any `language_model.lm_head.` key.
- [ ] `linux-local (pack)` `T tests/test_bonsai_keymap.py::test_real_pack_header` asserts 67 components (`embed`, 64 layers, `norm`, `lm_head`), 32 keys in each layer, 4 in `embed`, 4 in `lm_head`, 1 in `norm`, 333 ignored keys, and 2390 keys in total.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new if missing; fixed content)
- `air_llm/airllm/bonsai_mlx/keymap.py` (new)
- `air_llm/tests/test_bonsai_keymap.py` (new)
