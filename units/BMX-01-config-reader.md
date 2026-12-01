---
id: BMX-01
title: Read the pack config.json into BonsaiConfig, with the reference validation
module: bonsai-mlx
phase: phase:foundations
milestone: M2
deferred: false
blocked_by: ["MLX platform conftest and MLX test guards (MXP-01)"]
parallel_with: [BMX-02, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12, "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Mac torch compat base class requires safetensors (MTC-03)"]
unblocks: [BMX-08, BMX-10, BMX-13]
---

# BMX-01 — Config reader

## Why
The pack's `config.json` has `model_type` `prism_hadamard_qwen35` and nests the text settings under `text_config` (N9). `AutoConfig.from_pretrained` raises `ValueError` for it (CHECKED, V11), and `get_model_args_from_config` reads top-level attributes only (`air_llm/airllm/airllm_llama_mlx.py` lines 53 to 62, CHECKED). The head dimension must be read, not derived (B3); `rope_theta` is under `rope_parameters` (B5). Every later unit needs one typed config object.

## Scope
- New `air_llm/airllm/bonsai_mlx/config.py` with interface **I2** of `modules/bonsai-mlx.md`: `BONSAI_MODEL_TYPE`, `read_raw_config`, `is_bonsai_config`, `load_bonsai_config`, `BonsaiConfig` with `from_raw`, `is_linear_layer`, `rotary_dim`, `key_dim`, `value_dim`, `conv_dim`.
- `from_raw` validation, each failure a `ValueError` that names the field:
  - `model_type == "prism_hadamard_qwen35"`; `schema_version == 2`; `base_model_type == "qwen3_5"`; `tensor_namespace == "mlx-vlm-qwen3_5"`; `gdn_activation_layout == "grouped"`; `quantization == {"bits": 2, "group_size": 128, "mode": "affine"}`; `modules` not empty.
  - `text_config` present, with every field of I2; `head_dim` present; `rope_parameters.rope_theta` and `rope_parameters.partial_rotary_factor` present.
  - `text_config.attention_bias` is False; `tie_word_embeddings` is False (top level and `text_config`, where present).
  - `linear_num_value_heads % linear_num_key_heads == 0`.
  - When `text_config.layer_types` is present, entry `i` is `"linear_attention"` exactly when `is_linear_layer(i)`.
  - Each record of `modules` has `path`, `block`, `embedding`, `dtype`; `dtype == "float16"`; no path twice; `block in (0, 512, 1024, 2048, 4096)`.
- `packed_blocks` maps each `path` to its `block`; `embedding_paths` holds the paths with `embedding: true`.
- New test `air_llm/tests/test_bonsai_config.py`.

## Out of scope
- `generation_config.json` (BMX-12). The key layout of the weights (BMX-03). Reading from the Hub (BMX-17).
- `vision_config`, `mtp_*`, the image and video token ids: read by nobody, not validated (B11, B16).

## Decisions
- The config is read with `json`, not with `transformers`. Source: N9; V11.
- The validation list mirrors the reference. Source: `prism/config.py` lines 16 to 27 (schema 2, base type, namespace, layout, quantization, modules); `prism.py` lines 92 to 111 (duplicates, dtype, no output bias). CHECKED by reading.
- `rotary_dim = int(head_dim * partial_rotary_factor)`. Source: `language.py` line 976. CHECKED.
- `is_linear_layer(i)` is `(i + 1) % full_attention_interval != 0`. Source: `language.py` line 1257; doc section 7.2. CHECKED against the pack: `layer_types[3]` and `layer_types[7]` are `full_attention`.
- `head_dim` missing is an error, not `hidden_size // num_attention_heads`. Source: B3 (5120 / 24 is not 256).
- The dataclass is frozen and holds no `mlx` object; `config.py` does not import `mlx` (module layout rule).
- The test builds its raw dicts inline; it does not use `tests/bonsai_fixtures.py`, because BMX-02 is a parallel unit. Its real-pack test finds the pack with `os.environ.get("BONSAI_PACK_DIR")` or `<repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_config.py::test_from_raw_minimal` builds a raw dict with the `TINY_TEXT_CONFIG` values of I3 and two module records, and asserts every field and the four derived properties (`rotary_dim` 32, `key_dim` 128, `value_dim` 1536, `conv_dim` 1792).
- [ ] `linux-local` `T tests/test_bonsai_config.py::test_layer_dispatch` asserts `is_linear_layer` is False exactly for `i` in `(3, 7)` when there are 8 layers and the interval is 4.
- [ ] `linux-local` `T tests/test_bonsai_config.py::test_validation_errors` is parametrized over: wrong `model_type`, `schema_version` 1, missing `head_dim`, missing `rope_parameters.rope_theta`, `quantization.bits` 4, empty `modules`, a duplicate module path, a module `dtype` of `float32`, `attention_bias` True, `tie_word_embeddings` True, a `layer_types` list that breaks the interval rule, `gdn_activation_layout` `ungrouped`. Each case raises `ValueError` whose text contains the field name.
- [ ] `linux-local` `T tests/test_bonsai_config.py::test_is_bonsai_config` asserts True for `{"model_type": "prism_hadamard_qwen35"}` and False for `{"model_type": "llama"}` and `{}`.
- [ ] `linux-local` `T tests/test_bonsai_config.py::test_config_module_does_not_import_mlx` runs a subprocess that imports `airllm.bonsai_mlx.config` by file path with `importlib.util` and asserts `"mlx" not in sys.modules`.
- [ ] `linux-local (pack)` `T tests/test_bonsai_config.py::test_real_pack_config` asserts: `hidden_size` 5120, `intermediate_size` 17408, `num_hidden_layers` 64, `vocab_size` 248320, `num_attention_heads` 24, `num_key_value_heads` 4, `head_dim` 256, `rope_theta` 1e7, `rotary_dim` 64, `key_dim` 2048, `value_dim` 6144, `conv_dim` 10240, `linear_conv_kernel_dim` 4, the attention layers are `3, 7, …, 63` (16 of them), `len(packed_blocks) == 402`, every block is 1024, `embedding_paths == {"model.embed_tokens"}`.

## Files
- `air_llm/airllm/bonsai_mlx/__init__.py` (new if missing; fixed content, see the module file)
- `air_llm/airllm/bonsai_mlx/config.py` (new)
- `air_llm/tests/test_bonsai_config.py` (new)
