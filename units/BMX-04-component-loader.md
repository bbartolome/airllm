---
id: BMX-04
title: Load one component at a time from model.safetensors in its stored dtypes
module: bonsai-mlx
phase: phase:foundations
milestone: M2
deferred: false
blocked_by: [BMX-02, BMX-03]
parallel_with: [BMX-06, BMX-08, BMX-10, "Llama MLX llama3 rope_scaling (LMX-03)", "Mac torch compat Compression guard (MTC-04)", "MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
unblocks: [BMX-11, BMX-13]
---

# BMX-04 — Component loader

## Why
The MLX persister casts every tensor to float16 when it saves (`air_llm/airllm/persist/mlx_model_persister.py` line 79, CHECKED). That destroys the U32 packed weights and the F32 tensors of the pack (N8, B9, F4). The split loads the whole single weight file for every layer (`air_llm/airllm/utils.py` lines 787 to 803, CHECKED), which is 8.6 GB per layer here (F13). N10 asks to load one layer at a time by its key prefix, with `safe_open` or a key filter.

## Scope
- New `air_llm/airllm/bonsai_mlx/loader.py` with the `loader.py` part of interface **I4**: `BonsaiWeights.open`, `.index`, `.path`, `.load`.
- `open(pack_dir, config)`: checks that `<pack_dir>/model.safetensors` exists (`FileNotFoundError` otherwise), reads the key list with `safetensors.safe_open(path, framework="numpy")`, builds `BonsaiKeyIndex.from_keys(keys, config.num_hidden_layers)`. It reads no tensor.
- `load(component)`: opens the file with `safetensors.safe_open(path, framework="mlx")`, reads exactly the keys of `index.keys_for(component)` through one private method `_read_tensor(handle, full_key)`, returns `{local_name: mx.array}`, and calls `mx.eval` on the arrays before the file is closed.
- Checks in `load`, each a `ValueError` naming the key: a local name that ends with `.signs` (or equals `signs`) must hold only `-1` and `+1`; a tensor whose sibling `scales` exists (a packed `weight`) must be `uint32`; `scales` and `biases` must be `float16`.
- An unknown component name raises `KeyError`.
- New test `air_llm/tests/test_bonsai_loader.py`.

## Out of scope
- Building modules from the arrays (BMX-11, BMX-14). Caching arrays between calls: there is none. A split copy on disk.

## Decisions
- `safe_open` with `framework="mlx"` returns the stored dtype for U32, F16 and F32. CHECKED (V7), and on the real pack (V14).
- No array is cast. Source: N8, B9, N6.
- The file is opened per `load` call and closed again, so no handle outlives a layer. ASSUMED (A4): `get_tensor` reads only that tensor's bytes; DAM-03 measures the peak.
- The signs check is the loader's. Source: `prism.py` lines 124 to 134 check the signs in `sanitize`. CHECKED on the real `gate_proj` (V14).
- `_read_tensor` is the single read point so that a test can count reads.
- The dtype checks are needed because `load_weights(strict=True)` does not check dtypes (V8).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_loader.py::test_every_tensor_is_bitwise_equal` loads every component of `tiny_pack_dir` and compares each array (dtype and bytes, through `np.array`) with the tensor read by `safetensors.safe_open(framework="numpy")`.
- [ ] `linux-local` `T tests/test_bonsai_loader.py::test_stored_dtypes` asserts for `layers.0`: `linear_attn.in_proj_qkv.weight` is `mx.uint32`, `…scales` and `…biases` are `mx.float16`, `…signs`, `linear_attn.A_log`, `linear_attn.conv1d.weight` and `input_layernorm.weight` are `mx.float32`.
- [ ] `linux-local` `T tests/test_bonsai_loader.py::test_reads_only_the_component` wraps `_read_tensor` with a counter and asserts that `load("layers.3")` reads exactly the 32 full keys of `index.keys_for("layers.3")`, and that `open` reads none.
- [ ] `linux-local` `T tests/test_bonsai_loader.py::test_vision_decoys_are_never_loaded` asserts no component returns a key that contains `vision_tower`.
- [ ] `linux-local` `T tests/test_bonsai_loader.py::test_bad_signs_raise` rewrites one `signs` tensor of a copy of the tiny pack with a `0.5` and asserts `ValueError` naming that key; `test_bad_dtype_raises` stores one packed `weight` as `float16` and asserts `ValueError`.
- [ ] `linux-local` `T tests/test_bonsai_loader.py::test_missing_file` asserts `FileNotFoundError` for a directory without `model.safetensors`.
- [ ] `linux-local (pack)` `T tests/test_bonsai_loader.py::test_real_pack_layer0` loads `layers.0` of the real pack and asserts 32 arrays, a total of 109,990,784 bytes (`sum(a.nbytes)`), `linear_attn.in_proj_qkv.weight` is `uint32 (10240, 320)`, `linear_attn.conv1d.weight` is `float32 (10240, 4, 1)`, `linear_attn.A_log` is `float32 (48,)`, and `mlp.down_proj.signs` is `float32 (17408,)`.

## Files
- `air_llm/airllm/bonsai_mlx/loader.py` (new)
- `air_llm/tests/test_bonsai_loader.py` (new)
