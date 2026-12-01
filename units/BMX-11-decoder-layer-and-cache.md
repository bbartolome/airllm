---
id: BMX-11
title: MLP, decoder layer dispatch by index, and the cache for both layer types
module: bonsai-mlx
phase: phase:layers
milestone: M3
deferred: false
blocked_by: [BMX-04, BMX-08, BMX-10]
parallel_with: [BMX-13, BMX-24, "Llama MLX generate input handling (LMX-05)"]
unblocks: [BMX-14]
---

# BMX-11 — Decoder layer and cache

## Why
A decoder layer is either a GDN layer or a full-attention layer, chosen by its index (B2), followed by a packed SwiGLU MLP. The MLX Llama class has one block type only (`air_llm/airllm/airllm_llama_mlx.py` lines 162 to 183, CHECKED). The generation code also needs one cache object for both layer types (N3). This unit is the first place where the weights branch (fixture, key map, loader) and the math branch (packed modules, attention, GDN) meet.

## Scope
- New `air_llm/airllm/bonsai_mlx/block.py`:
  - `BonsaiMLP(config, layer_idx)`: `gate_proj`, `up_proj` (`hidden → intermediate`) and `down_proj` (`intermediate → hidden`) built with `make_linear` and the paths `model.layers.<i>.mlp.<name>`. `__call__(x) = down_proj(nn.silu(gate_proj(x)) * up_proj(x))`.
  - `BonsaiDecoderLayer` of interface **I6**: `is_linear = config.is_linear_layer(layer_idx)`; `linear_attn = BonsaiGatedDeltaNet(config, layer_idx)` or `self_attn = BonsaiAttention(config, layer_idx)`; `input_layernorm` and `post_attention_layernorm` are `nn.RMSNorm(hidden, eps=config.rms_norm_eps)`; `mlp = BonsaiMLP(config, layer_idx)`.
  - `__call__(x, state, offset)`: `r, new_state = linear_attn(input_layernorm(x), state)` or `self_attn(input_layernorm(x), state, offset)`; `h = x + r`; return `h + mlp(post_attention_layernorm(h))` and `new_state`.
- New `air_llm/airllm/bonsai_mlx/cache.py`: `BonsaiCache` and `make_cache` of interface **I6** (`layers = [None] * config.num_hidden_layers`, `offset = 0`).
- New test `air_llm/tests/test_bonsai_block.py`.

## Out of scope
- Loading and freeing layers in a loop (BMX-14). The embedding, the final norm and the output head (BMX-14).

## Decisions
- Dispatch. Source: `language.py` lines 1254 to 1292 (`is_linear = (layer_idx + 1) % full_attention_interval != 0`, the two norms, the residual form). CHECKED by reading.
- MLP. Source: `language.py` lines 1097 to 1105 and `activations.py` lines 7 to 9 (`swiglu(gate, x) = silu(gate) * x`). CHECKED by reading.
- The norms are `nn.RMSNorm` with the stored weight, no offset (B8).
- Only one of `linear_attn` and `self_attn` exists on a layer, so `load_weights(strict=True)` accepts exactly the 32 keys of that layer type (I1). `strict=True` rejects missing names, extra names and wrong shapes. CHECKED (V8).
- `BonsaiCache.offset` is the single source of the position; layers do not derive it from the state. `BonsaiCache` holds no `mlx` module, only arrays.
- The cache is one list for both layer types. Source: `language.py` lines 2046 and 2047 (`ArraysCache(size=2)` for GDN layers, `KVCache()` otherwise); N3.

## Acceptance criteria
- [x] `linux-local` `T tests/test_bonsai_block.py::test_dispatch` builds the 8 layers of the tiny config and asserts `is_linear` is False for 3 and 7 only, that those two have `self_attn` and no `linear_attn`, and the others the reverse.
- [x] `linux-local` `T tests/test_bonsai_block.py::test_every_tiny_layer_loads_strict` does, for each `i` in `0..7`: `layer = BonsaiDecoderLayer(cfg, i)`; `layer.load_weights(list(weights.load(f"layers.{i}").items()), strict=True)`; then asserts `layer.mlp.gate_proj.weight.dtype == mx.uint32` and, for GDN layers, `layer.linear_attn.A_log.dtype == mx.float32`. `cfg` and `weights` come from `tiny_pack_dir`.
- [x] `linux-local` `T tests/test_bonsai_block.py::test_layer_forward_and_state` runs layer 0 and layer 3 of the tiny pack on a random `(1, 5, 512)` input: outputs are finite, shape `(1, 5, 512)`; the state of layer 0 is a GDN state and of layer 3 a KV state (shapes of I6).
- [x] `linux-local` `T tests/test_bonsai_block.py::test_prefill_equals_prefill_plus_decode` for layer 0 and for layer 3: position 5 of a 6-token prefill equals a 5-token prefill plus one decode call with `offset=5`: `<= 1e-3` relative.
- [x] `linux-local` `T tests/test_bonsai_block.py::test_mlp_matches_numpy` re-computes `down(silu(gate) * up)` in NumPy from the three module outputs: `<= 1e-4` relative.
- [x] `linux-local` `T tests/test_bonsai_block.py::test_make_cache` asserts 8 `None` entries and `offset == 0`.
- [x] `linux-local (pack)` `T tests/test_bonsai_block.py::test_real_pack_layer_loads_strict` is parametrized over the layer index `0` and `3`. Each case builds `BonsaiDecoderLayer(real_cfg, i)`, loads the one component `layers.<i>` of the real pack with `strict=True`, runs it on a random `(1, 2, 5120)` float16 input, asserts the output is finite, and drops the layer. One case reads one component (about 110 MB; V14).

## Demo (M3)
`T tests/test_bonsai_block.py -q` passes: one GDN layer and one full-attention layer of the tiny pack load from disk with their stored dtypes and give the same last-token output for prefill and for prefill plus decode. With the real pack present, layers 0 and 3 of the 27B model load and run on the Linux CPU backend.

## Files
- `air_llm/airllm/bonsai_mlx/block.py` (new)
- `air_llm/airllm/bonsai_mlx/cache.py` (new)
- `air_llm/tests/test_bonsai_block.py` (new)
