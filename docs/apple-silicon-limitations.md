# Limitations of AirLLM on Apple silicon Macs

## 1. Scope and method

- This document describes the limitations of AirLLM on a Mac with an Apple silicon chip.
- It also lists the changes that are required to run AirLLM on such a Mac.
- The findings come from reading the code and the model files.
- No test was run on Apple silicon.
- Each finding gives a file and a line number.
- Section 10 lists the points that need a test on Apple silicon.

## 2. Summary

- On a Mac, AirLLM uses only the MLX backend.
- MLX is the Apple machine-learning framework.
- The PyTorch MPS path cannot be reached through the public API.
- Only `LlamaForCausalLM` and `MistralForCausalLM` pass the architecture check.
- Model compression does not work.
- The README quick-start code fails.
- Each generated token reads all model weights from disk.
- Long prompts and long contexts need much memory.
- The Bonsai 2.5 MLX pack needs a new model class. The class needs a new cache and a new transform.
- The Bonsai pack is complete on disk. Its weight file is 8,595,477,990 bytes.

## 3. Why only Llama and Mistral pass

1. On macOS, `auto_model.py` checks the model architecture against a fixed list. Line 31 defines the list.
2. Lines 69 to 73 raise a `ValueError` for any other architecture.
3. The check runs after `AutoConfig` reads the model configuration. `AutoConfig` runs with `trust_remote_code=True`, so repository code can run first. The check is skipped when `architectures` is empty.
4. The Mac path uses one class that AirLLM defines by hand. The class is in `airllm_llama_mlx.py`.
5. The class has its own normalization, attention, feed-forward, and block code.
6. The class does not call a Hugging Face model.
7. The Linux and CUDA path works differently. Lines 933 to 939 of `airllm_base.py` pass the forward pass to the Hugging Face model.
8. On Linux, a new architecture works without new code. This is not true when its layout is non-standard.
9. Mistral passes the check because its block matches the Llama block. Lines 29 and 30 of `auto_model.py` say so.
10. The MLX library does not cause this limit.

## 4. Failures

A failure means the use case stops.

| ID | Failure | Location |
|---|---|---|
| F1 | The PyTorch MPS path cannot be reached through `AutoModel` on macOS. A direct import of `airllm.airllm_base` needs mlx. On macOS, the persister returns MLX arrays, so the torch base class fails as written. This was not run. | `auto_model.py` lines 65 to 74; `__init__.py` lines 8 to 10; `persist/model_persister.py` lines 17 to 26 |
| F2 | Only Llama and Mistral pass the check. A direct call to the MLX class skips the check. | `auto_model.py` lines 31, 69 to 73 |
| F3 | Compression fails. The code calls `.cuda()`, which needs an NVIDIA GPU. | `utils.py` lines 513 and 523 (`compress_layer_state_dict`); lines 118, 120, and 134 to 136 (`uncompress_layer_state_dict`) |
| F4 | Pre-quantized checkpoints fail. Quantization handling is commented out. Packed integers are cast to float16. | `airllm_llama_mlx.py` line 73 (commented out); `persist/mlx_model_persister.py` line 79 |
| F5 | Models with an explicit head dimension fail. Mistral-Nemo is an example. The failure point is not verified. | `airllm_llama_mlx.py` lines 40 to 41, 55 to 72 |
| F6 | A new install cannot import AirLLM until mlx is installed by hand. mlx is not declared. | `setup.py` lines 30 to 42; README |
| F7 | Intel Macs cannot install the declared stack. There is no `mlx` wheel for x86_64 macOS, and `torch` 2.4.0 has no macOS x86_64 wheel. No arm64 check exists in the code. | `airllm_llama_mlx.py` line 11; `__init__.py` lines 5 to 9 |
| F8 | The README quick-start fails. Line 109 raises for an unsupported architecture. `model.device` and `.sequences` do not exist on the MLX class. | `airllm_llama_mlx.py` lines 233, 302; README lines 109, 133, 138 |
| F9 | LoRA classes are not exported on macOS. The LoRA defaults are `cuda:0`. | `__init__.py` lines 8 to 10; `airllm_lora.py` lines 93, 400 |
| F10 | `inference_example.py` fails at import on macOS. | `inference_example.py` line 1 |
| F11 | The Bonsai pack fails. Its model type is not Llama or Mistral. | `auto_model.py` lines 31, 69 to 73; section 7 |
| F12 | The key mapping mangles Bonsai names. It is a global text replacement. | `persist/mlx_model_persister.py` lines 16 to 49 |
| F13 | The single-file split reads the whole weight file for each layer. A 16 GB Mac can run out of memory. | `utils.py` lines 787 to 803 |

## 5. Reduced behavior

The use case works, but with a lower quality or a higher cost.

### 5.1 Speed and memory

- Each token reloads every layer, the embedding, and the output head from disk.
- Generation is very slow for this reason. Disk speed was not measured.
- The MLX path does not prefetch. Disk reads do not overlap with compute in the code.
- The KV cache stores keys and values for every query head.
- This is four times the needed size for 8B models. It is eight times the needed size for 70B models.
- In float16, a 70B model needs about 10 GiB of KV cache at 4K tokens.
- Prefill builds a float32 score matrix for each layer.
- For 32 heads, the matrix is 0.54 GB at 2K tokens, 2.15 GB at 4K tokens, and 8.59 GB at 8K tokens.
- No MLX memory limit is set. No cache is cleared. No context length is checked.
- Splitting reads each whole shard into RAM. See `utils.py` lines 781 and 799.

### 5.2 Disk and split

- A Hub model with 16-bit weights needs about twice its size in disk space. One copy is the download. The other is the split copy.
- The free-space check (`utils.py` lines 473 to 496) needs free space of 1x the size of the files under the checkpoint path, for an uncompressed split. It needs 0.2813x for 4-bit and 0.5x for 8-bit (lines 486 and 488). It does not enforce twice the size. It runs only when `delete_original` is False and some layers need a copy (lines 703 to 704).
- The source shards are kept, because `delete_original` defaults to False.
- A float16 copy is also written. The copy is not compressed.
- The free-space check cannot see Hub shards before they download.
- The download ignore list does not cover `*.pth` or `original/*`. See `utils.py` lines 876 to 878.
- The index check looks for the `.bin` index before the safetensors index. See `utils.py` lines 591 to 597.
- `delete_original` raises `FileNotFoundError` on plain files. See `utils.py` lines 532 to 538, 762 to 766, and 827 to 830.
- For a sharded local model, the split stops after one source shard is deleted.
- For a single-file model, the error comes after all layers are saved.
- Hugging Face cache symlinks do not cause this error.

### 5.3 Generation

- `temperature` is accepted but never used. Decoding is always greedy. See lines 293, 304, 391, and 467 of `airllm_llama_mlx.py`.
- There is no end-of-sequence stop. Generation runs to `max_new_tokens` every time.
- The options `top_p`, `top_k`, `attention_mask`, and `streamer` are ignored. The code gives no warning.
- If `max_new_tokens` is omitted, the default is `None`. The call then raises `TypeError` after prefill. See line 297.
- The README always passes `max_new_tokens`.
- A one-dimensional token list fails with `IndexError` at `x.shape[1]`. See line 309. `_coerce_to_mlx_array`, lines 192 to 205, only converts the input to an MLX array.
- A batch size above 1 fails. Each yielded token has shape `[B]` (lines 391 and 399). `generate` calls `.item()` on each token at line 301, after the loop. The exact error text was not run.
- The code builds no padding mask. See line 309.

### 5.4 Model accuracy

- `rope_scaling` is never read. Llama 3.1 configs set `rope_scaling` to `llama3`, with factor 8.0, low_freq_factor 1.0, high_freq_factor 4.0, and original_max_position_embeddings 8192. The MLX class therefore uses plain RoPE. Its output can differ from the reference. The size of the difference was not measured.
- `rope_theta` is read only from the top level of the config. Newer transformers versions store it in `rope_parameters`. Without it, the code uses 10000. See lines 46 to 47 and 67 to 69.
- The `attention_bias` and `mlp_bias` flags are never read. All projections use `bias=False`. See lines 103 to 106 and 154 to 156.
- Sliding-window attention is not implemented. For Mistral checkpoints that use a window, the output is correct only up to the window length.
- All weights are stored as float16. Values above 65504 become infinity.
- The `device`, `dtype`, `max_seq_len`, and `prefetching` parameters are accepted but not used.
- The causal mask is cast to the default float before the weights load (line 317). A float32 mask promotes the scores and the residual stream. The first layer stores float16 keys and values. Later layers store float32. This follows from the code. It was not run.

### 5.5 Logs

- In decode steps, the log prints a layer index from the prefill loop. See lines 430 and 448.
- `record_memory` prints the wrong variable. See line 231.
- These log lines appear only when `show_memory_util` is True.

## 6. Required changes for Llama and Mistral

NECESSARY means the run fails or the output is wrong without the change.
RECOMMENDED means the run works, but the result is poor or the risk is high.
OPTIONAL means the change is useful but not needed.

| ID | Category | Change | Location |
|---|---|---|---|
| L1 | RECOMMENDED | Read `rope_theta` from `rope_parameters` when the top-level value is missing. Do not default to 10000 silently. The config for Llama 3.1 8B sets the top-level value, so this is not needed for that checkpoint. | `airllm_llama_mlx.py` lines 46 to 47, 67 to 69 |
| L2 | NECESSARY for checkpoints that set the flags | Pass `attention_bias` and `mlp_bias` to the linear layers. | `airllm_llama_mlx.py` lines 53 to 75, 103 to 106, 154 to 156 |
| L3 | RECOMMENDED | Create the causal mask after the weights load, or cast it to the loaded dtype. | `airllm_llama_mlx.py` lines 309, 315 to 317 |
| L4 | RECOMMENDED | Add a batch dimension when the input is one-dimensional. The failure is at line 309. | `airllm_llama_mlx.py` lines 192 to 205 (fix site); line 309 (failure) |
| L5 | NECESSARY on Macs with 16 GB or 32 GB of RAM | Load a single-file checkpoint once. Load only the keys of each layer. Do not reload the whole file for each layer. | `utils.py` lines 787 to 803 |
| L6 | RECOMMENDED | Check the safetensors index before the `.bin` index. | `utils.py` lines 591 to 597 |
| L7 | OPTIONAL | Add `*.pth` and `original/*` to the download ignore list. | `utils.py` lines 876 to 878 |
| L8 | RECOMMENDED | Reject or warn on `device` and `dtype`. Set the MLX device default to `None`. | `airllm_llama_mlx.py` lines 233 to 236 |
| L9 | OPTIONAL | Remove the unused `SentencePieceProcessor` import. | `airllm_llama_mlx.py` line 13 |
| L10 | OPTIONAL | Index layers by name, not by list position. | `airllm_llama_mlx.py` lines 348, 438 |
| L11 | RECOMMENDED | Give `max_new_tokens` a default value, or raise a clear error. | `airllm_llama_mlx.py` lines 290, 297 |
| L12 | NECESSARY for Llama 3.1 and later | Read `rope_scaling` with `rope_type` `llama3`. Apply it to the RoPE frequencies. The MLX `nn.RoPE` call must accept custom frequencies, which needs a checked mlx version. | `airllm_llama_mlx.py` lines 32 to 33, 53 to 72, 107 to 109 |

## 7. Required changes for the Bonsai 2.5 MLX pack

### 7.1 What the pack contains

The pack is in `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/`. Its model type is `prism_hadamard_qwen35`.

- The weight file `model.safetensors` is complete. It is 8,595,477,990 bytes, which matches `files.json`.
- The file has 2390 tensors. The dtypes are F16 for 1137 tensors, F32 for 851, and U32 for 402.
- The 402 U32 tensors are the packed 2-bit weights. Each packed module also has `.scales`, `.biases`, and `.signs`.
- The `.signs` tensors are present for all 402 modules. Their key format is `language_model.<path>.signs`.
- `A_log` is F32, with shape `[48]`.
- The tokenizer files, the chat template, the generation config, the preprocessor files, `runtime/`, and `mtp/` are all present.
- The `runtime/artifact.py` file rejects schema version 2. This pack is schema version 2. Do not use that file as the loader.
- `runtime/vision_artifact.py` has no schema check. It may load this pack, but it needs mlx-vlm. This was not tested.

### 7.2 Architecture

The text model has 64 layers. The hidden size is 5120. The vocabulary is large, and the output head is not tied to the embedding.

Layer `i` is a full-attention layer when `(i + 1) % 4 == 0`. Those are layers 3, 7, 11, and so on up to 63. That is 16 layers. The other 48 layers are Gated DeltaNet (GDN) layers.

| ID | Category | Change | Reference |
|---|---|---|---|
| B2 | NECESSARY | Add the layer dispatch. Use full attention or GDN by layer index. | mlx-vlm `models/qwen3_5/language.py` line 1257 |
| B3 | NECESSARY | Use an explicit head dimension of 256. Do not derive it. | `config.json` field `head_dim`; `language.py` line 948 |
| B4 | NECESSARY | Apply RMSNorm of width 256 to queries and keys, per head, before RoPE. | `language.py` lines 972 to 973, 1042 to 1043 |
| B5 | NECESSARY | Apply RoPE to the first 64 dimensions only. Use `rope_theta` = 1e7 from `rope_parameters`. | `language.py` lines 976 to 979 |
| B6 | NECESSARY | Split the doubled query projection into query and gate, per head. Multiply the attention output by the sigmoid of the gate before `o_proj`. | `language.py` lines 1024, 1037 to 1040 |
| B7 | OPTIONAL | Add mRoPE. Text-only input does not need it. | `language.py` lines 1086 to 1091 |
| B12 | DONE | The tokenizer, chat template, generation config, and preprocessor files are present. | Pack directory |
| B13 | DONE | The weight file is complete. | Pack directory |

### 7.3 Gated DeltaNet layers

Each GDN layer has 16 key heads of width 128 and 48 value heads of width 128. The value width is 6144. The key width is 2048. The convolution width is 10240.

| ID | Category | Change | Reference |
|---|---|---|---|
| B19 | NECESSARY | Use the contiguous split of mixed channels into query, key, and value. Map value head `h` to key head `h // 3`. | `language.py` lines 1221 to 1228; `gated_delta.py` lines 387 to 389 |
| N3 | NECESSARY | Add the GDN cache. Each GDN layer keeps a 3-row convolution window and a float32 recurrent state of shape `[1, 48, 128, 128]`. Each full-attention layer keeps keys and values. | mlx-vlm `models/cache.py` lines 989, 1077 to 1120; `language.py` lines 2046 to 2047 |
| N4 | NECESSARY | Add GDN prefill. The reference loops token by token on other backends. Use the Metal kernel or the chunked path for speed. | `gated_delta.py` lines 298 to 356, 434 to 525, 587 to 594 |
| N7 | RECOMMENDED | Normalize queries and keys as the reference does. Keys become unit L2. Queries are scaled by `1/sqrt(128)`. | `language.py` lines 1164 to 1171 |
| N6 | NECESSARY | Keep `A_log` in float32. | `safetensors` dtype F32; `language.py` lines 2070 to 2077 |

The recurrence for each value head is as follows. The state `S` has shape `[Dv, Dk]`.

1. Multiply `S` by the decay `g`.
2. Compute `kv = S k`.
3. Compute `delta = (v - kv) * beta`.
4. Add `delta k^T` to `S`.
5. Compute the output `y = S q` with the updated `S`.

The decay is `g = exp(-exp(A_log) * softplus(a + dt_bias))`. The gate is `beta = sigmoid(b)`. Source: `gated_delta.py` lines 285 to 290 and 408 to 414.

The output is an RMS norm over the value width, multiplied by SiLU of `z`. Then `out_proj` maps 6144 to 5120. Source: `language.py` lines 106 to 125 and 1250 to 1251.

The GDN norm weight is loaded as-is. It has no `+1` offset. Source: `qwen3_5.py` lines 27 to 33 and 167 to 171.

### 7.4 Hadamard rotation

The packed linear layers rotate their inputs at run time. They do not undo the rotation at load time.

| ID | Category | Change | Reference |
|---|---|---|---|
| B10 | NECESSARY | For each packed linear, multiply the input by `signs`, apply the normalized block Hadamard transform with block size 1024, then apply `quantized_matmul`. | mlx-vlm `models/prism_hadamard_qwen35/prism_hadamard_qwen35.py` lines 11 to 23, 45 to 65 |
| N1 | NECESSARY | Port `HadamardQuantizedLinear` with the same math. | Same file, lines 36 to 58 |
| N2 | NECESSARY | Port `HadamardQuantizedEmbedding`. It dequantizes the selected rows, then applies the inverse rotation: the Hadamard transform, then `signs`. The output head is also a packed linear. | Same file, lines 61 to 80; `config.json` manifest |

Details:

- The rotation uses `mx.hadamard_transform` with scale `1 / sqrt(1024)`.
- The packed weights use the MLX layout. The weight is uint32. The scales and biases are float16. The group size is 128. The bit width is 2. The mode is affine.
- Every packed module has block size 1024. The input widths are 5120, 6144, and 17408. All three divide by 1024.
- The runtime code in `runtime/runtime.py` uses the same math. `runtime/artifact.py` cannot load schema 2.
- Do not use `runtime/artifact.py` as the loader. `runtime/vision_artifact.py` may load the pack, but it needs mlx-vlm. This was not tested. Use the mlx-vlm code as the reference.

The packed modules are the 144 linear-attention projections (`in_proj_qkv`, `in_proj_z`, and `out_proj`), the 192 MLP projections, the 64 attention projections (`q`, `k`, `v`, `o` in 16 layers), the output head, and the embedding. The two small GDN projections `in_proj_a` and `in_proj_b` stay dense.

### 7.5 Weight names and keys

| ID | Category | Change | Reference |
|---|---|---|---|
| B18 | NECESSARY | Use a separate key map for this pack. The pack keys start with `language_model.model.` and `language_model.lm_head.`. Do not use the global replacement. | `persist/mlx_model_persister.py` lines 16 to 55; mlx-vlm `qwen3_5.py` lines 15 to 23 |

The current key map rewrites `language_model.model.layers.0.linear_attn.in_proj_qkv.weight` to `language_layers.0.linear_attn.in_proj_qkv.weight`. It rewrites the MLP names into Llama names. The Bonsai pack does not use those names.

### 7.6 Loading

| ID | Category | Change | Reference |
|---|---|---|---|
| N8 | NECESSARY | Keep the stored dtype of each tensor. Do not cast all tensors to float16. The U32 tensors and the F32 tensors would be corrupted. | `persist/mlx_model_persister.py` line 79 |
| N9 | NECESSARY | Read the model settings directly from `config.json`. The settings are nested under `text_config`. | `airllm_llama_mlx.py` lines 53 to 62, 254 to 256 |
| N10 | NECESSARY | Load the weights for one layer at a time, with the `language_model.model.layers.<i>.` prefix. Use `safe_open` or a key filter. | `utils.py` lines 787 to 803 |
| B9 | NECESSARY | Keep the 2-bit affine weights packed. Never cast packed tensors to float16. | `config.json` field `quantization`; `mlx_model_persister.py` line 79 |
| B11 | NOT NEEDED | The vision tensors are outside the layer prefixes. The split skips them. | `config.json` field `components`; `utils.py` split loop |
| B16 | NOT NEEDED | The multi-token prediction head is not used. | `config.json` field `components` |
| B8 | NOT NEEDED | The pack uses schema 2. Its norms already include the offset. No `+1` shift is needed. | mlx-vlm `prism_hadamard_qwen35.py` lines 121 to 135 |

### 7.7 Gate and generation

| ID | Category | Change | Reference |
|---|---|---|---|
| B1 | NECESSARY | Route `prism_hadamard_qwen35` to the new class. Read the config before the architecture check. | `auto_model.py` lines 31, 49 to 50, 62 to 74; `airllm_llama_mlx.py` lines 254 to 256 |
| B14 | NECESSARY for chat output | Stop at the end-of-sequence tokens `248046` and `248044`. | `generation_config.json` |
| B15 | RECOMMENDED | Apply `top_k` 20, `top_p` 0.95, and `temperature` 1.0 for sampling. | `generation_config.json` |

## 8. Required changes for packaging, tests, CI, and docs

| ID | Category | Change | Location |
|---|---|---|---|
| P1 | NECESSARY | Declare `mlx` for macOS arm64 only. Use the marker `sys_platform == "darwin" and platform_machine == "arm64"`. | `setup.py` lines 30 to 42 |
| P2 | RECOMMENDED | Declare `psutil` and `numpy`. | `setup.py` lines 30 to 42 |
| P3 | RECOMMENDED | Add a note that the root `requirements.txt` is not the Mac path. Line 4 pins `accelerate` to v0.20.3, which conflicts with `setup.py` line 34 on every OS. Line 1 pins `bitsandbytes==0.39.0`. That wheel has no macOS library, and `setup.py` treats it as optional (line 39). Lines 7 and 8 pin `scikit-learn` and `sentencepiece`. Their macOS arm64 wheels cover CPython 3.8 to 3.11 only. | `requirements.txt` lines 1, 4, 7, 8; `setup.py` lines 34, 39; `README.md` lines 183 to 192 |
| P4 | RECOMMENDED | Raise a clear `ImportError` when the machine is not arm64. Name Intel and Rosetta. | `__init__.py` lines 5 to 9 |
| P5 | RECOMMENDED | Replace the "native Python" advice with an arm64 check command. | `README.md` line 188 |
| P6 | NECESSARY | Skip the CUDA-only tests when CUDA is not available. | `tests/test_compression.py` lines 20 to 21, 47 to 49 |
| P7 | RECOMMENDED | Guard the test modules that import `airllm` when mlx is not installed. Use `pytest.importorskip("mlx.core")` or an equivalent guard. | `tests/test_automodel.py` line 6; `tests/test_check_space.py` line 8; `tests/test_compression.py` line 7; `tests/test_default_device.py` lines 5 to 6; `tests/test_expert_streaming_compression.py` lines 8 to 9 |
| P8 | RECOMMENDED | Make `tests/test_mlx_input_types.py` skip when mlx is missing. It skips only when the platform is not darwin. Mock the network call at line 29 of `tests/test_automodel.py`. Update the expected class names at lines 18, 23, and 24, which are stale. | `tests/test_mlx_input_types.py` line 5; `tests/test_automodel.py` lines 18, 23, 24, 29 |
| P9 | RECOMMENDED | Add an MLX test that builds a tiny random Llama model and calls `generate`. Three MLX test files exist, but none builds a model or calls `generate`. | `tests/test_mlx_*.py` |
| P10 | RECOMMENDED | Add a CI job on an arm64 macOS runner. Run the tests from `air_llm/`. | `.github/workflows/` |
| P11 | RECOMMENDED | Add a Linux test job. | `.github/workflows/` |
| P12 | NECESSARY | Replace the README quick start for Mac with a Llama or Mistral example. | `README.md` lines 109, 133, 138 |
| P13 | RECOMMENDED | Correct the macOS section. The current text says Mac runs the same code as Linux. | `README.md` lines 185 to 187 |
| P14 | RECOMMENDED | Raise `ValueError` when compression is set on the Mac class. | `airllm_llama_mlx.py` lines 233 to 234 (parameter) and line 249 (call) |
| P15 | RECOMMENDED | Document Mistral with an explicit head dimension as unsupported, or fix it with L1 and B3. | `airllm_llama_mlx.py` lines 53 to 75 |
| P16 | OPTIONAL | No Japanese change is needed. `README_ja.md` describes a different project. | `README_ja.md` |
| P17 | RECOMMENDED | Fix the broken link. A space sits between `]` and `(`. | `README.md` line 192 |

## 9. Order of work

1. Do L1 and L2 for checkpoints that set those fields. Do L12 for Llama 3.1 and later. Do L4 for one-dimensional input.
2. Do P1 and P6. They make the install and the tests work on Apple silicon.
3. Do P10. It runs the tests on Apple silicon in CI.
4. Do L3, L5, L6, L8, and L11. They fix memory, download, and generation issues.
5. Do P12 and P13. They correct the README for the Llama path.
6. Do F12 and N9. They change the key map and the config reading.
7. Do N10 and N8. They change the loader so each layer loads only its own keys, and keep each dtype.
8. Do B1, B9, B10, N1, and N2. They add the packed modules and the rotation.
9. Do B2 to B6, B19, N3, N4, N6, and N7. They add the layer types and the cache.
10. Compare the Bonsai output with the mlx-vlm output for the same prompt. Section 10 lists the open points.
11. Do the other items in sections 6 to 8 as needed.

## 10. Points that need a test on Apple silicon

| Point | Why it matters | How to check |
|---|---|---|
| MLX default float dtype | Sets the dtype of the causal mask. A float32 mask can promote the residual stream, and the keys and values from the second layer onward. | Run `python -c "import mlx.nn as nn; print(nn.Embedding(8,8).weight.dtype)"`. Then print `cache[0][0].dtype` and `cache[1][0].dtype` after the prefill loop, before the decode loop (about lines 355 to 406). |
| Softmax buffer reuse in MLX | Sets the prefill peak memory | Read `mx.metal.get_peak_memory()` during prefill |
| Failure point for Mistral-Nemo layouts | Confirms F5 | Run one checkpoint. Read the first traceback. |
| Bias terms | Confirms the bias finding | Compare logits with the Hugging Face reference |
| Error on Intel | Confirms F7 | Run on an Intel Mac |
| Decode speed | Sets the effect of the reload finding | Time one decode step. Measure SSD read speed. |
| Effect of `rope_scaling` on output | Confirms the RoPE finding | Compare logits with the reference |
| Bonsai output | Confirms the new class | Compare the first logits and the first 20 tokens with mlx-vlm for one prompt |
| Bonsai memory | Confirms L5 and N10 | Read peak memory while splitting and while decoding |
| Bonsai prefill speed | Confirms N4 | Time prefill for 2K tokens |

## 11. Corrections to earlier statements

- The Ollama source in the workspace has no Hadamard code. Ollama does not apply the transform that this pack requires.
- Earlier text said that Ollama runs the Bonsai MLX build. The source does not show that. Only the layout is supported.
- The Japanese README describes Anima. It is not an AirLLM Mac guide.
- Earlier text cited line 73 for pre-quantized checkpoints. That line is commented out.
- Earlier text said AirLLM never reads `head_dim`. The code never copies it from the config. The effect is the same.
- Earlier text said the Hadamard transform is undone when the weights load. It is applied to the inputs at run time.
- Earlier text said the pack lacked `runtime/`. The pack now has it. Its `artifact.py` cannot load schema 2.
- Earlier text said a `+1` norm offset is needed. Schema 2 does not need it.
- Earlier text said the sigmoid gate was unclear. The reference uses a sigmoid.
- Earlier text said the vision tensors are needed. The split skips them.
- Earlier text said Llama 3.1 and later use plain RoPE. Llama 3.1 configs set `rope_scaling`.
- Earlier text said the one-dimensional token error is at lines 192 to 205. It is at line 309.
- Earlier text said a batch size above 1 can fail. It fails at line 301.
- Earlier text said lines 575 to 577 are CUDA calls. They are not. The CUDA calls are at lines 118, 120, and 134 to 136, and at lines 513 and 523.
- Earlier text said the architecture check runs before any download. `AutoConfig` fetches the config first.
- Earlier text said the MPS path cannot run on macOS. It is not reached through `AutoModel`. The base-class route was not tested.

## 12. Glossary

- **AirLLM:** A Python library that runs large language models one layer at a time.
- **MLX:** The Apple machine-learning framework.
- **mlx-vlm:** An MLX library for vision-language models. Its Bonsai code is the reference used here.
- **MPS:** The Apple GPU backend for PyTorch.
- **KV cache:** Stored keys and values for past tokens. Attention reuses them.
- **Prefill:** The first pass over the prompt tokens.
- **Decode:** The pass that generates one new token at a time.
- **RoPE:** Rotary position encoding. It adds position information to queries and keys.
- **Shard:** One file of a split model.
- **Gated DeltaNet (GDN):** A recurrent layer type. It keeps a state instead of a KV cache.
- **Hadamard transform:** A fixed orthogonal transform. The Bonsai pack applies it to the inputs of packed layers.
- **Group size:** The number of weights that share one scale in a quantized tensor.
- **Schema 2:** The version of the Bonsai pack format. It is not the same as the loader version of `runtime/artifact.py`.
