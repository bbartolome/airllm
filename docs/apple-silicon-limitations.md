# Limitations of AirLLM on Apple silicon Macs

## 1. Scope and method

- This document describes the limitations of AirLLM on a Mac with an Apple silicon chip.
- It also lists the changes that are required to run AirLLM on such a Mac.
- The findings come from reading the code and the model files.
- No test was run on Apple silicon.
- Each finding gives a file and a line number.
- Section 9 lists the points that need a test on Apple silicon.

## 2. Summary

- On a Mac, AirLLM uses only the MLX backend.
- MLX is the Apple machine-learning framework.
- The PyTorch MPS path cannot be reached through the public API.
- Only `LlamaForCausalLM` and `MistralForCausalLM` pass the architecture check.
- Model compression does not work.
- The README quick-start code fails.
- Each generated token reads all model weights from disk.
- Long prompts and long contexts need much memory.
- The Bonsai 2.5 MLX pack needs new model code. It also needs a transform that AirLLM does not have.

## 3. Why only Llama and Mistral pass

1. On macOS, `auto_model.py` checks the model architecture against a fixed list. Line 31 defines the list.
2. Lines 69 to 73 raise a `ValueError` for any other architecture.
3. The check runs before any download starts.
4. The Mac path uses one class that AirLLM defines by hand. The class is in `airllm_llama_mlx.py`.
5. The class has its own normalization, attention, feed-forward, and block code.
6. The class does not call a Hugging Face model.
7. The Linux and CUDA path works differently. Lines 933 to 939 of `airllm_base.py` pass the forward pass to the Hugging Face model.
8. On Linux, a new architecture works without new code. This is not true when its layout is non-standard.
9. Mistral passes the check because its block matches the Llama block. Lines 28 and 29 of `auto_model.py` say so.
10. The MLX library does not cause this limit.

## 4. Failures

A failure means the use case stops.

| ID | Failure | Location |
|---|---|---|
| B1 | The PyTorch MPS path cannot run on macOS. | `auto_model.py` lines 65 to 74; `__init__.py` lines 5 to 10 |
| B2 | Only Llama and Mistral pass the check. A direct call to the MLX class skips the check. | `auto_model.py` lines 31, 69 to 73 |
| B3 | Compression fails. The code calls `.cuda()`, which needs an NVIDIA GPU. | `utils.py` lines 513, 523, 575 to 577 |
| B4 | Pre-quantized checkpoints fail. Quantization handling is commented out. Packed integers are cast to float16. | `airllm_llama_mlx.py` line 73 (commented out); `persist/mlx_model_persister.py` line 79 |
| B5 | Models with an explicit head dimension fail. Mistral-Nemo is an example. The failure point is not verified. | `airllm_llama_mlx.py` lines 40 to 41, 55 to 72 |
| B6 | A new install cannot import AirLLM until mlx is installed by hand. mlx is not declared. | `setup.py` lines 30 to 42; README |
| B7 | Intel Macs fail or fail with an unclear message. No arm64 check exists. | `airllm_llama_mlx.py` line 11; `__init__.py` lines 5 to 9 |
| B8 | The README quick-start fails. `model.device` and `.sequences` do not exist on the MLX class. | `airllm_llama_mlx.py` lines 233, 302; README lines 133, 138 |
| B9 | LoRA training is not available on macOS. The default device is `cuda:0`. | `__init__.py` lines 8 to 10; `airllm_lora.py` line 93 |
| B10 | `inference_example.py` fails at import on macOS. | `inference_example.py` line 1 |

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
- For a single-file checkpoint, the split reloads the whole file for each module. See `utils.py` lines 786 to 803.

### 5.2 Disk and split

- A Hub model needs about twice its size in disk space.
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
- A one-dimensional token list fails with `IndexError`. See `_coerce_to_mlx_array`, lines 192 to 205.
- A batch size above 1 can fail at `.item()`. Line 301 calls it. The exact error was not run.
- The code builds no padding mask. See line 309.

### 5.4 Model accuracy

- `rope_scaling` is never read. Llama 3.1 and later use plain RoPE.
- `rope_theta` is read only from the top level of the config. Newer transformers versions store it in `rope_parameters`. Without it, the code uses 10000. See lines 46 to 47 and 67 to 69.
- The `attention_bias` and `mlp_bias` flags are never read. All projections use `bias=False`. See lines 103 to 106 and 154 to 156.
- Sliding-window attention is not implemented. For Mistral checkpoints that use a window, the output is correct only up to the window length.
- All weights are stored as float16. Values above 65504 become infinity.
- The `device`, `dtype`, `max_seq_len`, and `prefetching` parameters are accepted but not used.
- The causal mask is cast before the weights load. If the default float is float32, the residual stream can become float32. This is not verified.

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
| L1 | NECESSARY | Read `rope_theta` from `rope_parameters`. Do not default to 10000. | `airllm_llama_mlx.py` lines 46 to 47, 67 to 69 |
| L2 | NECESSARY for checkpoints that set the flags | Pass `attention_bias` and `mlp_bias` to the linear layers. | `airllm_llama_mlx.py` lines 53 to 75, 103 to 106, 154 to 156 |
| L3 | RECOMMENDED | Create the causal mask after the weights load, or cast it to the loaded dtype. | `airllm_llama_mlx.py` lines 309, 315 to 317 |
| L4 | RECOMMENDED | Add a batch dimension when the input is one-dimensional. | `airllm_llama_mlx.py` lines 192 to 205 |
| L5 | RECOMMENDED | Load a single-file checkpoint once. Do not reload it for each module. | `utils.py` lines 786 to 803 |
| L6 | RECOMMENDED | Check the safetensors index before the `.bin` index. | `utils.py` lines 591 to 597 |
| L7 | RECOMMENDED | Add `*.pth` and `original/*` to the download ignore list. | `utils.py` lines 876 to 878 |
| L8 | RECOMMENDED | Reject or warn on `device` and `dtype`. Set the MLX device default to `None`. | `airllm_llama_mlx.py` lines 233 to 236 |
| L9 | OPTIONAL | Remove the unused `SentencePieceProcessor` import. | `airllm_llama_mlx.py` line 13 |
| L10 | OPTIONAL | Index layers by name, not by list position. This is needed only if layer indexing changes. | `airllm_llama_mlx.py` lines 348, 438 |
| L11 | RECOMMENDED | Give `max_new_tokens` a default value, or raise a clear error. | `airllm_llama_mlx.py` lines 290, 297 |

## 7. Required changes for the Bonsai 2.5 MLX pack

The pack model type is `prism_hadamard_qwen35`. Its text layers use the Qwen3.5 layout.

### 7.1 Model layout

| ID | Category | Change | Reference |
|---|---|---|---|
| B2 | NECESSARY | Add hybrid layers. Layers where `(i + 1) % 4 == 0` use full attention. The other 48 layers use Gated DeltaNet. | Ollama `mlxrunner/model/qwen3_5/qwen3_5.go` lines 394 to 403, 930 to 980, 1117 to 1161 |
| B3 | NECESSARY | Use an explicit head dimension of 256. Do not derive it. | `qwen3_5.go` lines 48, 1068 to 1072 |
| B4 | NECESSARY | Apply RMSNorm of width 256 to queries and keys, per head, before RoPE. | `qwen3_5.go` lines 1079 to 1080 |
| B5 | NECESSARY | Apply RoPE to the first 64 dimensions only. Use `rope_theta` = 1e7. | `qwen3_5.go` lines 285 to 308, 1090 |
| B6 | NECESSARY | Split the doubled query projection into query and gate. Multiply the output by the gate before `o_proj`. | `qwen3_5.go` lines 1068 to 1072, 1110 to 1113 |
| B7 | OPTIONAL | Add mRoPE. Text-only input does not need it. | `vision.go` lines 488 to 495 |
| B8 | NECESSARY, not verified | Check whether the `+1` norm offset applies. The rule depends on the conv1d shape in the safetensors header. | `qwen3_5.go` lines 833 to 861 |
| B19 | NECESSARY, not verified | Apply the grouped value-head order from the pack. The order is not defined in the files that were read. | `hadamard.json` key `gdn_v_grouped`; `config.json` key `gdn_activation_layout` |
| B18 | NECESSARY | Use the pack's tensor names. The pack uses the `language_model.` prefix. AirLLM uses other prefixes. | `airllm_llama_mlx.py` lines 211 to 215 |

### 7.2 Weights and transform

| ID | Category | Change | Reference |
|---|---|---|---|
| B9 | NECESSARY | Keep the 2-bit affine weights packed. Use bits = 2, group size = 128, mode = affine. Never cast packed tensors to float16. | `config.json` key `quantization`; `mlx_model_persister.py` line 79 |
| B10 | NECESSARY | Undo the signed block Hadamard transform on each of the 402 modules in `config.json`. | `hadamard.json`; the README says the language weights need it |

B10 details:

- The transform is `normalized-sylvester-walsh-hadamard`.
- The block size is 1024.
- The file lists 401 rotated weight names and 28672 sign values.
- The sign widths are 5120, 6144, and 17408. They sum to 28672.
- The order and direction are defined in `runtime/artifact.py`.
- That file is listed in `files.json` but was not present at the last check.
- Neither the Ollama source nor AirLLM applies this transform.

### 7.3 Gate, tokenizer, and output

| ID | Category | Change | Reference |
|---|---|---|---|
| B1 | NECESSARY | Route `prism_hadamard_qwen35` to the new class. | `auto_model.py` lines 31, 49 to 50, 62 to 74 |
| B11 | OPTIONAL | Skip the vision tensors for text-only use. | `config.json` key `components` |
| B12 | PREREQUISITE | Download the tokenizer files, the chat template, and the runtime directory. | `files.json` |
| B13 | PREREQUISITE | Finish the download of `model.safetensors`. | `files.json` |
| B14 | NECESSARY for chat output | Stop at the end-of-sequence tokens `248046` and `248044`. | `generation_config.json` |
| B15 | RECOMMENDED | Apply `top_k` 20, `top_p` 0.95, and `temperature` 1.0 for sampling. | `generation_config.json` |
| B16 | OPTIONAL | Skip the multi-token prediction head. | `config.json` key `components` |

### 7.4 Gate behavior

- The pack has no top-level `architectures` key.
- An empty architecture string skips the check at `auto_model.py` lines 69 to 73.
- For this pack, transformers 5.22.1 raises an error first, because it does not know the model type.
- Other transformers versions were not checked.
- Fix the empty-string case in the gate anyway. See line 69.

## 8. Required changes for packaging, tests, CI, and docs

| ID | Category | Change | Location |
|---|---|---|---|
| P1 | NECESSARY | Declare `mlx` for macOS arm64 only. Use the marker `sys_platform == "darwin" and platform_machine == "arm64"`. | `setup.py` lines 30 to 42 |
| P2 | RECOMMENDED | Declare `psutil` and `numpy`. | `setup.py` lines 30 to 42 |
| P3 | RECOMMENDED | Add a note that the root `requirements.txt` is not the Mac path. Its pins conflict on Mac. | `requirements.txt` lines 1 and 4; `README.md` lines 183 to 192 |
| P4 | RECOMMENDED | Raise a clear `ImportError` when the machine is not arm64. Name Intel and Rosetta. | `__init__.py` lines 5 to 9 |
| P5 | RECOMMENDED | Replace the "native Python" advice with an arm64 check command. | `README.md` line 188 |
| P6 | NECESSARY | Skip the CUDA-only tests when CUDA is not available. | `tests/test_compression.py` lines 20 to 21, 47 to 49 |
| P7 | RECOMMENDED | Skip mlx-dependent test modules when mlx is not installed. | `tests/` first `airllm` imports (lines 5 to 8) |
| P8 | RECOMMENDED | Skip the MLX input-type test unless mlx is installed. Mock the network calls in the auto-model test. | `tests/test_mlx_input_types.py` line 5; `tests/test_automodel.py` lines 6 to 21 |
| P9 | RECOMMENDED | Add MLX tests with a tiny random Llama model and a tiny tokenizer. | `tests/test_mlx_*.py` |
| P10 | RECOMMENDED | Add a CI job on an arm64 macOS runner. Run the tests from `air_llm/`. | `.github/workflows/` |
| P11 | RECOMMENDED | Add a Linux test job. | `.github/workflows/` |
| P12 | NECESSARY | Replace the README quick start for Mac with a Llama or Mistral example. | `README.md` lines 109, 133, 138 |
| P13 | RECOMMENDED | Correct the macOS section. The current text says Mac runs the same code as Linux. | `README.md` lines 185 to 187 |
| P14 | RECOMMENDED | Raise `ValueError` when compression is set on the Mac class. | `airllm_llama_mlx.py` line 248 |
| P15 | RECOMMENDED | Document Mistral with an explicit head dimension as unsupported, or fix it with L1 and B3. | `airllm_llama_mlx.py` lines 53 to 75 |
| P16 | OPTIONAL | No Japanese change is needed. `README_ja.md` describes a different project. | `README_ja.md` |

## 9. Points that need a test on Apple silicon or a source file

| Point | Why it matters | How to check |
|---|---|---|
| MLX default float dtype | Sets the KV cache size | Run `python -c "import mlx.nn as nn; print(nn.Embedding(8,8).weight.dtype)"` |
| Softmax buffer reuse in MLX | Sets the prefill peak memory | Read `mx.metal.get_peak_memory()` during prefill |
| Failure point for Mistral-Nemo layouts | Confirms B5 | Run one checkpoint. Read the first traceback. |
| Bias terms | Confirms the bias finding | Compare logits with the Hugging Face reference |
| Error on Intel | Confirms B7 | Run on an Intel Mac |
| Decode speed | Sets the effect of the reload finding | Time one decode step. Measure SSD read speed. |
| Effect of `rope_scaling` on output | Confirms the RoPE finding | Compare logits with the reference |
| Norm offset (B8) | Decides the norm weights | Read the conv1d shape in `model.safetensors` after the download |
| Grouped value order (B19) | Decides the GDN row order | Read `runtime/artifact.py` or the reference source |
| Hadamard order and direction (B10) | Decides the weight transform | Read `runtime/artifact.py` after the download |
| Gate on transformers versions (B1) | Confirms the gate order | Run `AutoConfig.from_pretrained` with the pack on the target version |

## 10. Order of work

1. Do L1, L2, and L4 first. They fix the Llama path for newer checkpoints.
2. Do P1 and P6. They make the install and the tests work on Apple silicon.
3. Do P10. It runs the tests on Apple silicon in CI.
4. Do L3, L5, L6, L7, L8, and L11. They fix memory, download, and generation issues.
5. Do P12 and P13. They correct the README for the Llama path.
6. Finish the Bonsai download. Then read `runtime/artifact.py`.
7. Do B1, B9, and B10. They are needed before any Bonsai output can be checked.
8. Do B2 to B6, B8, B18, and B19. They add the layout.
9. Compare Bonsai output with the reference from section 9.
10. Do the other items in sections 6 to 8 as needed.

## 11. Corrections to earlier statements

- The Ollama source in the workspace has no Hadamard code. Ollama does not apply the transform that this pack requires.
- Earlier text said that Ollama runs the Bonsai MLX build. The source does not show that. Only the layout is supported.
- The Japanese README describes Anima. It is not an AirLLM Mac guide.
- Earlier text cited line 73 for pre-quantized checkpoints. That line is commented out.
- Earlier text said AirLLM never reads `head_dim`. The code never copies it from the config. The effect is the same.

## 12. Glossary

- **AirLLM:** A Python library that runs large language models one layer at a time.
- **MLX:** The Apple machine-learning framework.
- **MPS:** The Apple GPU backend for PyTorch.
- **KV cache:** Stored keys and values for past tokens. Attention reuses them.
- **Prefill:** The first pass over the prompt tokens.
- **Decode:** The pass that generates one new token at a time.
- **RoPE:** Rotary position encoding. It adds position information to queries and keys.
- **Shard:** One file of a split model.
- **Gated DeltaNet (GDN):** A recurrent layer type that keeps a state instead of a KV cache.
- **Hadamard transform:** A fixed orthogonal transform. The Bonsai pack applies it to some weights.
- **Group size:** The number of weights that share one scale in a quantized tensor.
