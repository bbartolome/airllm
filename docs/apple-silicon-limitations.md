# Limitations of AirLLM on Apple silicon Macs

## 1. Scope and method

- This document describes the limitations of AirLLM on a Mac with an Apple silicon chip.
- The findings come from reading the code.
- No test was run on Apple silicon.
- Each finding gives a file and a line number.
- Section 7 lists the points that need a test on Apple silicon.

## 2. Summary

- On a Mac, AirLLM uses only the MLX backend.
- MLX is the Apple machine-learning framework.
- The PyTorch MPS path cannot be reached through the public API.
- Only `LlamaForCausalLM` and `MistralForCausalLM` pass the architecture check.
- Model compression does not work.
- The README quick-start code fails.
- Each generated token reads all model weights from disk.
- Long prompts and long contexts need much memory.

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
10. The MLX library does not cause this limit. Ollama implements other architectures on MLX.

## 4. Failures

A failure means the use case stops.

| ID | Failure | Location |
|---|---|---|
| B1 | The PyTorch MPS path cannot run on macOS. | `auto_model.py` lines 65 to 74; `__init__.py` lines 5 to 10 |
| B2 | Only Llama and Mistral pass the check. A direct call to the MLX class skips the check. | `auto_model.py` lines 31, 69 to 73 |
| B3 | Compression fails. The code calls `.cuda()`, which needs an NVIDIA GPU. | `utils.py` lines 513, 523, 575 to 577 |
| B4 | Pre-quantized checkpoints fail. Packed integers are cast to float16. | `airllm_llama_mlx.py` line 73; `persist/mlx_model_persister.py` line 79 |
| B5 | Models with an explicit head dimension fail. Mistral-Nemo is an example. The failure point is not verified. | `airllm_llama_mlx.py` lines 40 to 41 |
| B6 | A new install cannot import AirLLM until mlx is installed by hand. mlx is not declared. | `setup.py` lines 30 to 42; README |
| B7 | Intel Macs fail. No arm64 check exists. The failure probably occurs at the mlx import. | `airllm_llama_mlx.py` line 11 |
| B8 | The README quick-start fails. `model.device` and `.sequences` do not exist on the MLX class. | `airllm_llama_mlx.py` lines 233, 302; README |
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

### 5.2 Disk and split

- A Hub model needs about twice its size in disk space.
- The source shards are kept, because `delete_original` defaults to False.
- A float16 copy is also written. The copy is not compressed.
- The free-space check cannot see Hub shards before they download.
- `delete_original` raises `FileNotFoundError` on plain files. See `utils.py` lines 532 to 538, 762 to 766, and 827 to 830.
- For a sharded local model, the split stops after one source shard is deleted.
- For a single-file model, the error comes after all layers are saved.
- Hugging Face cache symlinks do not cause this error.

### 5.3 Generation

- `temperature` is accepted but never used. Decoding is always greedy. See lines 293, 304, 391, and 467 of `airllm_llama_mlx.py`.
- There is no end-of-sequence stop. Generation runs to `max_new_tokens` every time.
- The options `top_p`, `top_k`, `attention_mask`, and `streamer` are ignored. The code gives no warning.
- If `max_new_tokens` is omitted, the call raises `TypeError`. This happens after prefill. See line 297.
- The README always passes `max_new_tokens`.
- A batch size above 1 can fail at `.item()`. Line 301 calls it. The exact error was not run.
- The code builds no padding mask. See line 309.

### 5.4 Model accuracy

- `rope_scaling` is never read. Llama 3.1 and later use plain RoPE.
- Bias and sliding-window settings are never read. All projections use `bias=False`.
- Sliding-window attention is not implemented. For Mistral checkpoints that use a window, the output is correct only up to the window length.
- All weights are stored as float16. Values above 65504 become infinity.
- The `device`, `dtype`, `max_seq_len`, and `prefetching` parameters are accepted but not used.

### 5.5 Logs

- In decode steps, the log prints a layer index from the prefill loop. See lines 430 and 448.
- `record_memory` prints the wrong variable. See line 231.
- These log lines appear only when `show_memory_util` is True.

## 6. Tests, CI, and documentation

- No test runs a model on MPS. See `tests/test_default_device.py` lines 34 to 38.
- CI runs on Ubuntu only. CI runs no tests.
- The MLX persister, the split, and `generate()` have no tests.
- A full test run on a Mac without mlx fails at collection.
- `test_compression.py` calls `.cuda()` without a skip. See lines 20 and 21.
- The README memory figures (4, 6, and 12 GB) are for NVIDIA GPUs.
- The README gives no Mac speed or memory figures.
- The only Mac example is a notebook. It uses airllm 2.7, torch 2.1.0, and transformers 4.36.2. It is stale.
- The Japanese README has no macOS section.
- `requirements.txt` pins bitsandbytes 0.39.0, sentencepiece 0.1.99, and an accelerate git tag.
- These pins might not install on arm64 macOS. This is not verified.

## 7. Points that need a test on Apple silicon

| Point | Why it matters | How to check |
|---|---|---|
| MLX default float dtype | Sets the KV cache size | Run `python -c "import mlx.nn as nn; print(nn.Embedding(8,8).weight.dtype)"` |
| Softmax buffer reuse in MLX | Sets the prefill peak memory | Read `mx.metal.get_peak_memory()` during prefill |
| Failure point for Mistral-Nemo layouts | Confirms B5 | Run one checkpoint. Read the first traceback. |
| Bias terms | Confirms the bias finding | Compare logits with the Hugging Face reference |
| Error on Intel | Confirms B7 | Run on an Intel Mac |
| Decode speed | Sets the effect of the reload finding | Time one decode step. Measure SSD read speed. |
| Effect of `rope_scaling` on output | Confirms the RoPE finding | Compare logits with the reference |

## 8. Adding an architecture on a Mac

A layout that differs from Llama needs its own MLX forward pass.

Example: Qwen3.5 mixes recurrent layers with full-attention layers. It uses query and key normalization, partial rotary encoding, and an explicit head dimension.

To add an architecture:

1. Write an MLX forward pass for the layout.
2. Map the checkpoint weight names to the new class.
3. Handle quantized weights, or add a quantized load path.
4. Allow the architecture in the check in `auto_model.py`.
5. Compare the output with a reference.

An existing MLX model library can be used instead of a hand port. This option was not checked.

## 9. Glossary

- **AirLLM:** A Python library that runs large language models one layer at a time.
- **MLX:** The Apple machine-learning framework.
- **MPS:** The Apple GPU backend for PyTorch.
- **KV cache:** Stored keys and values for past tokens. Attention reuses them.
- **Prefill:** The first pass over the prompt tokens.
- **Decode:** The pass that generates one new token at a time.
- **RoPE:** Rotary position encoding. It adds position information to queries and keys.
- **Shard:** One file of a split model.
