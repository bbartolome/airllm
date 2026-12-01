# AirLLM on Apple silicon Macs: limitations

This document lists the limitations of AirLLM on a Mac with an Apple silicon chip.
The findings come from reading the code. Nothing was run on Apple silicon.
Each finding gives the file and line. Points that need a Mac run are listed in section 5.

## 1. Summary

- On a Mac, AirLLM uses only the MLX backend. MLX is Apple's machine-learning framework.
- The PyTorch MPS path is not reached through the public API.
- Only `LlamaForCausalLM` and `MistralForCausalLM` pass the architecture check.
- Model compression does not work.
- The README quick-start code fails.
- Each generated token reads all model weights from disk again.
- Long prompts and long contexts need much memory.

## 2. Why only Llama and Mistral

1. On macOS, `auto_model.py` checks the model architecture against a fixed list. Line 31 defines `MLX_ARCHITECTURES`. Lines 69 to 73 raise `ValueError` for any other architecture. The check runs before any download.
2. The Mac path uses one class that AirLLM defines by hand, `airllm_llama_mlx.py`. The class has its own normalization, attention, feed-forward, and block code (lines 77, 91, 150, 162, 208, 304). It does not call a Hugging Face model.
3. The Linux and CUDA path works differently. In `airllm_base.py` lines 933 to 939, the forward pass goes to the Hugging Face model. New architectures then work without new code, except for a few non-standard layouts.
4. Mistral passes the check because its block matches the Llama block. The comment in `auto_model.py` lines 28 to 29 says so.

The MLX library is not the limit. Ollama's MLX runner implements several other architectures on the same primitives. The restriction is in AirLLM's Mac path.

## 3. Failures (the use case stops)

| ID | Failure | Location |
|---|---|---|
| B1 | The PyTorch MPS path cannot run on macOS. | `auto_model.py` lines 65-74; `__init__.py` lines 5-10 |
| B2 | Only Llama and Mistral pass the check. Calling the MLX class directly skips the check. | `auto_model.py` lines 31, 69-73; README |
| B3 | Compression fails. The code calls `.cuda()`, which needs an NVIDIA GPU. | `utils.py` lines 513, 523, 575-577 |
| B4 | Pre-quantized checkpoints fail. Packed integers are cast to float16. | `airllm_llama_mlx.py` line 73; `persist/mlx_model_persister.py` line 79 |
| B5 | Models with an explicit head dimension fail. Mistral-Nemo is an example. The failure point is not verified. | `airllm_llama_mlx.py` lines 40-41 |
| B6 | A fresh install cannot import AirLLM until mlx is installed by hand. mlx is not declared. | `setup.py` lines 30-42; README |
| B7 | Intel Macs fail. No arm64 check exists. The failure is probably at the mlx import. | `airllm_llama_mlx.py` line 11 |
| B8 | The README quick-start fails. `model.device` and `.sequences` do not exist on the MLX class. | `airllm_llama_mlx.py` lines 233, 302; README |
| B9 | LoRA training is not available on macOS. The default device is `cuda:0`. | `__init__.py` lines 8-10; `airllm_lora.py` line 93 |
| B10 | `inference_example.py` fails on import on macOS. | `inference_example.py` line 1 |

## 4. Reduced behavior and other limits

**Speed and memory**

- Each token reloads every layer, the embedding, and the output head from disk. Generation is severely slow. Disk speed was not measured.
- The MLX path has no prefetch. Disk reads and compute do not overlap in the code.
- The KV cache (stored attention data for past tokens) keeps keys and values expanded to every query head. This is four times larger for 8B models and eight times larger for 70B models. In float16, a 70B model needs about 10 GiB at 4K tokens.
- Prefill builds a full float32 score matrix for each layer. For 32 heads, that is 0.54 GB at 2K tokens, 2.15 GB at 4K, and 8.59 GB at 8K.
- No MLX memory limit is set, no cache is cleared, and no context length is checked.
- Splitting reads each whole shard into RAM (`utils.py` lines 781, 799).

**Disk and split**

- A Hub model needs about twice its size in disk space. The source shards are kept (`delete_original` defaults to False), and an uncompressed float16 copy is written. The free-space check cannot see Hub shards before they download.
- A defect in `delete_original` raises `FileNotFoundError` on plain files. For a sharded local model, the split stops after a source shard is deleted. For a single-file model, the error comes after all layers are saved (`utils.py` lines 532-538, 762-766, 827-830). Hugging Face cache symlinks work.

**Generation**

- `temperature` is accepted but never used. Decoding is always greedy (`airllm_llama_mlx.py` lines 293, 304, 391, 467).
- There is no end-of-sequence stop. Generation always runs to `max_new_tokens`. Options such as `top_p`, `top_k`, `attention_mask`, and `streamer` are dropped without a warning.
- If `max_new_tokens` is omitted, the call raises `TypeError` after the prefill pass has run (line 297). The README always passes the argument.
- A batch size above 1 fails at `.item()`. The code also builds no padding mask (lines 301, 309).

**Model accuracy**

- `rope_scaling` is never read. Llama 3.1 and later checkpoints use plain RoPE.
- Bias and sliding-window settings are never read. All projections use `bias=False`.
- Sliding-window attention is not implemented. Mistral models that use a window are correct only up to the window length (checkpoint-dependent).
- All weights are stored in float16. Values above 65504 overflow.
- The parameters `device`, `dtype`, `max_seq_len`, and `prefetching` are accepted and not used.

**Logs**

- In decode steps, the log prints the layer index from the prefill loop. `record_memory` prints the wrong variable. Both appear only with `show_memory_util=True` (lines 231, 430, 448).

## 5. Untested, stale, or open

- No test runs a model on MPS (`tests/test_default_device.py` lines 34-38).
- CI runs on Ubuntu only, and it runs no tests (`.github/workflows/`).
- The MLX persister, the split, and `generate()` have no tests.
- On a Mac without mlx, a full test-directory run fails at collection.
- `test_compression.py` calls `.cuda()` without a skip (lines 20-21).
- The README memory figures (4, 6, and 12 GB) are for NVIDIA GPUs. The README gives no Mac speed or memory figures.
- The only Mac example is a stale notebook. It uses airllm 2.7, torch 2.1.0, and transformers 4.36.2. The Japanese README has no macOS section.
- `requirements.txt` pins bitsandbytes 0.39.0, sentencepiece 0.1.99, and an accelerate git tag. These may not install on arm64 macOS. This is not verified.

**Open points that need a Mac run**

| Open point | Why it matters | How to check |
|---|---|---|
| MLX default float dtype | Sets the KV cache size | `python -c "import mlx.nn as nn; print(nn.Embedding(8,8).weight.dtype)"` |
| Whether MLX reuses the softmax buffer | Sets the prefill peak: one or two copies | Read `mx.metal.get_peak_memory()` during prefill |
| Failure point for Mistral-Nemo style models | Confirms B5 | Run one checkpoint and read the first traceback |
| Whether bias terms apply | Affects the bias finding | Compare logits with the Hugging Face reference |
| Error message on Intel | Confirms B7 | Run on an Intel Mac |
| Per-token speed | Sets the impact of the reload finding | Time one decode step and measure SSD read speed |
| Output effect of `rope_scaling` | Affects the RoPE finding | Compare logits with the reference |

## 6. What it would take to run a new architecture on a Mac

A layout that differs from Llama needs its own MLX forward pass. Example: the Qwen3.5 layout, which mixes recurrent layers and full-attention layers, uses query and key normalization, partial rotary encoding, and an explicit head dimension.

1. Write an MLX forward pass for the layout.
2. Map the checkpoint's weight names to the new class.
3. Handle the quantized weights, or add a quantized load path.
4. Allow the architecture through the check in `auto_model.py`.
5. Test the output against a reference.

An alternative is to reuse an existing MLX model library instead of a hand port. This was not checked here.
