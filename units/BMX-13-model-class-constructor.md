---
id: BMX-13
title: "AirLLMBonsaiMlx constructor: local pack, config, key index, tokenizer, argument checks"
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: [BMX-01, BMX-04]
parallel_with: [BMX-11, BMX-24, "Llama MLX generate input handling (LMX-05)"]
unblocks: [BMX-14, BMX-16, BMX-17]
---

# BMX-13 — Model class constructor

## Why
The MLX Llama class cannot be reused for the pack: its constructor splits the checkpoint through `find_or_create_local_splitted_path` and reads the config with `AutoConfig` (`air_llm/airllm/airllm_llama_mlx.py` lines 247 to 259, CHECKED), and both fail here (F12, F13, V11). The pack needs its own class with the same constructor parameters, so that `AutoModel.from_pretrained(path, **kwargs)` can call either.

## Scope
- New `air_llm/airllm/bonsai_mlx/source.py`: `resolve_pack_dir(model_local_path_or_repo_id, hf_token=None) -> Path`. In this unit: when the argument is an existing directory, check that `config.json` and `model.safetensors` exist in it (`FileNotFoundError` naming the missing file) and return it as a `Path`. Otherwise raise `FileNotFoundError` with the text `not a local pack directory` (BMX-17 replaces this branch with the Hub download).
- New `air_llm/airllm/bonsai_mlx/model.py` with `AirLLMBonsaiMlx.__init__` of interface **I8**:
  1. `ValueError` when `compression is not None` (text: the pack is already 2-bit; compression is not supported).
  2. `ValueError` when `delete_original` is True (text: the pack is read in place and is never deleted).
  3. `warnings.warn` (one `UserWarning` each) when `device` is not None, when `dtype` is not None, when `layer_shards_saving_path` is not None, when `prefetching` is True, when `test_nonlayered` is True: the argument is ignored by the Bonsai class.
  4. `self.model_local_path = resolve_pack_dir(...)`; `self.config = load_bonsai_config(self.model_local_path)`; `self.weights = BonsaiWeights.open(self.model_local_path, self.config)`.
  5. `self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_local_path), token=hf_token)` (no `trust_remote_code`).
  6. Store `hf_token`, `show_memory_util`, `profiling_mode`, `max_seq_len`.
- New test `air_llm/tests/test_bonsai_model_init.py`.

## Out of scope
- `forward` and `make_cache` (BMX-14), `generate` (BMX-15), routing from `AutoModel` (BMX-16), repo ids (BMX-17).
- Reading any weight in the constructor: it reads the safetensors header only.

## Decisions
- The parameter names and their order are those of `AirLLMLlamaMlx.__init__` (`airllm_llama_mlx.py` lines 233 to 236, CHECKED), with other defaults: `device=None` (L8 asks for `None` on MLX), `max_seq_len=None`, `prefetching=False`.
- `compression` raises. Source: P14 (same rule for the Llama class); the pack's `quantization` is fixed (BMX-01).
- `delete_original` raises instead of being ignored, because ignoring a delete request silently is safe but surprising, and honouring it would delete an 8.6 GB download that the class reads on every token.
- No split and no persister (module decision, OP5). The constructor writes nothing.
- The tokenizer is loaded without `trust_remote_code`. CHECKED (V11): the pack's tokenizer loads that way. The MLX Llama class passes `trust_remote_code=True` (lines 283 to 287); this class does not need it.
- The class is a plain Python class, not an `nn.Module`: it owns no weights between calls.
- `model.py` may import `transformers` (for `AutoTokenizer`) and `mlx`; it must not import `torch`, `airllm.utils` or `airllm.airllm_llama_mlx`.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_init_on_tiny_pack` asserts that `AirLLMBonsaiMlx(tiny_pack_dir)` has `config.num_hidden_layers == 8`, `weights.index.components` of length 11, a tokenizer with `eos_token_id == 248046`, and `model_local_path == Path(tiny_pack_dir)`.
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_init_reads_no_tensor` wraps `BonsaiWeights._read_tensor` with a counter and asserts 0 reads during construction.
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_init_writes_nothing` lists the files of a copy of the tiny pack (names, sizes, mtimes) before and after construction and asserts equality.
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_compression_raises` and `::test_delete_original_raises` assert `ValueError`.
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_ignored_arguments_warn` asserts one `UserWarning` each for `device="cuda:0"`, `dtype="float16"`, `layer_shards_saving_path="/x"`, `prefetching=True`.
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_missing_files` asserts `FileNotFoundError` naming `model.safetensors` for a directory with only `config.json`, and `FileNotFoundError` with `not a local pack directory` for the string `"no/such-repo"`.
- [ ] `linux-local` `T tests/test_bonsai_model_init.py::test_signature_matches_llama_class` compares `inspect.signature` parameter names of `AirLLMBonsaiMlx.__init__` with those of `AirLLMLlamaMlx.__init__` (imported with `pytest.importorskip`): equal as ordered lists.
- [ ] `linux-local (pack)` `T tests/test_bonsai_model_init.py::test_init_on_real_pack` constructs the class on the real pack in under 30 s and asserts 67 components and `tokenizer.convert_tokens_to_ids("<|im_end|>") == 248046`.

## Files
- `air_llm/airllm/bonsai_mlx/source.py` (new)
- `air_llm/airllm/bonsai_mlx/model.py` (new)
- `air_llm/tests/test_bonsai_model_init.py` (new)
