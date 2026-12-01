---
id: BMX-17
title: Accept a Hub repo id and download only the files the class reads
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: [BMX-13]
parallel_with: [BMX-14, BMX-16, "Llama MLX constructor checks and cleanup (LMX-06)"]
unblocks: [BMX-22, "Deferred Apple manual Apple host and test suite (DAM-01)"]
---

# BMX-17 — Hub repo id source

## Why
AirLLM accepts a Hugging Face repo id wherever it accepts a path (`air_llm/airllm/utils.py` lines 859 to 911, CHECKED). After BMX-13 the Bonsai class takes a local directory only. The pack is published as `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` (CHECKED: the pack's `README.md`). The generic download code skips `*.safetensors` at first and then looks for an index (lines 876 to 887), and it would also fetch `mtp/` and `runtime/`, which the class never reads (B16, B11).

## Scope
- `air_llm/airllm/bonsai_mlx/source.py`: replace the "not a local pack directory" branch of `resolve_pack_dir`. When the argument is not an existing directory, call `huggingface_hub.snapshot_download(repo_id, token=hf_token, allow_patterns=PACK_FILES)` with `PACK_FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]`, then run the same two file checks on the returned directory and return it.
- An existing directory that lacks `config.json` or `model.safetensors` still raises `FileNotFoundError`; it is not treated as a repo id.
- Append tests to a new file `air_llm/tests/test_bonsai_source.py`.

## Out of scope
- A real download in a test. A free-space check before the download. Resuming, mirrors, `local_dir`.

## Decisions
- `allow_patterns` lists the six files the class reads (I1). ASSUMED (A8): `snapshot_download` fetches only these.
- `huggingface_hub` is imported inside the function, so `source.py` imports without it and without `mlx`.
- An existing directory is never retried as a repo id. The generic code does retry (`utils.py` lines 869 to 871), which turns a typo in a path into a confusing Hub error.
- `BMX-13`'s test `test_missing_files` asserts the text `not a local pack directory` for `"no/such-repo"`. This unit changes that behaviour, so it updates that one assertion: the call now reaches the patched `snapshot_download`.

## Acceptance criteria
- [x] `linux-local` `T tests/test_bonsai_source.py::test_repo_id_downloads_only_pack_files` patches `huggingface_hub.snapshot_download` with a recorder that returns `tiny_pack_dir`, calls `resolve_pack_dir("prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit", hf_token="t")`, and asserts one call with that repo id, `token="t"`, and `allow_patterns` equal to the six names.
- [x] `linux-local` `T tests/test_bonsai_source.py::test_local_directory_never_calls_the_hub` patches `snapshot_download` to raise and asserts `resolve_pack_dir(tiny_pack_dir)` returns the directory.
- [x] `linux-local` `T tests/test_bonsai_source.py::test_incomplete_local_directory_is_not_a_repo_id` asserts `FileNotFoundError` for an existing empty directory, with `snapshot_download` patched to fail the test when called.
- [x] `linux-local` `T tests/test_bonsai_source.py::test_incomplete_download_raises` lets the patched `snapshot_download` return a directory with only `config.json` and asserts `FileNotFoundError` naming `model.safetensors`.
- [x] `linux-local` `T tests/test_bonsai_source.py::test_class_accepts_repo_id` constructs `AirLLMBonsaiMlx("prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit")` with the patched download and asserts `config.num_hidden_layers == 8`.
- [x] `linux-local` `T tests/test_bonsai_model_init.py` still passes after the one assertion named in **Decisions** is updated.

## Files
- `air_llm/airllm/bonsai_mlx/source.py`
- `air_llm/tests/test_bonsai_source.py` (new)
- `air_llm/tests/test_bonsai_model_init.py` (one assertion in `test_missing_files`)
