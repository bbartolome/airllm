---
id: BMX-20
title: "scripts/bonsai_check.py: logits, tokens, times and peak memory, with an mlx-vlm comparison"
module: bonsai-mlx
phase: phase:hardening
milestone: M5
deferred: false
blocked_by: [BMX-15]
parallel_with: [BMX-18, "Llama MLX index order and ignore list (LMX-08)", "Mac torch compat AutoModel torch backend (MTC-05)"]
unblocks: [BMX-21, "Deferred Apple manual Bonsai output against mlx-vlm (DAM-02)", "Deferred Apple manual Bonsai peak memory (DAM-03)", "Deferred Apple manual Bonsai speed (DAM-04)"]
---

# BMX-20 — Check script

## Why
The deferred Mac checks (DAM-02, DAM-03, DAM-04) and the Linux smoke (BMX-21) need one tool that runs the class on a pack and prints what must be compared: the top logits of the first step, the generated ids, the times and the peak memory. Without it each manual check would be an ad-hoc script. Doc section 10 asks to "compare the first logits and the first 20 tokens with mlx-vlm for one prompt", to "read peak memory" and to "time prefill for 2K tokens".

## Scope
- New `scripts/bonsai_check.py`, a command-line script. It adds `<repo>/air_llm` to `sys.path` itself, so it runs from the repository root without an install.
- Arguments:
  - `--pack DIR` (default: `BONSAI_PACK_DIR`, else `<repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`).
  - `--prompt TEXT` (default `"The capital of France is"`); `--raw` uses the tokenizer directly; without it the prompt goes through `tokenizer.apply_chat_template([{"role": "user", "content": TEXT}], add_generation_prompt=True, return_tensors="np", return_dict=False)`.
  - `--prompt-tokens N`: instead of a text prompt, use `N` tokens made by repeating the tokenized prompt (for the 2K-token prefill timing).
  - `--max-new-tokens N` (default 20). Decoding is always greedy, and the EOS stop is on.
  - `--show-top N` (default 10): how many of the largest first-step logits to report. This is a report size, not the sampler's `top_k`; the script never samples.
  - `--json PATH`: also write the report as JSON to `PATH`.
  - `--compare-mlx-vlm`: load the same pack with `mlx_vlm.load`, run the same prompt greedily, and compare. Exit status 1 when the first-step argmax differs, when the generated ids differ, or when the `N` reported logits differ by more than `--logit-tol` (default 0.05) in absolute value. When `mlx_vlm` cannot be imported, exit status 2 with a message.
- Report (printed as text, and as JSON with the same keys): `mlx_version`, `device` (`cpu` or `gpu`), `metal_available`, `pack`, `prompt_token_count`, `first_step_top` (list of `[token_id, logit]`), `generated_ids`, `generated_text`, `stopped_at_eos`, `prefill_seconds`, `decode_seconds_per_token` (mean over the decode steps), `peak_rss_mb` (`resource.getrusage`, converted by platform: bytes on macOS, kilobytes on Linux), `mlx_peak_memory_mb` (`mx.get_peak_memory()`), and, with the compare flag, `reference_ids`, `reference_first_step_top`, `ids_match`, `max_top_logit_diff`.
- Structure: `main(argv) -> int` (the exit status) and `reference_run(pack_dir, token_ids, max_new_tokens, show_top, eos_token_ids) -> dict` with the keys `ids` and `first_step_top`. `reference_run` is the only place that imports `mlx_vlm`.
- It writes no file unless `--json` is given, and never writes into the pack.
- New test `air_llm/tests/test_bonsai_check_script.py`.

## Out of scope
- Sampling, images, the MTP head, hashing the pack (`scripts/apple_silicon_check.py --hash-pack` does that; CHECKED: line 343).
- Judging the numbers. The script reports; the DAM units decide.

## Decisions
- The script uses the class's parts directly to time them: `model.make_cache()`, `model.forward(prompt, cache)` for the prefill, then a greedy loop with `forward` per token. `generated_ids` must equal `model.generate_ids(...)` for the same input; a test asserts it.
- Greedy only, so that the comparison with mlx-vlm is deterministic. The reference is run with a greedy sampler and no repetition penalty.
- **One stop rule for both sides.** The script takes the EOS set from `model.generation_defaults.eos_token_ids` and passes it to `reference_run`. `reference_run` runs its own greedy loop over the reference's logits and stops at the first token of that set, without returning it, exactly as `generate_ids` does (BMX-15). It does not use mlx-vlm's own stop logic. So `generated_ids` and `reference_ids` are both "the tokens before the first EOS, at most `max_new_tokens`", and `ids_match` compares like with like.
- The reference side uses `mlx_vlm.load(pack_dir)` and its language model's logits for the same token ids. The exact mlx-vlm calls are the implementer's choice; they must not be imported unless `--compare-mlx-vlm` is given. ASSUMED: `mlx_vlm.load` accepts the pack directory (the pack's `quickstart.py` line 59 imports `mlx_vlm.generate`; `runtime/vision_artifact.py` is the pack's own loader for mlx-vlm and has no schema check, doc section 7.1). This can only be proven on a Mac (DAM-02); on Linux the flag is tested with a stub module.
- **Bar for the real pack, owned by this unit:** equal first-step argmax, equal ids, and the `N` reported logits within `--logit-tol`, default 0.05 absolute. Reason: on a Mac the two sides do not run the same code path. The reference uses its Metal kernels for the GDN recurrence and for RoPE, this port uses the chunked ops path (BMX-09) and the explicit RoPE (BMX-07), and both start from a float16 embedding. That is a larger difference than in BMX-19, whose bar (`1e-3` relative, same backend, same path) is a separate one. DAM-02 applies this bar through the script's default and does not restate a number; it records the observed maximum, and a tighter default is then a change to this unit.
- The chat template path is tested on the tiny pack, whose tokenizer has a minimal template (BMX-02). `return_dict=False` is passed because transformers 5.24.1 returns a dict by default.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_check_script.py::test_runs_on_tiny_pack` runs `python scripts/bonsai_check.py --pack <tiny> --raw --prompt "a b c" --max-new-tokens 4 --json <tmp>/r.json` in a subprocess from the repository root and asserts exit status 0, that the JSON has every key of the report without the compare keys, `device == "cpu"`, `len(generated_ids) <= 4`, `len(first_step_top) == 10`, and `prefill_seconds > 0`.
- [ ] `linux-local` `::test_chat_path_on_tiny_pack` runs without `--raw` with `--prompt "a b c"` and asserts `prompt_token_count == 3` and the same `generated_ids` as the `--raw` run.
- [ ] `linux-local` `::test_reference_uses_the_same_eos_rule` replaces `reference_run` with a recorder and asserts it receives `eos_token_ids == (248046, 248044)`; on the pack with swapped rows (EOS at step 3) and a stub reference that returns the same 3 ids, `ids_match` is true and `stopped_at_eos` is true.
- [ ] `linux-local` `::test_ids_equal_generate_ids` asserts `generated_ids` of the report equals `AirLLMBonsaiMlx(tiny).generate_ids([[1, 2, 3]], max_new_tokens=4)`.
- [ ] `linux-local` `::test_prompt_tokens_option` runs with `--prompt-tokens 40 --max-new-tokens 1` and asserts `prompt_token_count == 40`.
- [ ] `linux-local` `::test_compare_flag_with_stub` imports the script by path with `importlib.util`, replaces its function `reference_run` with a stub that returns the script's own ids and top logits, calls `main([...,"--compare-mlx-vlm"])`, and asserts the return value 0 and `ids_match` true in the JSON; with a stub that returns other ids, the return value is 1.
- [ ] `linux-local` `::test_compare_flag_without_mlx_vlm` asserts exit status 2 in the first venv.
- [ ] `linux-local` `::test_writes_nothing_without_json` asserts the pack directory and the working directory are unchanged after a run.
- [ ] `linux-local` `"$VENV/bin/python" scripts/bonsai_check.py --help` exits 0 and names every argument above.

## Files
- `scripts/bonsai_check.py` (new)
- `air_llm/tests/test_bonsai_check_script.py` (new)
