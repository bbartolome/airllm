---
id: BMX-22
title: "README: the Bonsai pack on macOS, example, options and limits"
module: bonsai-mlx
phase: phase:hardening
milestone: M5
deferred: false
blocked_by: [BMX-18, BMX-17, "MLX platform README Mac path (MXP-08)"]
parallel_with: [BMX-21]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Mac torch compat README torch backend (MTC-08)"]
---

# BMX-22 — README Bonsai section

## Why
After BMX-18 the pack runs through `AutoModel`, but the README says that only Llama-style models run on macOS (line 190, CHECKED) and gives no Bonsai example. Users need the install line, the example with the chat template, and the limits.

## Scope
Add a subsection `### Ternary-Bonsai 2.5 (MLX pack)` at the end of the `## MacOS` section of `README.md` (after the text MXP-08 wrote), with:
- What it is: the `prism_hadamard_qwen35` pack, 2-bit weights with a run-time Hadamard rotation; text input only in AirLLM.
- How to get it: `hf download prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit --local-dir ./bonsai-25-mlx`, or pass the repo id to `AutoModel.from_pretrained`. About 9 GB of disk; no split copy is made.
- A complete example: `AutoModel.from_pretrained(path)`; `model.tokenizer.apply_chat_template([{"role": "user", "content": "..."}], add_generation_prompt=True, return_tensors="np", return_dict=False)`; `model.generate(input_ids, max_new_tokens=64)`; `print(text)`.
- The options: `max_new_tokens` (default 20); greedy by default; `do_sample=True` uses `temperature` 1.0, `top_k` 20, `top_p` 0.95 from the pack; generation stops at `<|im_end|>` (248046) or `<|endoftext|>` (248044).
- The limits: batch size 1; no images, no video, no MTP head; every token re-reads the weights from disk, so decoding is slow; `compression` is rejected; Linux with `mlx[cpu]` works for tests but is not a target.
- A status line: output parity with mlx-vlm on Apple silicon, memory and speed are tracked in `units/DAM-02`, `DAM-03` and `DAM-04`; until those have a result, the Mac path is unverified.
Change the line of the limits list that MXP-08 wrote ("only `LlamaForCausalLM` and `MistralForCausalLM`") so that it names the Bonsai pack as the third kind the default MLX backend runs. The sentence limits the MLX backend, not the Mac as a whole (MTC-08 later documents the opt-in PyTorch backend). This unit owns every Bonsai mention in the README; MXP-08 adds none.

## Out of scope
- Benchmarks or memory numbers (they come from the DAM units). `README_ja.md`.

## Decisions
- The example applies the chat template in user code, because `generate` takes token ids (BMX-15). It passes `return_dict=False`: transformers 5.24.1 defaults `apply_chat_template` to `return_dict=True`, and `generate` needs the id array.
- The example in the README keeps the pack path in one assignment line, `MODEL_PATH = "..."`, so that the test can replace exactly that line.
- The README states OP1 and OP7 of `plans/DECISIONS.md` as the behaviour.
- The repo id is the one in the pack's own README (CHECKED).
- The "unverified on a Mac" line is required as long as the DAM units have no result, because no step of this plan runs on Apple silicon.

## Acceptance criteria
- [ ] `linux-local` `grep -c "### Ternary-Bonsai 2.5" README.md` prints `1`, and the heading is inside the MacOS section: `sed -n '/^## MacOS/,/^## /p' README.md | grep -c "Ternary-Bonsai 2.5"` prints at least `1`.
- [ ] `linux-local` The Python block of the subsection compiles (extract to a temp file outside the repository, `"$VENV/bin/python" -m py_compile`).
- [ ] `linux-local` `T tests/test_bonsai_readme_example.py::test_readme_example_runs_on_tiny_pack` extracts the first Python block of the subsection from `README.md`, replaces the `MODEL_PATH = ...` line with the tiny pack path and `max_new_tokens=64` with `max_new_tokens=3`, runs the result in a subprocess from `air_llm/` with the venv's Python, and asserts exit status 0 and one line of output. Nothing else of the block is changed, so a wrong argument (for example a missing `return_dict=False`) fails the test.
- [ ] `linux-local` `::test_readme_example_text` asserts the block contains `return_dict=False` and contains neither `model.device` nor `.sequences`.
- [ ] `linux-local` `sed -n '/^### Ternary-Bonsai 2.5/,/^## /p' README.md | grep -c "248046"` prints at least `1`; the same pipe with `grep -ci "unverified"` prints at least `1`.
- [ ] `linux-local` `git diff --stat` shows only `README.md` and the new test file.

## Files
- `README.md`
- `air_llm/tests/test_bonsai_readme_example.py` (new)
