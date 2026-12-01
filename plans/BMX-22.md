---
id: BMX-22
unit: units/BMX-22-readme-bonsai.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: f5a5334
status: blocked
---

# BMX-22 — Plan: README Ternary-Bonsai subsection

This plan implements `units/BMX-22-readme-bonsai.md`. It changes two files: the root `README.md` (one list item of the `## MacOS` section is rewritten, and one `###` subsection is appended at the end of that section) and the new test `air_llm/tests/test_bonsai_readme_example.py`. No code, no other document. The plan was written on `f5a5334` and reviewed on `3481eb9`. `README.md` is unchanged since `161b540` (MXP-08), which both reads used (`git log -- README.md`).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Files: `README.md` and the new test file only. BMX-22 is the only BMX unit that changes `README.md`, and it owns every Bonsai mention in the README. | Unit, Files and Out of scope; `units/README.md`, "Files that more than one unit changes" (row `README.md`); `plans/MXP-08.md` D13 |
| D2 | The subsection `### Ternary-Bonsai 2.5 (MLX pack)` is the last `###` heading of `## MacOS`, placed after the limits list. | Unit, Scope; `plans/MXP-08.md` R-5 and section 8; `units/MTC-08` Scope (inserts before this heading) |
| D3 | Heading text exactly `### Ternary-Bonsai 2.5 (MLX pack)`. The prefix `### Ternary-Bonsai 2.5` is what the unit's checks and MTC-08's check grep for. | Unit, Scope and AC 1; `units/MTC-08` AC 3 |
| D4 | The example is the unit's: `AutoModel.from_pretrained(MODEL_PATH)`; `model.tokenizer.apply_chat_template([...], add_generation_prompt=True, return_tensors="np", return_dict=False)`; `model.generate(input_ids, max_new_tokens=64)`; `print(text)`. No `model.device`, no `.sequences`. `return_dict=False` is needed: the transformers 5.24.1 signature has `return_dict: bool = True` (C10). `generate` takes token ids (C4), so the template is applied in user code. | Unit, Scope and Decisions; `plans/BMX-15.md` line 241; `plans/BMX-13.md` line 187; `plans/MXP-08.md` D8 (same reason on the Llama class) |
| D5 | The example keeps the pack path in one assignment line `MODEL_PATH = "./bonsai-25-mlx"`. The test replaces exactly that line (R-1). | Unit, Decisions (line 33) |
| D6 | Decoding is greedy by default. `do_sample=True` samples with `temperature` 1.0, `top_k` 20 and `top_p` 0.95 from the pack's `generation_config.json`; a caller's `temperature`, `top_k` or `top_p` replaces its value. The pack's `do_sample: true` is never a default. | OP1 in `plans/DECISIONS.md` (round 1, and the entry "Torch import and default decoding" of the owner-delegated Navigator decisions); module `bonsai-mlx`, "Greedy by default (OP1)" and I7; code: `sampling.py` lines 28 to 42, `model.py` lines 134 to 140 |
| D7 | `generate` returns the decoded `str`; `generate_ids` returns ids; neither returns the EOS token. The README names `generate` only. | OP7 in `plans/DECISIONS.md`; `model.py` lines 153 to 155 and 145 to 147 |
| D8 | Stop tokens: `<|im_end|>` (248046) and `<|endoftext|>` (248044). The set is the pack's `generation_config.json` `eos_token_id` list. | Unit, Scope; `model.py` lines 131 and 146 to 147; `sampling.py` line 8; pack file (C8) |
| D9 | Limits: batch size 1 (OP10); no images, no video, no MTP head (module "Text only"; the class reads `language_model.` keys only, `keymap.py` lines 3 to 7); each generated token reads the weights again (OP4, `model.py` lines 85 to 91); `compression` is rejected (`model.py` lines 36 to 37); Linux with `mlx[cpu]` runs the tests and is not a target (unit). | Unit, Scope; module `bonsai-mlx`, Cross-cutting decisions; OP4, OP10 |
| D10 | Getting the pack: the `hf download prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit --local-dir ./bonsai-25-mlx` line is the pack's own command (pack `README.md` line 26). The repo id route is BMX-17: `PACK_FILES` (six names, `source.py` lines 3 to 4) with `snapshot_download(..., allow_patterns=PACK_FILES)` (`source.py` lines 7 to 17). "No split copy" is OP5. | Unit, Scope; `plans/BMX-17.md` (O-1 and the decision on `allow_patterns`); `source.py`; C8 |
| D11 | Disk: "about 9 GB" for the whole pack (what `hf download` fetches); the six files that AirLLM reads are about 8.6 GB of it. | C8 (measured sizes) |
| D12 | The status paragraph says the Mac path is unverified until `units/DAM-02`, `units/DAM-03` and `units/DAM-04` have a result. DAM units never block a code unit. | Unit, Scope (last item); module `deferred-apple-manual`; `units/README.md`, "Blocker notation" |
| D13 | The limits list, bullet 1: the phrase "runs only `LlamaForCausalLM` and `MistralForCausalLM`" becomes "runs only `LlamaForCausalLM`, `MistralForCausalLM` and the Ternary-Bonsai pack". The words "which is the default on a Mac" stay, because MTC-08 relies on them. Bullet 2 (greedy, scoped to Llama and Mistral) and bullet 3 ("No compression") are not touched. | Unit, Scope (last sentence before Out of scope); `plans/MXP-08.md` D9, D10, R-2 and section 8; `units/MTC-08` Decisions (line 32) |
| D14 | No benchmark or memory figure in the README beyond the two sizes of D11. | Unit, Out of scope; `plans/BMX-21.md` C-14 |
| D15 | `scripts/bonsai_check.py` is not named in the README, so no option of that script is claimed. The unit does not ask for it. | Unit (no script item); `units/BMX-20` Out of scope; `plans/BMX-20.md` line 157 ("BMX-22: None. Its README does not name the script") |
| D16 | The test follows the subprocess pattern of `air_llm/tests/test_bonsai_demo.py` (lines 106 to 115): `cwd` and `PYTHONPATH` set to `air_llm/`, offline flags, the script written under `tmp_path`, and the session fixture `tiny_pack_dir` (`air_llm/tests/conftest.py` lines 38 to 42). | `units/BMX-18` (its demo test); C12, C13 |
| D17 | Nothing is committed or pushed. The orchestrator commits. | Task instructions |

## 2. Facts checked and assumed

### 2.1 Checked

Checked by reading the files at `f5a5334`, by `grep`, or by a read-only probe. Nothing was installed, downloaded or run from the repository. The planner ran no test.

- **C1** Units and plans read: the BMX-22 unit; `units/README.md`; `units/MTC-08` (lines 19 to 25 and 37 to 40) and `units/MTC-05` (lines 19 to 26); `units/BMX-17`, `units/BMX-18`, `units/BMX-20`; `modules/bonsai-mlx.md`; `plans/DECISIONS.md`; `plans/MXP-08.md` (the structure example and its checks); the plans that name `README.md` or the Bonsai README (grep): `plans/BMX-12`, `BMX-15`, `BMX-17`, `BMX-20`, `BMX-21`, `BMX-24`. The draft and planned plans are `plans/BMX-21.md`, `plans/MXP-06.md` and `plans/MXP-07.md`. No MTC plan exists yet.
- **C2** README at `f5a5334`: `## Quickstart` line 88; the pointer sentence "On a Mac this example does not run; use the example in [MacOS](#macos) instead." line 147; `## MacOS` line 185; intro line 187; bullets lines 189 to 191; the gated-repo sentence line 193; the example code block lines 195 to 206; the `generate` sentence line 208; the notebook link line 210; `Limits of the MLX backend:` line 212; bullet 1 line 214; bullet 2 line 215; bullet 3 line 216; bullet 4 line 217; lines 218 and 219 empty; `## Chat Models and Streaming Output` line 220. The MacOS section is lines 185 to 219. No `###` heading exists inside it yet, and no "Bonsai" or "Ternary" text is in the README (`grep -ci` gives 0).
- **C3** `air_llm/airllm/auto_model.py`: line 34 `MLX_ARCHITECTURES`; lines 37 to 44 `_bonsai_class()`; lines 47 to 53 `_is_local_bonsai_pack` (a directory with `config.json` whose `model_type` is `prism_hadamard_qwen35`); lines 56 to 63 `_is_bonsai_repo` (downloads `config.json` only); lines 97 to 98 the local Bonsai route runs first; lines 100 to 117 the macOS branch: `get_architecture` first, `ValueError` at lines 112 to 116 for an unknown architecture, then the MLX Llama class; lines 110 to 111 and 126 to 127 route a Bonsai repo id to the class. The only `print` is line 90, on the generic path.
- **C4** `air_llm/airllm/bonsai_mlx/model.py`: line 31 `class AirLLMBonsaiMlx`; lines 36 to 37 `compression` raises `ValueError`; lines 38 to 39 `delete_original` raises; line 51 `resolve_pack_dir`; line 55 `load_generation_defaults`; lines 66 to 67 `forward` requires shape `(1, L)`; lines 85 to 91 each layer is loaded, used and dropped per forward (OP4); lines 112 to 113 `generate_ids(self, input_ids, max_new_tokens=20, *, do_sample=False, temperature=None, top_k=None, top_p=None, eos_token_id=None, seed=None, **ignored)`; lines 124 to 130 a warning when a sampling argument is given without `do_sample=True`; line 131 the EOS set; lines 134 to 140 the sampling defaults from the file in the `do_sample` branch and the greedy settings otherwise; lines 145 to 147 a token in the set stops the loop and is not appended; lines 153 to 155 `generate(self, input_ids, max_new_tokens=20, **kwargs) -> str`, which calls `tokenizer.decode(..., skip_special_tokens=True)`.
- **C5** `air_llm/airllm/bonsai_mlx/sampling.py`: line 8 `DEFAULT_EOS_TOKEN_ID = 248046`; lines 28 to 42 `load_generation_defaults` reads `generation_config.json`; `temperature` defaults to 1.0, `top_k` to 0 and `top_p` to 1.0 only when the file lacks the key.
- **C6** `air_llm/airllm/bonsai_mlx/source.py`: lines 3 to 4 `PACK_FILES` (six names: `config.json`, `generation_config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`); lines 7 to 17 `resolve_pack_dir`: a non-directory argument goes to `snapshot_download(str(arg), token=hf_token, allow_patterns=PACK_FILES)`, then the two files are checked. BMX-17 is merged (`plans/BMX-17.md` status `done`).
- **C7** `air_llm/airllm/bonsai_mlx/config.py` line 10 `BONSAI_MODEL_TYPE = "prism_hadamard_qwen35"`; `keymap.py` lines 3 to 7 use the `language_model.` prefix only.
- **C8** The pack `.models/Ternary-Bonsai-2.5-27B-mlx-2bit` (present on this host; the tests do not use it). Its `README.md`: line 16 says it "supports text and image input" and includes "an optional v2 MTP head"; line 26 is the `hf download prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit --local-dir ./bonsai-25-mlx` command. `generation_config.json`: `eos_token_id` `[248046, 248044]`, `do_sample` `true`, `temperature` 1.0, `top_k` 20, `top_p` 0.95. `config.json` line 10: `text_config.eos_token_id` 248044. `tokenizer.json` added tokens, parsed with `python3 -I`: id 248044 is `<|endoftext|>` and id 248046 is `<|im_end|>`. Sizes: `model.safetensors` 8,595,477,990 bytes; the whole pack directory 8,673,336 KiB by `du`.
- **C9** `chat_template.jinja` line 46: the thinking branch is taken when `enable_thinking` is undefined or true, so the default is thinking on. Line 165: the empty-think branch is taken only when `enable_thinking` is false. The pack's own quickstart passes `enable_thinking=False` (pack `README.md` line 51). See OP-1.
- **C10** transformers 5.24.1 (the venv `$HOME/.venvs/airllm-bonsai`, `python -I`, `inspect.signature` only): `PreTrainedTokenizerBase.apply_chat_template(conversation, tools=None, documents=None, chat_template=None, add_generation_prompt=False, continue_final_message=False, tokenize=True, sanitize_control_tokens=False, padding=False, truncation=False, max_length=None, return_tensors=None, return_dict: bool = True, ...)`.
- **C11** Tiny pack fixture, `air_llm/tests/bonsai_fixtures.py` lines 153 and 163 to 175: `generation_config` `eos_token_id` `[248046, 248044]`; a `WordLevel` vocabulary of eight entries (`<unk>` 0, `a` to `e` 1 to 5, `<|endoftext|>` 248044, `<|im_end|>` 248046), a `Whitespace` pre-tokenizer, `unk_token` `<unk>`, and a chat template that renders only the message contents. The vocabulary has no newline token, so decoded text never contains a newline (C11 is the reason for R-2).
- **C12** `air_llm/tests/conftest.py` lines 38 to 42: session fixture `tiny_pack_dir` returns `build_tiny_pack(...)`, a `Path`.
- **C13** `air_llm/tests/test_bonsai_demo.py` lines 106 to 115: `env` with `PYTHONPATH` set to `AIR_LLM_DIR`, `PYTHONDONTWRITEBYTECODE`, `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`; `subprocess.run([sys.executable, str(script), ...], cwd=AIR_LLM_DIR, ...)`.
- **C14** Dependencies are `status: done` in their plans: BMX-02, BMX-15, BMX-16, BMX-17, BMX-18, BMX-20, MXP-04, MXP-08. Their code is in the tree (`source.py` has `PACK_FILES`; `test_bonsai_demo.py` exists).
- **C15** At `3481eb9`, `plans/BMX-21.md` and `plans/MXP-06.md` are `status: done`, and `plans/MXP-07.md` is `planned` (implemented in the worktree `airllm-wt/MXP-07`); the only other non-done plan is this one. None of them changes `README.md`: MXP-07 lists it as not changed (line 77). BMX-21's Files are `air_llm/tests/test_bonsai_real_pack_smoke.py` and its unit's `## Result`; its plan says the README must not cite that result. No MTC, LMX-02..06 or DAM plan exists yet.
- **C16** DAM-02 "Real pack: first logits and first 20 tokens against mlx-vlm" (output parity); DAM-03 "Real pack: peak memory while decoding"; DAM-04 "Real pack: prefill time for 2K tokens and decode time per token" (speed). All three wait for BMX-20 and DAM-01.
- **C17** `units/MTC-08`: `blocked_by` is BMX-22 and MTC-04, 05, 06, 07, 09. Scope inserts `### PyTorch backend on macOS (experimental)` after the limits list and before the Bonsai subsection, and changes the "No compression" item. Its AC 3 is "`grep -c "### Ternary-Bonsai 2.5" README.md` still prints 1, and `T tests/test_bonsai_readme_example.py` still passes".
- **C18** `units/MTC-05` lines 20 to 26: `backend` is popped first; `backend="torch"` with a local Bonsai pack raises `ValueError`; `None` or `"mlx"` returns the Bonsai class.
- **C19** `units/README.md`, row `README.md`: "MXP-08, then BMX-22, then MTC-08". Its description of BMX-22 is "adds a subsection"; it does not mention the bullet-1 edit that BMX-22's own Scope asks for (see OP-2).
- **C20** `plans/MXP-08.md` guards E1 (line 164) and E4 (line 167) and the note at line 203 are valid only before BMX-22 merges, by design.
- **C21** `git ls-files units` lists the unit files (they are tracked). Not needed by the README text, which uses code spans, not links.
- **C22** Reviewer probe (read-only, outside the repository: tiny pack built with `build_tiny_pack(seed=0)` in a `mktemp -d` directory, script in another): the 4.2 Python block, with `MODEL_PATH` set to the tiny pack and `max_new_tokens=3`, run with `PYTHONPATH=air_llm`, `cwd=air_llm` and the offline flags, exits 0 and writes exactly `"\n"` to stdout; the transformers model-type warning goes to stderr. The same block without the `return_dict=False` line fails with `ValueError: Invalid type ... BatchEncoding received in array initialization`. So AC3 passes and detects the missing argument.
- **C23** The pack directory (C8) also holds an `mtp/` directory, `hadamard.json`, `runtime/`, `quickstart.py` and the vision/video preprocessor files; the pack's README line 16 says the language model is 2-bit and the vision tower is FP16. So the README says the language model has 2-bit weights, not the whole pack. `air_llm/setup.py` lists `huggingface-hub` without a pin, and the venv has `huggingface_hub` 2.5.0 with an `hf` command (A3 stays assumed for the Mac).

### 2.2 Assumed, not run

- **A1** Python's `print` writes exactly one `"\n"` after a string that has none. The one-line check (R-2) depends on it.
- **A2** The tiny tokenizer maps the README prompt to `<unk>` ids (WordLevel with `unk_token`). Not run. The test does not depend on the ids, only on a non-failing chat call.
- **A3** `hf download` works on the Mac with the `hf` command of the installed `huggingface_hub` (the pack's own command). Not run; no download is part of this plan.
- **A4** `AutoModel.from_pretrained("prism-ml/...")` on macOS or Linux reaches `AirLLMBonsaiMlx` and downloads only the six files. The code path is read (C3, C6); the network call is not made, and BMX-17's tests patch `snapshot_download` (`plans/BMX-17.md`, A8).
- **A5** The example runs end to end on Apple silicon, and its output on the real pack is sensible. Not run here. The first run is DAM-01 and DAM-02; the output may begin with reasoning text (C9, OP-1).
- **A6** GitHub renders the `###` heading as written. The README uses no anchor to the new heading (R-6).

## 3. Files to change

- `README.md` (root, tracked). Two edits: bullet 1 of the limits list (section 4.1, Step 1), and one subsection inserted after bullet 4 and before `## Chat Models and Streaming Output` (section 4.2, Step 2).
- `air_llm/tests/test_bonsai_readme_example.py` (new). Two tests (section 4.3).
- `plans/BMX-22.md` (this plan). The orchestrator commits it.

Not changed: every other file. In particular `air_llm/airllm/*`, `air_llm/tests/conftest.py`, `air_llm/tests/bonsai_fixtures.py`, `units/*`, `modules/*`, `plans/DECISIONS.md`, `docs/*`, `scripts/*`, `.models/*`, and every other plan. Other agents work in the same tree (MXP-07 is in progress in its own worktree); their changes are not touched.

## 4. Procedure

Run from the repository root, on branch `feat/bonsai-mlx`. Locate every edit by the text, not by line number: the line numbers of section 2.1 are for `f5a5334`.

Set `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Set `SNAP=$(mktemp -d)` and `T=$(mktemp -d)`; both are outside the repository.

**Step 0. Preconditions.** Stop and report if one fails.

- **G1 (MXP-08 is merged).** `grep -cF 'runs only `LlamaForCausalLM` and `MistralForCausalLM`' README.md` prints `1`, and `grep -c "^Limits of the MLX backend:" README.md` prints `1`.
- **G2 (BMX-22 is not applied yet).** `grep -c "### Ternary-Bonsai" README.md` prints `0`; `grep -c "### PyTorch backend" README.md` prints `0`; `test ! -e air_llm/tests/test_bonsai_readme_example.py` succeeds.
- **G3 (the code units are merged).** `grep -c "PACK_FILES" air_llm/airllm/bonsai_mlx/source.py` prints 1 or more (BMX-17); `test -f air_llm/tests/test_bonsai_demo.py` succeeds (BMX-18); `grep -c "def generate(" air_llm/airllm/bonsai_mlx/model.py` prints `1`.
- **G4 (the tree is clean for our files).** `git status --short -- README.md air_llm/tests/test_bonsai_readme_example.py` prints nothing.
- **Snapshot.** `git status --short > "$SNAP/before.txt"`.

**Step 1. Bullet 1 of the limits list.** Edit `README.md` with exactly this change (the old text is one line):

- Old: `* The MLX backend, which is the default on a Mac, runs only `LlamaForCausalLM` and `MistralForCausalLM`. Other architectures raise a `ValueError` after `config.json` is fetched and before any weights are downloaded.`
- New: `* The MLX backend, which is the default on a Mac, runs only `LlamaForCausalLM`, `MistralForCausalLM` and the Ternary-Bonsai pack. Other architectures raise a `ValueError` after `config.json` is fetched and before any weights are downloaded.`

Bullets 2 and 3 and the rest of the line are unchanged.

**Step 2. Insert the subsection.** Edit `README.md`. The old string is bullet 4 followed by two empty lines and the next heading; the new string is the same bullet, one empty line, the subsection of 4.2, two empty lines, and the same heading:

- Old: `* Mistral checkpoints whose `config.json` sets a `head_dim` that differs from `hidden_size / num_attention_heads` (for example Mistral-Nemo) are not supported.` + two empty lines + `## Chat Models and Streaming Output`
- New: the same bullet, one empty line, the 4.2 text, two empty lines, `## Chat Models and Streaming Output`.

**4.2 The subsection** (the text between the markers is exact; it contains a `bash` and a `python` fenced block):

````markdown
### Ternary-Bonsai 2.5 (MLX pack)

The Ternary-Bonsai 2.5 27B pack (`model_type` `prism_hadamard_qwen35`) stores its language model with 2-bit weights, and a Hadamard rotation is applied to them at run time. AirLLM reads the text part of the pack only.

Download the pack with the Hugging Face CLI, and pass the local directory:

```bash
hf download prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit --local-dir ./bonsai-25-mlx
```

Or pass the repo id `prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit` to `AutoModel.from_pretrained`: AirLLM then downloads only the six files it reads. The whole pack takes about 9 GB of disk, and the six files take about 8.6 GB of it. AirLLM reads `model.safetensors` in place and makes no split copy.

```python
from airllm import AutoModel

MODEL_PATH = "./bonsai-25-mlx"
model = AutoModel.from_pretrained(MODEL_PATH)

input_ids = model.tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of the United States?"}],
    add_generation_prompt=True,
    return_tensors="np",
    return_dict=False,
)

text = model.generate(input_ids, max_new_tokens=64)
print(text)
```

`generate` takes token ids, so the chat template is applied in your code, as above. It returns the decoded text as a `str`.

Options of `generate`:

* `max_new_tokens`: the maximum number of new tokens. The default is 20.
* Decoding is greedy by default. `do_sample=True` turns on sampling with `temperature` 1.0, `top_k` 20 and `top_p` 0.95, the values in the pack's `generation_config.json`. A `temperature`, `top_k` or `top_p` that you pass replaces its value. Passing them without `do_sample=True` has no effect, and a warning is issued.
* Generation stops at `<|im_end|>` (token 248046) or `<|endoftext|>` (token 248044). The stop token is not returned.

Limits of this class:

* Batch size 1: one sequence per call.
* No images, no video and no MTP head.
* Every generated token reads the weights from disk again, so decoding is slow.
* `compression` is rejected with a `ValueError`, because the pack is already 2-bit.
* Linux with `mlx[cpu]` runs the tests, but Linux is not a target platform.

Status: until `units/DAM-02` (output parity with mlx-vlm on Apple silicon), `units/DAM-03` (peak memory) and `units/DAM-04` (speed) have a result, the Mac path is unverified.
````

**Step 3. The test file.** Create `air_llm/tests/test_bonsai_readme_example.py`. Its content is this skeleton (the planner's text; the implementer may adjust names, not the checks):

```python
"""The example of the Ternary-Bonsai subsection of README.md runs on the tiny pack."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
AIR_LLM_DIR = REPO / "air_llm"
README = REPO / "README.md"


def _subsection_text() -> str:
    lines = README.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("### Ternary-Bonsai 2.5"))
    end = next(i for i in range(start + 1, len(lines)) if re.match(r"#{1,2} ", lines[i]))
    return "\n".join(lines[start:end]) + "\n"


def _first_python_block() -> str:
    match = re.search(r"^```python\n(.*?)^```", _subsection_text(), re.S | re.M)
    assert match, "no Python block in the Ternary-Bonsai subsection"
    return match.group(1)


def test_readme_example_text():
    code = _first_python_block()
    assert "return_dict=False" in code
    assert "model.device" not in code and ".sequences" not in code
    assert len(re.findall(r"^MODEL_PATH = ", code, re.M)) == 1
    assert code.count("max_new_tokens=64") == 1


def test_readme_example_runs_on_tiny_pack(tiny_pack_dir, tmp_path):
    code = _first_python_block()
    code, n = re.subn(r"^MODEL_PATH = .*$",
                      lambda _: f"MODEL_PATH = {json.dumps(str(tiny_pack_dir))}",
                      code, flags=re.M)
    assert n == 1 and code.count("max_new_tokens=64") == 1
    code = code.replace("max_new_tokens=64", "max_new_tokens=3")
    script = tmp_path / "readme_example.py"
    script.write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(AIR_LLM_DIR), "PYTHONDONTWRITEBYTECODE": "1",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    result = subprocess.run([sys.executable, str(script)], cwd=AIR_LLM_DIR, env=env,
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("\n") == 1, repr(result.stdout)
```

The test fails before Step 2 (no heading, so `StopIteration`). After Step 2 it must pass.

**Step 4. Run the checks** of section 5 in order, from the repository root, with `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_bonsai_readme_example.py` for the two tests.

**Step 5. Scope check.** `git status --short > "$SNAP/after.txt"`; `diff "$SNAP/before.txt" "$SNAP/after.txt"` must show only two new lines: ` M README.md` and `?? air_llm/tests/test_bonsai_readme_example.py`. A new line that names any other file belongs to another agent: report it, do not revert it.

**Step 6.** Do not commit and do not push. Do not run `hf download`, `pip install`, or any script against `.models/`.

## 5. One test for each acceptance criterion

All commands run from the repository root, with `VENV` and `T` set as in section 4. The expected values are the ones the planner expects after Steps 1 to 3. In the tables, `\|` is the Markdown escape for a pipe: type a plain `|` for a shell pipe, and keep `\|` inside quotes, where grep reads it as alternation (basic regular expressions).

| # | Tag | Command | Expected | Test |
|---|---|---|---|---|
| AC1 | `linux-local` | `grep -c "### Ternary-Bonsai 2.5" README.md`; `sed -n '/^## MacOS/,/^## /p' README.md \| grep -c "Ternary-Bonsai 2.5"` | `1`; at least `1` | The heading exists once, inside the MacOS section. |
| AC2 | `linux-local` | `awk '/^### Ternary-Bonsai 2.5/{s=1; next} /^## /{s=0} s && /^```python/{p=1; next} p && /^```/{exit} p' README.md > "$T/bonsai_example.py" && test -s "$T/bonsai_example.py" && "$VENV/bin/python" -m py_compile "$T/bonsai_example.py"` | exit status 0 | The first Python block of the subsection compiles. `test -s` fails on an empty extraction. |
| AC3 | `linux-local` | `T tests/test_bonsai_readme_example.py::test_readme_example_runs_on_tiny_pack` | passed | Runs the block with `MODEL_PATH` and `max_new_tokens=3` replaced; exit status 0; stdout has exactly one newline (R-2). |
| AC4 | `linux-local` | `T tests/test_bonsai_readme_example.py::test_readme_example_text` | passed | Block has `return_dict=False`, has neither `model.device` nor `.sequences`, and has one `MODEL_PATH` line and one `max_new_tokens=64`. |
| AC5 | `linux-local` | `sed -n '/^### Ternary-Bonsai 2.5/,/^## /p' README.md \| grep -c "248046"`; the same pipe with `grep -ci "unverified"` | at least `1`; at least `1` | Stop token and the status line are present. |
| AC6 | `linux-local` | Step 5 (the snapshot diff), not `git diff --stat` | only the two new lines of Step 5 | The tree is shared; `git diff --stat` would also show other agents' files (R-7). |

Guard checks, not criteria. Each covers a point of the Scope or of the Files that no criterion covers:

| # | Command | Expected | Covers |
|---|---|---|---|
| E1 | `grep -ci "bonsai\|ternary" README.md` and `sed -n '/^## MacOS/,/^## /p' README.md \| grep -ci "bonsai\|ternary"` | the two counts are equal and at least `1` | Bonsai text only inside the MacOS section (D1). |
| E2 | `grep -cF 'runs only `LlamaForCausalLM`, `MistralForCausalLM` and the Ternary-Bonsai pack.' README.md`; `grep -cF 'only `LlamaForCausalLM` and `MistralForCausalLM`' README.md` | `1`; `0` | Bullet 1 edit (D13). The second count is `0` by design: MXP-08's anchor E4 is gone after this unit. |
| E3 | `sed -n '/^## MacOS/,/^## /p' README.md \| grep "^### " \| tail -1` | `### Ternary-Bonsai 2.5 (MLX pack)` | The subsection is the last `###` of the section, so MTC-08's insertion before it still works (D2). |
| E4 | `git diff HEAD -- README.md \| grep -c '^-[^-]'`; `git diff HEAD -- README.md \| grep '^-[^-]'` | `1`; `-* The MLX backend, which is the default on a Mac, runs only ...` | Only bullet 1 of the existing text is removed; the Linux quick start and the rest are unchanged (D1, D13). |
| E5 | `grep -c '^MODEL_PATH = ' README.md` | `1` | One assignment line for the test to replace (D5). |
| E6 | `sed -n '/^### Ternary-Bonsai 2.5/,/^## /p' README.md \| grep -o "[0-9][0-9.]* \?GB\|[0-9][0-9.]* \?MB\|[0-9][0-9.]* \?ms" \| sort -u` | exactly `8.6 GB` and `9 GB` | No benchmark figure; only the two disk sizes (D11, D14). |
| E7 | `grep -c "bonsai_check" README.md` | `0` | No check-script option is claimed (D15). |

## 6. Decisions taken by the planner

The unit leaves these open. Each is settled here by the simplest option that meets it.

- **R-1. The example path is local.** `MODEL_PATH = "./bonsai-25-mlx"`, the directory that the `hf download` line above fills. The repo id is named in prose. Reason: the example then has one source for the path, and the first run of the example does not start an 8.6 GB download. The test replaces this line, so the choice does not change the test.
- **R-2. "One line of output" means exactly one newline.** `result.stdout.count("\n") == 1`. Reason: the decoded text of three tokens from the tiny vocabulary (C11) has no newline, so `print` writes one. An empty decoded text still gives one newline. `splitlines()` would give 0 lines for an empty text and would hide that case.
- **R-3. The test extracts the block itself**, in Python, and ends the subsection at the next `#` or `##` heading. A `###` heading before this one (MTC-08's PyTorch subsection, if it is placed there) is outside the range, and a `###` heading after it does not end the range. Reason: the test reads the text the way a reader does. The awk command of AC2 is kept for the compile check only.
- **R-4. The example runs from a file, with `PYTHONPATH` set to `air_llm/`.** `python file.py` puts the file's directory on `sys.path`, not the working directory, so `import airllm` needs `PYTHONPATH`. This is the pattern of `test_bonsai_demo.py` (C13).
- **R-5. No `enable_thinking` argument.** The example is the unit's call, exactly. See OP-1.
- **R-6. No link to the new heading.** Bullet 1 names "the Ternary-Bonsai pack" in words. A link would need GitHub's anchor rule (A6); the words need no rule.
- **R-7. Scope by snapshot, not by `git diff --stat`.** Same reason as MXP-08 R-12: other agents write to this tree.
- **R-8. Status and links in code spans.** The status paragraph names `units/DAM-02`, `units/DAM-03` and `units/DAM-04` in code spans, not links, so the README does not depend on the `units/` folder layout.

## 7. Review parts

One part (Part 1). It holds every step and every check: Steps 0 to 6 (with the texts of 4.1 and 4.2 and the test file of Step 3), AC1 to AC6, and E1 to E7. The change is one list item, one subsection and one test file, all in one commit. The reviewer checks: the text of Step 1 and of 4.2 is exact; every claim of 4.2 matches the file and line in section 2.1 (C3 to C9, C22, C23); the test file is the skeleton of Step 3 (names may differ); AC1 to AC6 and E1 to E7 give their expected values; `git status` shows only the two files of Step 5.

## 8. Agreement with the other units

The shared file is `README.md`. The units that change it are MXP-08 (done), BMX-22 (this plan) and MTC-08 (blocked by BMX-22), in that order; the blockers force the order.

- **MTC-08 (after BMX-22).** Its change, from its Scope: (a) it inserts `### PyTorch backend on macOS (experimental)` after the limits list and before the Bonsai subsection; (b) it changes bullet 3 ("No compression") to point to its subsection. What this plan does to make both correct in either order:
  - BMX-22 changes bullet 1 only and does not touch bullet 3, so MTC-08's edit of bullet 3 does not conflict with it.
  - The Bonsai subsection is inserted after the last bullet of the limits list and after any `### PyTorch backend` subsection that is already there. Merged in this order, the section reads: limits list, PyTorch subsection, Bonsai subsection. If MTC-08 were merged first, its subsection would come at the end of the section (the Bonsai heading is absent), and BMX-22 would append after it: the same order. The blockers fix the actual order.
  - The heading text is exact (D3), so MTC-08's AC 3 and its `grep -c "### Ternary-Bonsai 2.5"` hold.
  - The test extracts from the Bonsai heading to the next `#`/`##` heading (R-3), so a PyTorch subsection placed before it does not change the extracted block, and `T tests/test_bonsai_readme_example.py` still passes after MTC-08 (MTC-08 AC 3).
  - MTC-08's Decisions rely on the words "the default MLX backend" in bullet 1 (C17, `units/MTC-08` line 32). Bullet 1 keeps "which is the default on a Mac" (D13).
  - MTC-08 says "The Bonsai class is not affected" by the one-backend rule. Consistent with MTC-05 (C18): `backend="torch"` with a Bonsai pack raises `ValueError`. This plan says nothing about `backend`.
- **MXP-08 (done).** Its bullet 1 phrase (D9) is replaced by design, and its guards E1 and E4 are invalid after this unit (C20). Its bullet 2 is scoped to Llama and Mistral (R-2 there) and stays true; this plan adds only sampling text inside the Bonsai subsection, which is where the scope is explained.
- **MXP-06 (done) and MXP-07 (planned).** Their workflows run `python -m pytest tests` from `air_llm/` (`.github/workflows/tests-linux.yml` line 37; `plans/MXP-07.md` D6), so the new test also runs there. It needs only the tiny pack, the root `README.md` of the checkout and no network, so it holds in either merge order with MXP-07.
- **BMX-21 (done, parallel).** No file in common (C15). The README does not cite the smoke or its `## Result` (D14).
- **BMX-20 (done).** The README does not name `scripts/bonsai_check.py` (D15, E7).
- **BMX-17 and BMX-18 (done).** The repo-id sentence (D10) is true by the code in C3 and C6. The example uses the same class as the demo (`test_bonsai_demo.py`).
- **DAM-01 (blocked by BMX-22 and MTC-08).** No README check in DAM-01. DAM-09 step 2 runs the Linux quick start, which this plan does not change (E4).
- **DAM-02, DAM-03, DAM-04.** The status paragraph names them by id. The ids must stay as they are.
- **`units/README.md`, row `README.md`.** States MXP-08, then BMX-22, then MTC-08, which matches the blockers. This plan does not change it (OP-2 for its description).

## 9. Open points

- **OP-1. The example runs the pack in thinking mode.** The pack's template defaults to thinking (C9), and the example does not pass `enable_thinking`. The output on the real pack may start with reasoning text (A5). The pack's own quickstart passes `enable_thinking=False` (pack README line 51), which would be one more argument in the example; the test would not change, because the template accepts the argument. Not decided here: the unit lists the call, and R-5 keeps it. The owner may add the argument before the Mac run (DAM-02).
- **OP-2. `units/README.md` describes BMX-22 as "adds a subsection"** in its row for `README.md` (C19). BMX-22 also edits bullet 1. The description is not wrong for the order, but it is incomplete. Not changed here: `units/README.md` is not this unit's file.
- **OP-3. `modules/bonsai-mlx.md` line 41 names BMX-22's blockers as "needs 18, MXP-08".** The unit's `blocked_by` also has BMX-17 (`plans/BMX-17.md`, O-1). Not changed here: the module file is not this unit's file.
- **OP-4. The unit's "Why" cites "line 190, CHECKED".** At `f5a5334` the sentence is at line 214 (C2). The number is informational. Not changed here.
- **OP-5. The example's path and the disk figure are the planner's choices.** R-1 (local path) and D11 (9 GB and 8.6 GB) can be changed by the owner without changing any check: AC5 and E6 would then need the new figures.
- **OP-6. Nothing here runs on Apple silicon or on the real pack.** The example's output, the download, and the claims of the status line are proved by DAM-01 to DAM-04, not by this unit. This is by design: a DAM unit never blocks a code unit.
