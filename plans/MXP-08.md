---
id: MXP-08
title: "Correct the README Mac path: MLX backend, arm64 check, Llama quick start, limits"
unit: units/MXP-08-readme-mac-path.md
module: mlx-platform
phase: phase:docs
milestone: M5
based_on: 67af27d
status: planned
---

# MXP-08 — Plan: README Mac path

This plan implements `units/MXP-08-readme-mac-path.md`. It changes one tracked file, the root `README.md`: the `## MacOS` section is rewritten, and one pointer sentence is added after the Linux quick start. No code, no test file, no other document.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The target is the root `README.md`. `air_llm/README.md` is git-ignored, so the unit's `README.md` in its Files list means the root file. Every command runs from the repository root. | Unit, Files; `.gitignore` line 9 (CHECKED: `git check-ignore`; `git ls-files` lists no `air_llm/README.md`) |
| D2 | Only the `## MacOS` section (lines 183 to 192) is rewritten. One pointer sentence goes after the Linux note (line 145). The Linux quick start (lines 98 to 142) is unchanged. | Unit, Scope; `units/README.md`, "Files that more than one unit changes" (row `README.md`); `units/LMX-05` cites line 134 of the Linux example |
| D3 | The MacOS section names the MLX backend as the default on a Mac, with the word "by default". | Unit, Scope; P13 (`docs/apple-silicon-limitations.md` line 259); `auto_model.py` lines 100 to 117 (on darwin every model goes to `AirLLMLlamaMlx` or the Bonsai class) |
| D4 | Requirements: Apple silicon, macOS 14.0 or later, native arm64 Python. The check command `python3 -c "import platform; print(platform.machine())"` must print `arm64`. The Stack Overflow link is removed. | Unit, Scope; P5 (line 251); `docs/apple-silicon-review.md` line 44 and line 85 (`sw_vers`); F8 (line 51) |
| D5 | The install note says `pip install airllm` installs `mlx` on Apple silicon, and `torch` as on Linux. True now that MXP-04 is merged (see D7). | Unit, Scope; `air_llm/setup.py` `install_requires` (CHECKED: line 40 `'mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"'`; `torch>=2.4`, `psutil` and `numpy` for every platform) |
| D6 | The root `requirements.txt` note says, as the unit asks, that the file is for the training code and is not the Mac path, and adds P3's reasons (pins that conflict with `setup.py`, or have no macOS arm64 wheel). | Unit, Scope; P3 (line 249); `requirements.txt` lines 1 to 9 (CHECKED: `peft`, `wandb`, `einops`, `evaluate`); `training/README_en.md` lines 66 and 76 and `rlhf/README_en.md` line 68 install it for the Anima QLoRA training (`training/qlora.py`, `rlhf/qlora_dpo.py`) (CHECKED) |
| D7 | `pip install airllm` installs `mlx` only after MXP-04. MXP-04 is a blocker of MXP-08 (unit change, commit 6d1f1c4) and is done and merged (commits `2be205e`, `c20548b`; CHECKED: the marker is at `air_llm/setup.py` line 40). Gate G1 re-checks it. | MXP-04 unit, Scope; `air_llm/setup.py`; `units/README.md`, "Blocker notation" (an order that matters is a blocker) |
| D8 | The example is the Llama one of P12: `AutoModel.from_pretrained`, `model.tokenizer(..., return_tensors="np")["input_ids"]`, `model.generate(input_ids, max_new_tokens=20)`, `print(output)`. No `model.device`, no `.sequences`. | Unit, Scope; P12 (line 258); `airllm_llama_mlx.py` line 265 (`self.tokenizer`), line 290 (`generate(self, x, temperature=0, max_new_tokens=None, **kwargs)`), line 302 (returns `str`) |
| D9 | The limits list has four bullets. Bullet 1 keeps the exact phrase "runs only `LlamaForCausalLM` and `MistralForCausalLM`", which BMX-22 edits. Bullet 3 starts "No compression", which MTC-08 edits. | BMX-22, Scope; MTC-08, Scope; `units/README.md` table (row `README.md`) |
| D10 | Bullet 2 ("decoding is greedy only") is limited to Llama and Mistral checkpoints. The unit's claim holds in the code (see R-2). | Unit, Scope; `airllm_llama_mlx.py` lines 391 and 467 (`sample(y)`, no temperature passed); `modules/llama-mlx.md` line 55 |
| D11 | The `head_dim` bullet says "sets a `head_dim` that differs from `hidden_size / num_attention_heads`". | P15 (line 261); F5 (line 48: failure point not verified); `airllm_llama_mlx.py` lines 40 to 41 and 53 to 75 (see R-3) |
| D12 | The example's repository is `meta-llama/Llama-3.1-8B-Instruct`, which the unit names. The README says it is gated and points to `hf_token`. | Unit, Scope and Decisions ("a Llama or Mistral example"); `airllm_llama_mlx.py` line 235 (`hf_token` argument); `auto_model.py` lines 100 to 117 (kwargs passed through) |
| D13 | The text does not name Bonsai. BMX-22 owns every Bonsai mention. | Unit, Out of scope; `modules/mlx-platform.md`, "Ordering" (MXP-08 writes no Bonsai text) |
| D14 | No test file is added. The unit's Files list names only `README.md`, and its AC 5 requires that file to be the only one changed. Each criterion keeps its own command as its test. | Unit, Files and AC 5; `units/README.md`, "Testing principles" (README changes are proved by grep) |
| D15 | Nothing is committed or pushed. The orchestrator commits. | Task instructions |

## 2. Facts checked and assumed

### 2.1 Checked

Checks were made by reading the files and by a dry run on a copy of the README in `/tmp/mxp08-plan` (outside the repository). The dry run used the venv `$HOME/.venvs/airllm-bonsai`. The repository was not changed.

- **C1** Tracked files. `git ls-files` lists the root `README.md`, `README_ja.md` and the sub-project READMEs, and no `air_llm/README.md`. `.gitignore` line 9 is `air_llm/README.md`.
- **C2** Current root README. Lines 183 to 192 are the MacOS section. Line 185 is "run the code the same as on linux". Line 188 holds the only Stack Overflow link in the file (`grep -c stackoverflow` gives 1). Line 190 is the architecture list. Line 192 is the notebook link (no space before `(`, so P17 is already fixed). Lines 104 to 142 are the Linux example, and line 134 is `max_new_tokens=20`. Line 145 is the "Note: During inference" paragraph; line 146 is a single space and line 147 is empty. Lines 109, 133 and 138 hold the Qwen example, `model.device` and `.sequences`. The unit's "after line 139" falls inside the Linux code block (R-4).
- **C3** Structure. Line 195 is `## Chat Models and Streaming Output`, the next `## ` heading. The MacOS section has no `###` subsection. `grep -c "### Ternary-Bonsai" README.md` is 0, so BMX-22 is not merged.
- **C4** Gate. `air_llm/airllm/auto_model.py` line 34 is `MLX_ARCHITECTURES = {"LlamaForCausalLM", "MistralForCausalLM"}`. Lines 100 to 117 hold the darwin branch: `get_architecture` fetches `config.json` first, an unknown architecture raises `ValueError` (lines 112 to 116), and the MLX class is built after that.
- **C5** MLX Llama class, `air_llm/airllm/airllm_llama_mlx.py`. Line 185 defines `sample(logits, temperature=0)`. Line 235 has `hf_token`. Line 265 sets `self.tokenizer`. Line 290 is `generate(self, x, temperature=0, max_new_tokens=None, **kwargs)`. Line 297 is `if len(tokens) >= max_new_tokens:`, so omitting the argument raises `TypeError`. Lines 391 and 467 call `sample(y)` and `sample(self.output(...))` with no temperature, so decoding is greedy and `temperature` is accepted and not used. Line 302 returns `s`, a `str`. `_coerce_to_mlx_array` (lines 192 to 205) converts NumPy arrays.
- **C6** `head_dim`. Lines 40 to 41 set `head_dim = dim // n_heads` when the config has none. `get_model_args_from_config` (lines 53 to 75) never reads `head_dim` from the config.
- **C7** `air_llm/setup.py` (re-checked at revision, HEAD `545994a`). `install_requires` lists `torch>=2.4` for every platform, and line 40 is `'mlx>=0.32.4; sys_platform == "darwin" and platform_machine == "arm64"'` (MXP-04, commit `2be205e`), followed by `psutil` and `numpy`. So the install sentence of 4.1 ("installs `mlx` on Apple silicon, as well as `torch` and the other dependencies") is true.
- **C8** `air_llm/airllm/__init__.py`. Line 4 imports `check_macos_arch` from `._platform_guard`, and line 6 calls it, so MXP-05 is in place.
- **C9** `requirements.txt` at the root. Lines 1, 4, 7 and 8 match P3: `bitsandbytes==0.39.0`, `accelerate` pinned to `v0.20.3`, `scikit-learn==1.2.2`, `sentencepiece==0.1.99`. It also pins `peft`, `einops`, `evaluate` and `wandb`, the training dependencies; `training/README_en.md` lines 66 and 76 and `rlhf/README_en.md` line 68 tell the user to install it before the Anima training scripts. No unit changes this file.
- **C10** Change IDs. P3 (line 249), P5 (251), P12 (258), P13 (259), P14 (260), P15 (261), F5 (48), F8 (51). `docs/apple-silicon-limitations.md` line 18 says "Model compression does not work". `docs/apple-silicon-review.md` line 44 says `mlx` needs macOS 14.0 or later, and line 85 names `sw_vers -productVersion`.
- **C11** Units that touch the README. A grep of the `Files` sections gives three units: MXP-08, BMX-22 and MTC-08, all `README.md`. Their order is MXP-08, BMX-22, MTC-08 (BMX-22 `blocked_by` includes MXP-08; MTC-08 `blocked_by` includes BMX-22). The units that cite the README in prose are LMX-05 (line 134, Linux example) and DAM-09 step 2 (the Linux quick start). Neither changes with this plan.
- **C12** Edits that BMX-22 and MTC-08 make. BMX-22 appends `### Ternary-Bonsai 2.5 (MLX pack)` at the end of the section and edits the phrase "only `LlamaForCausalLM` and `MistralForCausalLM`". MTC-08 inserts `### PyTorch backend on macOS (experimental)` after the limits list and before the Bonsai subsection, and changes the "no compression" item.
- **C13** Notebook. `air_llm/examples/run_on_macos.ipynb` exists.
- **C14** Tests. `air_llm/tests/test_mlx_llama_generate.py` line 22 is `PROMPT = np.array([[1, 3, 4]])`. The MLX tests already pass NumPy integer arrays to `generate`. LMX-01 is done. This was read, not run.
- **C15** Dry run of the candidate section (section 4.1 below) on a copy of the README, with the unit's commands and the venv. AC1 prints 0 and 0. AC2 prints 1 and 0. AC3 prints 0, 1 and 1. The extracted block compiles (`py_compile` exit 0). E1 to E6 print the values in section 5. The Linux example lines 98 to 142 are identical to `HEAD`.
- **C16** Before the edit, on the unmodified README: `platform.machine()` count 0, `stackoverflow` count 1, `requirements.txt` count 0, `head_dim` count 0. So AC2 and AC3 fail before the edit. AC1 prints 0 before the edit too, so it does not discriminate.
- **C17** The unit's awk command for AC4 does not stop at the next `## ` heading. On the unmodified README it extracts 673 bytes, the Python block of "Chat Models". It would therefore pass the compile check without a Mac block. The fixed command (section 5) gives 0 bytes on the unmodified README and 306 bytes on the candidate.
- **C18** Other plans. At revision (HEAD `545994a`) the only other plan that is draft or planned is `plans/BMX-21.md` (draft). Its Files are `air_llm/tests/test_bonsai_real_pack_smoke.py` and the `## Result` section of its unit; its section 3 lists `README.md` as not changed. No file in common. BMX-19, BMX-20 and MXP-04 are done. `plans/MXP-05.md` (done) and `plans/MXP-03.md` (done) give the structure used here.
- **C19** Tree state. At `HEAD` 67af27d, `git status --short` printed nothing at planning time. At revision (HEAD `545994a`), `git diff --stat 67af27d HEAD -- README.md requirements.txt air_llm/setup.py air_llm/airllm/` lists only `air_llm/setup.py` (MXP-04, 4 lines added), so the README and code line numbers above still hold (re-read: README lines 145, 183, 192; `auto_model.py` line 34; `airllm_llama_mlx.py` lines 40 to 41, 185, 235, 265, 290, 297, 302, 391, 467). The working tree has another agent's change to `plans/BMX-21.md`; step 4's snapshot handles that. A second dry run at revision, on `git show HEAD:README.md` in a temp directory with 4.1 and 4.2 applied, gave the values of C15 again.

### 2.2 Read from the docs, not run

- The macOS 14.0 floor, from the wheel tags in `docs/apple-silicon-review.md` line 44. Not run.
- The `x86_64` value for an Intel Mac, and the value under Rosetta (A5). The check is DAM-05 on a Mac.

### 2.3 Assumed (not run)

- **A1** `meta-llama/Llama-3.1-8B-Instruct` exists, has the architecture `LlamaForCausalLM`, and is gated. Not checked: no network during planning.
- **A2** The example runs end to end on Apple silicon: the NumPy `input_ids` reach `generate`, the tokens are produced and `print` shows the text. Not run. No code unit runs it. The first run would be on the Mac host (DAM-01).
- **A3** `model.tokenizer(text, return_tensors="np")["input_ids"]` returns a `(1, L)` integer array. This follows from the transformers API and from C14.
- **A4** Mistral-Nemo has a `head_dim` that differs from `hidden_size / num_attention_heads`. It is given only as an example, and no test checks it.
- **A5** Under Rosetta, `platform.machine()` prints `x86_64`. This is MXP-05's assumption (its OP-3).
- **A6** The `hf_token` value given to `from_pretrained` reaches the gated download (`find_or_create_local_splitted_path(..., hf_token=...)`, `airllm_llama_mlx.py` line 247). Read, not run.

## 3. Files to change

- `README.md` (root, tracked). Lines 183 to 192 are replaced by the section in 4.1. One paragraph (4.2) is inserted after line 145.
- `plans/MXP-08.md` (this plan). The orchestrator commits it.

Not changed: `air_llm/README.md` (git-ignored), `requirements.txt`, `air_llm/setup.py` (MXP-04), `air_llm/airllm/*`, `air_llm/tests/*`, `docs/*`, `units/*`, `modules/*`, `plans/DECISIONS.md`, and the other plans.

## 4. Procedure

Run from the repository root, on branch `feat/bonsai-mlx`. Other agents work in the same tree. Touch only `README.md`.

**Step 0. Preconditions.** Stop and report if one fails.

- **G1 (MXP-04 is merged).** `grep -c 'sys_platform == "darwin" and platform_machine == "arm64"' air_llm/setup.py` prints 1 or more. At revision it printed 1 (C7). MXP-04 is a blocker of MXP-08 (D7), so this only re-checks it.
- **G2 (BMX-22 and MTC-08 are not merged).** `grep -c "### Ternary-Bonsai" README.md` and `grep -c "### PyTorch backend" README.md` both print 0.
- **G3 (the old lines are the planned lines).** `sed -n '183p' README.md` is `## MacOS`, and `sed -n '192p' README.md` starts with `Example [python notebook]`. Also `sed -n '145p' README.md` starts with `Note: During inference`.
- **Snapshot.** `git status --short > /tmp/mxp08-before.txt`.

**Step 1. Replace lines 183 to 192** with the text in 4.1. The text is exact.

**Step 2. Insert after line 145.** Add a blank line, then the sentence in 4.2, and keep the blank lines that follow the note. Lines 146 (a single space) and 147 (empty) of the current file stay.

**Step 3. Run the tests** in section 5, in order, from the repository root.

**Step 4. Scope check.** `git status --short > /tmp/mxp08-after.txt`, then `diff /tmp/mxp08-before.txt /tmp/mxp08-after.txt` must show only the new line ` M README.md`. `git diff --name-only -- README.md` prints `README.md`.

**Step 5.** Do not commit and do not push. The orchestrator commits.

**4.1 The MacOS section** (replaces lines 183 to 192):

````markdown
## MacOS

On a Mac, `AutoModel` uses the MLX backend by default, not the PyTorch code that runs on Linux. Install airllm and run the example below.

* [Apple silicon](https://support.apple.com/en-us/HT211814) with macOS 14.0 or later.
* A native arm64 Python. Check it with `python3 -c "import platform; print(platform.machine())"`; it must print `arm64`. An Intel Mac, or a Python that runs under Rosetta, prints `x86_64`, and then `import airllm` stops with an error.
* `pip install airllm` installs `mlx` on Apple silicon, as well as `torch` and the other dependencies. The `requirements.txt` in the repository root is for the training code in `training/` and `rlhf/`, not the Mac path: do not install it on a Mac, because it pins versions that conflict with `setup.py` or have no macOS arm64 wheel.

The example uses a gated repo: accept its licence on Hugging Face and pass your token as `hf_token` to `from_pretrained`, as in [Configurations](#configurations).

```python
from airllm import AutoModel

model = AutoModel.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

input_ids = model.tokenizer("What is the capital of the United States?",
                            return_tensors="np")["input_ids"]

output = model.generate(input_ids, max_new_tokens=20)

print(output)
```

`generate` takes the token ids as its first argument and returns the decoded text as a `str`.

Example [python notebook](https://github.com/lyogavin/airllm/blob/main/air_llm/examples/run_on_macos.ipynb)

Limits of the MLX backend:

* The MLX backend, which is the default on a Mac, runs only `LlamaForCausalLM` and `MistralForCausalLM`. Other architectures raise a `ValueError` after `config.json` is fetched and before any weights are downloaded.
* For Llama and Mistral checkpoints, decoding is greedy only; the `temperature` argument is accepted and not used.
* No compression: the `compression` argument is not supported on the MLX backend.
* Mistral checkpoints whose `config.json` sets a `head_dim` that differs from `hidden_size / num_attention_heads` (for example Mistral-Nemo) are not supported.
````

**4.2 The pointer sentence** (after line 145, its own paragraph):

```
On a Mac this example does not run; use the example in [MacOS](#macos) instead.
```

## 5. One test for each acceptance criterion

All commands run from the repository root. The tests are the unit's own commands. Expected values are the ones from the dry run (C15).

| # | Tag | Command | Expected | Test |
|---|---|---|---|---|
| AC1 | `linux-local` | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -c "model.device"` and the same with `grep -c "\.sequences"` | `0` and `0` | Both counts are 0. |
| AC2 | `linux-local` | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -c "platform.machine()"`; `grep -c "stackoverflow" README.md` | at least `1`; `0` | The check command is in the section; the link is gone. |
| AC3 | `linux-local` | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -ci "same as on linux"`; `grep -c "requirements.txt" README.md`; `grep -ci "head_dim" README.md` | `0`; at least `1`; at least `1` | The old sentence is gone; the note and the limit are present. |
| AC4 | `linux-local` | `awk '/^## MacOS/{s=1; next} /^## /{s=0} s && /^```python/{p=1; next} p && /^```/{exit} p' README.md > "$T/mac_example.py" && test -s "$T/mac_example.py" && "$VENV/bin/python" -m py_compile "$T/mac_example.py"`, with `T=$(mktemp -d)` outside the repository | Exit status 0 | The block compiles. `test -s` makes the check fail when nothing is extracted (C17). |
| AC5 | `linux-local` | Step 4: the snapshot diff, and `git diff --name-only -- README.md` | Only ` M README.md` is new; the name list is `README.md` | The unit's `git diff --stat` would also show other agents' files in this shared tree, so the snapshot compares before and after (R-12). |

Guard checks, not criteria. Each covers a Scope item that no criterion covers:

| # | Command | Expected | Covers |
|---|---|---|---|
| E1 | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -ci "bonsai\|ternary"` | `0` | No Bonsai text (D13). Valid only before BMX-22 merges. |
| E2 | `sed -n '/^## Quickstart/,/^## Model Compression/p' README.md \| grep -c "(#macos)"` | at least `1` | The pointer sentence (4.2). |
| E3 | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -c "by default"`; the same with `grep -c "14.0"` | at least `1`; at least `1` | The default backend (D3); the macOS version (D4). |
| E4 | `grep -cF 'only `LlamaForCausalLM` and `MistralForCausalLM`' README.md`; `grep -ci "^\* No compression" README.md` | `1`; `1` | The anchors that BMX-22 and MTC-08 edit (C12). |
| E5 | `awk` extraction of AC4 into `"$T/mac_example.py"`, then `grep -c 'return_tensors="np"'` and `grep -c 'generate(input_ids, max_new_tokens=20)'` on that file | `1`; `1` | The example arguments (D8). |
| E6 | `diff <(git show HEAD:README.md \| sed -n '98,142p') <(sed -n '98,142p' README.md)` | no output, exit 0 | The Linux example is unchanged (D2). Run before the orchestrator commits. |

Dry-run values (C15): AC1 0, 0. AC2 1, 0. AC3 0, 1, 1. AC4 exit 0. E1 0. E2 1. E3 1, 1. E4 1, 1. E5 1, 1. E6 identical.

## 6. Decisions taken by the planner

The unit leaves these open. Each is settled here by the simplest option that meets it.

- **R-1. Example model.** Kept as the unit has it, `meta-llama/Llama-3.1-8B-Instruct`, with a note that it is gated. The ungated option, `TinyLlama/TinyLlama-1.1B-Chat-v1.0` (used in `air_llm/tests/test_streaming_gpu.py` line 11), would avoid the gate, but the unit names Llama 3.1, and the note costs one sentence.
- **R-2. Greedy bullet is scoped.** "decoding is greedy only" is limited to Llama and Mistral checkpoints. The MLX backend as a whole is not greedy after BMX-22 adds sampling for the Bonsai class (its `do_sample=True` option). An unscoped bullet would contradict BMX-22's subsection in the same section. The claim is true of the MLX Llama class (C5).
- **R-3. `head_dim` wording.** The bullet names the condition in the code, not any `head_dim` in the config. A Mistral with `head_dim` equal to `hidden_size / num_attention_heads` is not excluded. P15 and F5 both say "not supported" with an unverified failure point, so the bullet does not say what fails.
- **R-4. Pointer position.** The unit says "after line 139". Line 139 is inside the Linux code block (lines 104 to 142). The sentence goes after the note at line 145, as its own paragraph. Lines 98 to 145 are not changed, so line 134 (cited by LMX-05) stays where it is.
- **R-5. Order inside the section.** Intro, requirements, install, example, notebook link, then the limits list last. The limits list is last so that BMX-22 and MTC-08 append and insert at places that are the same in either order (section 8).
- **R-6. Install sentence.** It is true only after MXP-04. The reviser made MXP-04 a blocker of MXP-08 (commit 6d1f1c4); MXP-04 is now merged (C7), and gate G1 re-checks it.
- **R-7. `requirements.txt` wording.** States "for the training code", as the unit asks, and names the two folders that install it (`training/`, `rlhf/`); it adds P3's reasons in one clause (D6).
- **R-8. Gated repo note.** One sentence, pointing to `hf_token` in the code that accepts it (`airllm_llama_mlx.py` line 235). The README does not give a login command, because the CLI name differs between huggingface_hub versions.
- **R-9. Rosetta and `x86_64` sentence.** Added to the requirements bullet, so the README matches MXP-05's guard (`__init__.py` lines 4 and 6). It is not an AC. Its Rosetta part is A5.
- **R-10. Guard checks.** E1 to E6 are added for Scope items no criterion covers. None of them changes a criterion.
- **R-11. AC4 fixes.** The awk command stops at the next `## ` heading (C17), and `test -s` makes an empty extraction fail.
- **R-12. AC5 in a shared tree.** The unit's `git diff --stat` would show other agents' changes. The snapshot compares `git status --short` before and after the edit.

## 7. Review parts

One part. The change is one section and one sentence in one file.

- **Part 1 — README text and the tests in section 5.** Steps 0 to 5 (gates G1 to G3 and the snapshot, the section replacement, the pointer sentence, the test run, the scope check, no commit) and tests AC1 to AC5 and E1 to E6. The reviewer checks: the section text is the text of 4.1; the pointer is the text of 4.2; each AC command gives the expected value; E1 to E6 pass; the Linux lines 98 to 142 are unchanged; `git status --short` shows only `README.md` added.

## 8. Agreement with the other units

The shared file is `README.md`. The units that change it are MXP-08, BMX-22 and MTC-08, in that order, and the order is forced by the blockers (BMX-22 `blocked_by` MXP-08; MTC-08 `blocked_by` BMX-22).

- **BMX-22 (after MXP-08).** Its change, from its Scope: (a) it appends `### Ternary-Bonsai 2.5 (MLX pack)` at the end of the MacOS section; (b) it edits the limits phrase "only `LlamaForCausalLM` and `MistralForCausalLM`" to name the Bonsai pack as a third kind. Its sampling statements (`do_sample=True`, `temperature` 1.0, `top_k` 20, `top_p` 0.95) sit in its subsection, so bullet 2 (greedy, Llama and Mistral only, R-2) stays true. Its test `sed -n '/^### Ternary-Bonsai 2.5/,/^## /p' README.md | grep -c 248046` is not affected by this plan.
- **MTC-08 (after BMX-22).** Its change: (a) it inserts `### PyTorch backend on macOS (experimental)` after the limits list and before the Bonsai subsection; (b) it changes bullet 3 ("No compression") to point to that subsection.
- **Either order.** The two edits of BMX-22 and MTC-08 touch different places: BMX-22 edits bullet 1 and appends at the end of the section; MTC-08 edits bullet 3 and inserts before the Bonsai heading, or at the end of the section if that heading is absent. Both orders give the same text: limits list, then the PyTorch subsection, then the Bonsai subsection. The blockers fix the actual order, so this is a check, not a need for a fix.
- **E1 and AC1 after BMX-22.** E1 is valid only before BMX-22 merges, because BMX-22 adds the word "Bonsai" to the section by design. The reviser of BMX-22 must not reuse E1.
- **BMX-22 and bullet 2.** BMX-22's planner should not extend bullet 2 to the Bonsai class. Bullet 2 is scoped to Llama and Mistral (R-2).
- **LMX-05.** Its default `max_new_tokens=20` matches the example, which passes 20 explicitly. The README does not say the argument is required, so the text stays right before and after LMX-05 (the unit's own note). Its tests use NumPy arrays (C14), which the example also uses.
- **LMX-06 (P14).** Makes "No compression" a `ValueError` at construction, which the bullet's "not supported" describes. Before LMX-06 the docs say compression "does not work" (C10).
- **MXP-04 (done).** Its install marker (`air_llm/setup.py` line 40) is what the sentence of D5 describes. MXP-04 is a blocker of MXP-08 (commit 6d1f1c4); gate G1 re-checks it.
- **BMX-18 (done) and bullet 1.** BMX-18 already routes the Bonsai pack on macOS (`auto_model.py`, the `_bonsai_class()` returns before the `MLX_ARCHITECTURES` check). So between the merge of MXP-08 and the merge of BMX-22, bullet 1 ("runs only `LlamaForCausalLM` and `MistralForCausalLM`") omits the Bonsai pack. This is the unit's own split (MXP-08 writes no Bonsai text; BMX-22 changes this line, and BMX-22 is blocked by MXP-08), so it is accepted, not changed here.
- **MXP-05.** The `x86_64` sentence matches the guard's message and its condition (`__init__.py` lines 4 and 6, C8).
- **DAM-09 step 2.** Runs the Linux quick start on a Mac with `backend="torch"`. The Linux example is unchanged (E6), so DAM-09 still applies.
- **DAM-01, DAM-05.** No README check. Nothing to change.
- **Other plans.** The only other draft or planned plan is BMX-21 (C18). It does not change `README.md`, so either merge order is correct.
- **`units/README.md`, row `README.md`.** States MXP-08, then BMX-22, then MTC-08, which matches the blockers. This plan does not change it.
- **`modules/mlx-platform.md`.** "MXP-08 writes no Bonsai text" holds (E1, D13).

## 9. Open points

- **OP-1. Closed.** MXP-04 was made a blocker of MXP-08 (commit 6d1f1c4) and is now done and merged (C7). Left stale, not changed by a reviser (module file): `modules/mlx-platform.md` lines 7 and 24 still say MXP-08 has no blockers and runs from the start.
- **OP-2. Corrections to the unit text, for the reviser.** (a) "after line 139" should read "after line 145" (R-4). (b) AC4's awk command needs the stop at the next `## ` heading and a non-empty check (R-11). (c) AC5's `git diff --stat` does not work in a shared tree (R-12). None of these changes what the unit asks for. The plan meets each criterion as written; (b) and (c) only make the check stricter or usable in a shared tree.
- **OP-3. The example is not run on any machine in this plan** (A2). The Apple silicon host (DAM-01) is the only place for that. The owner decides whether to add a host check. A DAM unit never blocks a code unit.
- **OP-4. Unverified facts.** A1 (the repo id and its architecture) and A5 (Rosetta) are assumed. A1 would be checked by the first run on the Mac.
- **OP-5. The `temperature` argument.** The bullet says it is accepted and not used (C5). If a later unit makes `temperature` act, bullet 2 must change. `modules/llama-mlx.md` line 55 says it stays unused.

## 10. Summary of checked and assumed

- **Checked by reading**: the unit, the module, the units README, DECISIONS, the BMX-22, MTC-08 and MXP-04 units, the root README (lines 98 to 195), `auto_model.py` (lines 34, 100 to 117), `airllm_llama_mlx.py` (lines 40 to 41, 53 to 75, 185 to 205, 235, 265, 290 to 302, 391, 467), `air_llm/setup.py`, `air_llm/airllm/__init__.py` (lines 4, 6), `requirements.txt`, the docs rows P3, P5, P12 to P15, F5, F8, and the review lines 44 and 85.
- **Checked by a dry run** in `/tmp/mxp08-plan` (C15 to C17): the candidate section and the AC and E commands; the awk extraction, which was fixed; the unmodified README fails AC2 and AC3 as it should.
- **Assumed, not run**: A1 to A6 (section 2.3).
- **Open**: OP-2 (unit text notes), OP-3 (no Mac run), OP-4 and OP-5. OP-1 is closed.
