---
id: MTC-08
title: "README: the experimental PyTorch backend on macOS"
unit: units/MTC-08-readme-torch-backend.md
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
based_on: 38fd948
status: draft
---

# MTC-08 — Plan: README the experimental PyTorch backend on macOS

This plan implements `units/MTC-08-readme-torch-backend.md`. It changes two files: `README.md` (one subsection inserted between the limits list and the Bonsai subsection, and the "No compression" item of the limits list reworded) and a new test file `air_llm/tests/test_macos_torch_readme_section.py`. The new file is **not** in the unit's Files list; it is proposed here under the parent's standing order that a README unit commits its checks, and it is open point OP-1. The plan was written on `38fd948` with a clean tree (`git status --short` empty). All six blockers are `status: done` (section 2.1, K15). No code, no install, no download, no Mac run: every check is linux-local.

Summary: the subsection `### PyTorch backend on macOS (experimental)` goes after bullet 4 of the limits list (line 217) and before `### Ternary-Bonsai 2.5 (MLX pack)` (line 219). Bullet 3 ("No compression", line 216) gets an anchor link to it. The new test file checks the unit's three grep criteria, the ordering and the link with regexes on `README.md`.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The subsection heading is exactly `### PyTorch backend on macOS (experimental)`. It is placed after the limits list (last bullet line 217, blank line 218) and before the heading `### Ternary-Bonsai 2.5 (MLX pack)` (line 219). Its body contains no line that starts with `##`, so the unit's sed range `/^### PyTorch backend on macOS/,/^##/p` stops at the Bonsai heading. | Unit, Scope; `units/README.md` row `README.md` (line 175: MXP-08, BMX-22, MTC-08); `plans/BMX-22.md` section 8 (order in either merge order) |
| D2 | The body states the five points of the unit's Scope, each in one bullet: `backend="torch"` uses the PyTorch classes on the MPS device, and the default stays MLX; the torch classes can be imported by name, and importing does not change the default; one backend per process, the mixing error is a `RuntimeError` that says "use a new process", and the Bonsai pack is not affected; `compression` needs an NVIDIA GPU and raises a `ValueError` on a Mac; the LoRA classes import on macOS and default to the best device, and training on MPS is unverified (`units/DAM-10`). | Unit, Scope bullets 1 to 5 |
| D3 | The status sentence says the route is experimental, not run on Apple silicon, and not verified until `units/DAM-09` has a result. Code spans, not links, for `units/DAM-09` and `units/DAM-10` (same reason as `plans/BMX-22.md` R-8). | Unit, Scope bullet 3 and Decisions bullet 4 |
| D4 | Bullet 3 of the limits list ("No compression") becomes a sentence that keeps its first clause and links to the subsection with the anchor `#pytorch-backend-on-macos-experimental`. The other limits items and the intro line 187 are unchanged: they stay true because they say "the MLX backend" and "by default" (`plans/BMX-22.md` D13). | Unit, Scope last sentence and Decisions bullet 2 |
| D5 | Error names and types are the ones the code raises: `RuntimeError` from `ModelPersister.require` (its text contains "new process": "Start a new process to use the {kind} backend."), `ValueError` from `check_compression_supported` (text "needs an NVIDIA GPU with CUDA"). The README says "NVIDIA GPU" and "a `ValueError`", not the full text. | `persist/model_persister.py` lines 51 to 55; `airllm_base.py` lines 58 to 65 (K9, K11) |
| D6 | No Python example in the subsection. The unit's Scope lists claims, not a code block; the device and import claims are read from code and not run, so an example would add an unverified run path. | Unit, Scope; planner choice (OP-5) |
| D7 | The new test file reads `README.md` with regexes and string tests only. It imports no `mlx` and no `airllm`, so it runs on Linux and on macOS CI with the same command as the rest of the suite. | Unit, Acceptance criteria (greps); `.github/workflows/tests-linux.yml` line 37 and `tests-macos.yml` line 44 (K17) |
| D8 | Test first: the test file is written and run red before the README edit, as `plans/MTC-09.md` section 4 does. Expected red: four tests fail, AC3 passes. | `plans/MTC-09.md` section 4, Step 1 |
| D9 | Scope is closed: `README.md` and the new test file. No code, no `docs/`, no `units/` or `modules/` file, no `plans/DECISIONS.md`, and not `test_bonsai_readme_example.py`. | Unit, Files and Out of scope; `units/README.md` lines 161 to 183 |

## 2. Facts checked and assumed

### 2.1 Checked by reading or grep at `38fd948`

Nothing was run. No test, no install, no import, no download.

- **K1** `units/MTC-08-readme-torch-backend.md`, read in full. Front matter: `blocked_by` BMX-22 and MTC-04, MTC-05, MTC-06, MTC-07, MTC-09; `unblocks` DAM-01. Scope (lines 19 to 25), Decisions (lines 31 to 34: "lines 183 to 192 today"), ACs 1 to 4 (lines 37 to 40), Files (line 43: `README.md` only).
- **K2** `modules/mac-torch-compat.md`, read in full. "Cross-cutting decisions" lines 66 to 71: MLX stays the macOS default; one backend per process, checked both ways; torch classes importable by name, default unchanged; nothing verified on a Mac, deferred to DAM-09 and DAM-10. Open points MTC-OP1 to MTC-OP3 (lines 77 to 81).
- **K3** `units/README.md`: command T and the Linux venv (lines 82 to 101); test environment tags (lines 74 to 80: `linux-local` is the tag of this unit); phase `phase:torch-guards` (line 136); wave 9 holds MTC-08 alone (line 156); "Files that more than one unit changes" row `README.md` (line 175: MXP-08, BMX-22, MTC-08); "Traceability" rows F1, F3, F9, F10 (lines 309 to 312).
- **K4** `README.md` at `38fd948` (grep -n and read): `## MacOS` line 185; intro line 187 ("On a Mac, `AutoModel` uses the MLX backend by default, not the PyTorch code that runs on Linux."); `Limits of the MLX backend:` line 212; bullets at lines 214 (MLX runs only Llama, Mistral and the Bonsai pack), 215 (greedy), 216 (`* No compression: the `compression` argument is not supported on the MLX backend.`), 217 (head_dim); line 218 blank; line 219 `### Ternary-Bonsai 2.5 (MLX pack)`; `## Chat Models and Streaming Output` line 267. The section is lines 185 to 266. The `### ` headings inside it: one (line 219). The unit's "lines 183 to 192" is stale (OP-3).
- **K5** `plans/MTC-09.md` and `plans/BMX-22.md`, read in full: section layout, the step-0 to step-6 procedure, the one-test-per-AC table, the "Agreement" and "Open points" sections. `plans/BMX-22.md` section 4 Step 3 and section 8 cover the README order and the shared test pattern.
- **K6** `air_llm/tests/test_bonsai_readme_example.py`, read in full. `_subsection_text` starts at the line that starts with `### Ternary-Bonsai 2.5` and ends at the next line matching `re.match(r"#{1,2} ", line)` (line 18). A `###` line does not match that pattern, so the Bonsai range runs to `## Chat Models and Streaming Output`. A subsection placed before the Bonsai heading is outside the range. The test runs `T` with `cwd` at `air_llm/` and reads `README.md` from `REPO = parents[2]`.
- **K7** `docs/apple-silicon-limitations.md`, rows F1 (line 44), F3 (line 46), F9 (line 52), read. These are the requirement rows. MTC-08 does not change `docs/`; the summary of section 2 (lines 14 to 19) still says the Mac uses only MLX. Out of scope (OP-8).
- **K8** `air_llm/airllm/auto_model.py`, read in full: line 14 `from airllm import AirLLMLlamaMlx` under `if is_on_mac_os`; line 34 `MLX_ARCHITECTURES`; lines 20 to 30 `ARCH_OVERRIDES` (no `LlamaForCausalLM` entry, so a Llama checkpoint reaches the generic `AirLLMBaseModel` with `backend="torch"`); lines 66 to 70 `_refuse_torch_for_bonsai`; line 104 `backend = kwargs.pop("backend", None)`; lines 106 to 107 the check for `None`, `"mlx"`, `"torch"`; lines 110 to 112 the local Bonsai route; line 115 `if is_on_mac_os and backend != "torch":` (the MLX gate); lines 127 to 133 the gate's error, which names `backend="torch"` "(experimental)"; line 134 `return AirLLMLlamaMlx(...)`; lines 146 to 150 the `backend="mlx"` error off macOS; lines 151 to 153 the generic class from `importlib.import_module`.
- **K9** `air_llm/airllm/persist/model_persister.py`, read in full: `_kind_of` lines 12 to 19; `get_model_persister` lines 37 to 41; `require` lines 43 to 56 (unknown kind: `ValueError`, lines 45 and 46; no persister yet: create one, line 48; kinds differ: `RuntimeError`, lines 49 to 55). The message at lines 51 to 55: "This process already uses the {active} persister, and one process can use one backend only, so the {kind} persister cannot be used here. Start a new process to use the {kind} backend." The words "new process" are in it.
- **K10** Persister calls (grep `require(`): `air_llm/airllm/airllm_base.py:163` `ModelPersister.require("safetensors")`; `air_llm/airllm/airllm_llama_mlx.py:356` `ModelPersister.require("mlx")`. `grep -i persist air_llm/airllm/bonsai_mlx/` prints nothing: the Bonsai class uses no persister, so the README's "not affected" is true.
- **K11** Compression. `air_llm/airllm/airllm_base.py` lines 58 to 65, `check_compression_supported(compression, cuda_available)`: returns when `compression is None` or CUDA is available; otherwise `raise ValueError(f"compression={compression!r} needs an NVIDIA GPU with CUDA. It is not available on macOS (MPS) or on CPU. Pass compression=None ...")`. Called at line 148, before the bitsandbytes `ImportError` (lines 150 to 152), before `require("safetensors")` (163) and before the split (165). The MLX class raises `ValueError` at `airllm_llama_mlx.py` lines 335 to 337 ("AirLLMLlamaMlx does not support compression: the split needs CUDA (.cuda())."). So on a Mac, with a PyTorch model or with the MLX class, `compression` gives a `ValueError`.
- **K12** Device. `air_llm/airllm/utils.py` lines 88 to 101 `default_device()`: `"cuda:0"` if CUDA is available (line 98), else `"mps"` if `torch.backends.mps` is available (lines 99 to 100), else `"cpu"` (line 101). `airllm_base.py` lines 173 to 174: `self.running_device = device if device is not None else default_device()`, then `self.device = torch.device(self.running_device)`. No `cuda:0` default remains in `air_llm/airllm/*.py` except the function itself and its docstring.
- **K13** LoRA. `air_llm/airllm/airllm_lora.py`: `class AirLLMLoRA(AirLLMQwen3_5)` line 79; `__init__` has `device=None` at line 93 and passes `device=device` to `super().__init__` (line 112); `class AirLLMLoRAQwen4Exp` at line 381 has `device=None` at line 400 and passes it on (line 420). `air_llm/airllm/airllm_qwen3_5.py` line 4 `class AirLLMQwen3_5(AirLLMBaseModel)` and it defines no `__init__` (grep), so the device default is the base class's `default_device()` (K12). The LoRA classes therefore default to CUDA, then MPS, then CPU, as the README will say.
- **K14** Exports. `air_llm/airllm/__init__.py`: `check_macos_arch(...)` first; `export_torch_classes(globals(), __name__)` is called in both the darwin branch and the other branch. `air_llm/airllm/_exports.py`: `export_torch_classes` sets `AirLLMBaseModel`, `AutoModel`, `split_and_save_layers`, `NotEnoughSpaceException` directly, and imports `AirLLMLoRA` and `AirLLMLoRAQwen4Exp` (from `.airllm_lora`) in a loop with `try/except` that only warns. So `from airllm import AirLLMBaseModel` and `from airllm import AirLLMLoRA` work on a Mac when the imports succeed; a failing import would only warn. Not run on macOS (DAM-10 step 1).
- **K15** Blockers and status (grep `^status:` over `plans/*.md`): `plans/BMX-22.md` done (based on `f5a5334`); `plans/MTC-04.md`, `MTC-05.md`, `MTC-06.md`, `MTC-07.md`, `MTC-09.md` all done. `plans/MTC-08.md` did not exist before this write. `units/MTC-08` `blocked_by` is therefore satisfied.
- **K16** `units/DAM-09-torch-mps-route.md` (front matter `blocked_by` DAM-01, MTC-05, MTC-09; Scope steps 2 and 4 at lines 21 and 23; Acceptance lines 39 and 40: "raises the `RuntimeError` of MTC-01" and "(MTC-09)"). `units/DAM-10-mac-torch-exports-lora-example.md` (front matter `blocked_by` DAM-01, MTC-02, MTC-04, MTC-06, MTC-07; Scope step 2 at line 21: `backend="torch", compression="4bit"`, record the error (F3); step 4 at line 23: LoRA device; Acceptance lines 35 and 37: `ValueError` of MTC-04, device recorded). Read to check agreement (section 6).
- **K17** CI: `.github/workflows/tests-linux.yml` line 37 and `tests-macos.yml` line 44 both run `cd air_llm && python -m pytest tests -q -p no:cacheprovider`. The new file is collected by both.
- **K18** Git: `HEAD` is `38fd948`; `git status --short` prints nothing; `git log -- README.md` latest is `cbe4861` ("docs(BMX-22): add Ternary-Bonsai subsection to the MacOS README"). `air_llm/tests/__init__.py` and `air_llm/__init__.py` exist (pytest imports the tests as a package).
- **K19** `air_llm/setup.py` lines 32 and 34 declare `torch>=2.4` and `accelerate>=1.0`. The README line 191 says `pip install airllm` installs `torch`. The subsection relies on torch being installed; this is consistent.
- **K20** `plans/DECISIONS.md`: `grep -n -E "MTC-08|MTC-OP1"` gives line 49 (MTC-OP1: one persister per process, checked in both directions) and lines 112 and 113 (the `BMX-22 BLOCKED` entry and its correction). There is no MTC-08 decision entry. Lines 112 and 113 are stale (OP-9).
- **K21** Mac-only facts are **not** run. The claims that the MLX default holds on darwin, that the torch route runs on MPS, that the classes import on darwin, and that the LoRA device is MPS, are read from K8 to K14 and K12. They are CHECKED by reading and not verified on a Mac; DAM-09 and DAM-10 are the checks. No step of this unit needs the Mac host.

### 2.2 Assumed (not run)

- **S1** GitHub's heading anchor rule (lower case, punctuation removed, spaces to hyphens) gives `#pytorch-backend-on-macos-experimental` for the heading in D1. The rule is recalled, not tested on GitHub. The README already uses anchors (`[Configurations](#configurations)` at line 193), so the pattern is established. The test computes the slug with the same rule, so the test confirms the link text, not GitHub's rendering (OP-4).
- **S2** `AutoModel.from_pretrained(repo, backend="torch")` on macOS for a Llama checkpoint reaches `AirLLMBaseModel` on the MPS device. The path is K8 (line 115 skipped, line 136 onward generic) and K12 (device); it is not run. The README says "experimental" and "not verified" for this reason.
- **S3** The torch classes import without error on darwin. `export_torch_classes` swallows import errors (K14), so a failure would not show as an ImportError. Not run (DAM-10 step 1).
- **S4** The mixing error in both directions is reached in a real process: MTC-09 plan R-1 ran the check on Linux with the split patched, not on macOS.

### 2.3 Stale statements in the unit and the decision log

- **Unit Decisions bullet 1** ("the section is `README.md` lines 183 to 192 today"): stale. At `38fd948` the MacOS section is lines 185 to 266 (K4). Predates BMX-22.
- **Unit Scope**: no line numbers. The unit's Why says MXP-08 and BMX-22 are the writers of the section; correct.
- **`plans/DECISIONS.md` lines 112 and 113**: the `BMX-22 BLOCKED` entry is superseded. BMX-22 is `status: done` (K15) and its subsection is in `README.md` at line 219 (commit `cbe4861`). The entry is not a blocker any more (OP-9).

## 3. Files to change

1. `README.md` (edit, two changes, in this order):
   - (a) bullet 3 of the limits list (line 216), section 4.1 text;
   - (b) the new subsection between bullet 4 (line 217) and the Bonsai heading (line 219), section 4.2 text.
2. `air_llm/tests/test_macos_torch_readme_section.py` (new, five test functions, section 5). **Not in the unit's Files list (OP-1).**
3. `plans/MTC-08.md` (this plan). The orchestrator commits it.

Not changed: every other file. In particular `air_llm/airllm/*`, `air_llm/tests/test_bonsai_readme_example.py`, `docs/*`, `units/*`, `modules/*`, `plans/DECISIONS.md` and every other plan.

## 4. Procedure

Run from the repository root, on branch `feat/bonsai-mlx`. Locate every edit by text, not by line number: the numbers are for `38fd948`. `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"` and `T` as in `units/README.md` lines 95 to 101: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>`. Do not install anything.

**Step 0. Preconditions.** Stop and report if one fails.
- `git status --short` prints nothing except `?? plans/MTC-08.md` (this plan, until the orchestrator commits it).
- `grep -c "^### PyTorch backend on macOS" README.md` prints `0`.
- `test ! -e air_llm/tests/test_macos_torch_readme_section.py` succeeds.
- `grep -cF '* No compression: the `compression` argument is not supported on the MLX backend.' README.md` prints `1`.
- `grep -c "^### Ternary-Bonsai 2.5 (MLX pack)$" README.md` prints `1`.
- `T tests/test_bonsai_readme_example.py` passes; record the count.
- Baseline: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_automodel.py --deselect tests/test_compression.py`; record the passed count (the planner did not run it, OP-7).

**Step 1. Tests first (red).** Write `air_llm/tests/test_macos_torch_readme_section.py` as in section 5. Run `T tests/test_macos_torch_readme_section.py` before any README edit. Expected: `test_ac1_heading_once_in_macos_section` fails (count 0); `test_ac2_subsection_wording` fails (no heading, `StopIteration`); `test_subsection_between_limits_and_bonsai` fails (no heading); `test_no_compression_item_points_to_subsection` fails (no link); `test_ac3_bonsai_heading_still_once` passes (count 1). Record the observed result.

**Step 2. Insert the subsection (edit `README.md`).**
- Old string (two lines and a blank line):
  `* Mistral checkpoints whose `config.json` sets a `head_dim` that differs from `hidden_size / num_attention_heads` (for example Mistral-Nemo) are not supported.` + a blank line + `### Ternary-Bonsai 2.5 (MLX pack)`
- New string: the same bullet, a blank line, the subsection of section 4.2, a blank line, `### Ternary-Bonsai 2.5 (MLX pack)`.

**Step 3. Reword bullet 3 (edit `README.md`).**
- Old: `* No compression: the `compression` argument is not supported on the MLX backend.`
- New: the text of section 4.1.

**Step 4. Green.** `T tests/test_macos_torch_readme_section.py` gives 5 passed. `T tests/test_bonsai_readme_example.py` passes (AC3, the unit's second half). Then:
- `grep -n "^### PyTorch backend on macOS\|^### Ternary-Bonsai 2.5" README.md` shows the PyTorch heading at a smaller line number than the Bonsai heading; the Bonsai heading still appears once.

**Step 5. Regression.** The Step 0 baseline command gives 0 failed; passed = Step 0 count + 5.

**Step 6. Tree (AC4, replaces `git diff --stat`, OP-2).** `git status --short -- README.md air_llm/tests` lists exactly:
```
 M README.md
?? air_llm/tests/test_macos_torch_readme_section.py
```
No `__pycache__` and no `.pytest_cache` appear (`PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`). Do not commit, do not push.

### 4.1 Bullet 3 of the limits list (exact new text)

```markdown
* No compression: the `compression` argument is not supported on the MLX backend. On the PyTorch backend it needs an NVIDIA GPU; see [PyTorch backend on macOS (experimental)](#pytorch-backend-on-macos-experimental).
```

### 4.2 The subsection (exact new text)

```markdown
### PyTorch backend on macOS (experimental)

On a Mac, `AutoModel` can also use the PyTorch classes on the MPS device, instead of MLX. This route is experimental. It has not been run on Apple silicon, so it is not verified until `units/DAM-09` has a result.

* `AutoModel.from_pretrained(repo, backend="torch")` uses the PyTorch classes on the MPS device. The default of `AutoModel` on a Mac stays MLX, so the keyword is needed for this route.
* The PyTorch classes can also be imported by name on a Mac, for example `from airllm import AirLLMBaseModel`. Importing them does not change the default.
* One process can use one backend. Creating a PyTorch model after an MLX Llama model, or an MLX Llama model after a PyTorch model, raises a `RuntimeError` that says so: use a new process for the other backend. The Bonsai pack is not affected.
* `compression` needs an NVIDIA GPU. On a Mac it raises a `ValueError`, so load the model without `compression`.
* The LoRA classes can be imported on macOS. They default to the best available device: CUDA, then MPS, then CPU. Training on MPS is not verified; see `units/DAM-10`.
```

Facts behind each sentence (for the reviewer): sentence 1 and bullet 1 are S2 and K8 line 115, K12; "the default stays MLX" is K8 line 115 (gate on macOS unless `backend="torch"`); bullet 2 is K14 and S3; bullet 3 is K9 (`RuntimeError`, "new process") and K10 (the two `require` calls; Bonsai has none); bullet 4 is K11 (`ValueError`); bullet 5 is K12 and K13 (device default; LoRA `device=None`) and DAM-10.

## 5. One test for each acceptance criterion

All tests are in `air_llm/tests/test_macos_torch_readme_section.py` (new). Expected values are those after Steps 2 and 3.

```python
"""MTC-08: the PyTorch backend subsection of README.md, checked with the grep-style checks of the unit."""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
README = REPO / "README.md"
SUBSECTION = "### PyTorch backend on macOS"
BONSAI = "### Ternary-Bonsai 2.5"


def _lines():
    return README.read_text(encoding="utf-8").splitlines()


def _macos_section(lines):
    # sed -n '/^## MacOS/,/^## /p'
    start = next(i for i, line in enumerate(lines) if re.match(r"^## MacOS", line))
    end = next((i for i in range(start + 1, len(lines)) if re.match(r"^## ", lines[i])), len(lines))
    return lines[start:end]


def _subsection(lines):
    # sed -n '/^### PyTorch backend on macOS/,/^##/p': the end line is included, as sed includes it
    start = next(i for i, line in enumerate(lines) if line.startswith(SUBSECTION))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("##"))
    return lines[start:end + 1]


def _slug(heading):
    # GitHub's anchor rule (ASSUMED, see S1): lower case, punctuation removed, spaces to hyphens
    text = re.sub(r"[^\w\- ]", "", heading.lstrip("#").strip().lower())
    return text.replace(" ", "-")


def test_ac1_heading_once_in_macos_section():
    assert sum(SUBSECTION in line for line in _macos_section(_lines())) == 1


def test_ac2_subsection_wording():
    body = "\n".join(_subsection(_lines()))
    assert body.count('backend="torch"') >= 1
    for word in ("experimental", "compression", "new process"):
        assert re.search(word, body, re.IGNORECASE), word
    assert "units/DAM-09" in body


def test_ac3_bonsai_heading_still_once():
    assert sum(BONSAI in line for line in _lines()) == 1


def test_subsection_between_limits_and_bonsai():
    lines = _lines()
    limits = lines.index("Limits of the MLX backend:")
    pytorch = next(i for i, line in enumerate(lines) if line.startswith(SUBSECTION))
    bonsai = next(i for i, line in enumerate(lines) if line.startswith(BONSAI))
    assert limits < pytorch < bonsai
    assert lines[pytorch - 1] == "" and lines[pytorch - 2].startswith("* ")


def test_no_compression_item_points_to_subsection():
    lines = _lines()
    items = [line for line in lines if line.startswith("* No compression")]
    assert len(items) == 1
    heading = next(line for line in lines if line.startswith(SUBSECTION))
    assert f"(#{_slug(heading)})" in items[0]
```

| AC | Tag | Unit's check | Test | Before Step 2 | After Step 2 |
|---|---|---|---|---|---|
| AC1 | `linux-local` | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -c "### PyTorch backend on macOS"` prints `1` | `test_ac1_heading_once_in_macos_section` | fails (0) | passes |
| AC2 | `linux-local` | the same `sed` with `/^### PyTorch backend on macOS/,/^##/p`: `grep -c 'backend="torch"'` at least 1; `grep -ci "experimental"`, `grep -c "compression"`, `grep -ci "new process"` each at least 1 | `test_ac2_subsection_wording` (plus `units/DAM-09` in the body, D3) | fails (no heading) | passes |
| AC3 | `linux-local` | `grep -c "### Ternary-Bonsai 2.5" README.md` prints `1`; `T tests/test_bonsai_readme_example.py` passes | `test_ac3_bonsai_heading_still_once` (the grep); the `T` run is Step 4 | passes | passes |
| AC4 | `linux-local` | `git diff --stat` shows only `README.md` | none; Step 6 uses `git status --short` (OP-2) | n/a | n/a |

Guards, not in the unit's ACs, each covering a Scope point:
- `test_subsection_between_limits_and_bonsai`: the subsection follows the limits list and precedes the Bonsai heading (Scope bullet 1; D1).
- `test_no_compression_item_points_to_subsection`: bullet 3 links to the subsection by its anchor (Scope last sentence; D4).

## 6. Agreement with other units

- **BMX-22 (done).** Its extraction (K6) stops at `#` or `##` lines, so the new `###` subsection, placed before the Bonsai heading, is outside it. `T tests/test_bonsai_readme_example.py` is unchanged (AC3). BMX-22's bullet 1 wording "which is the default on a Mac" stays (D4).
- **MXP-08 (done).** Its intro line 187 ("uses the MLX backend by default, not the PyTorch code that runs on Linux") stays true because the default is unchanged (K8 line 115). Not edited (OP-6).
- **MTC-09 (done).** Its `RuntimeError` text (K9, lines 51 to 55) says "new process", and the README's bullet 3 says "use a new process". MTC-09's tests cover both orders, and the README describes both. Consistent.
- **MTC-03, MTC-04, MTC-05, MTC-06, MTC-07 (done).** The README claims rest on: `backend` keyword (K8); `ValueError` for compression (K11); LoRA `device=None` and the best-device default (K13, K12). MTC-07 (the example script) is not mentioned in the README and makes no claim here.
- **DAM-09 (deferred, blocked by DAM-01, MTC-05, MTC-09).** Its step 4 (K16) expects a `RuntimeError` in both orders, which is the README's bullet 3. Its step 2 uses the Qwen2.5 checkpoint and `model.device`; the README names neither. The pointer `units/DAM-09` (D3) does not depend on the `## Result` section existing.
- **DAM-10 (deferred, blocked by DAM-01, MTC-02, MTC-04, MTC-06, MTC-07).** Its step 2 (K16) records the error of `backend="torch", compression="4bit"`, which the README calls a `ValueError` (K11). Its step 4 records the LoRA device, which the README calls "the best available device" (K12, K13). If DAM-10 finds a different type or device, bullets 4 and 5 of section 4.2 must change; that is a DAM result, not a code change.
- **Bonsai (BMX-17 and BMX-18, done).** No persister (K10). The "not affected" sentence of bullet 3 is true.
- **`units/README.md` (row `README.md`, line 175).** "MXP-08, then BMX-22, then MTC-08" matches the blockers. Its description of this unit ("adds a second subsection ... and changes one item of the limits list") matches D1 and D4.
- **DAM-01** is unblocked by this unit (unit front matter). No check of DAM-01 is in the README.

## 7. Open points

- **OP-1 The new test file is outside the Files list.** The unit lists `README.md` only. The planner proposes `air_llm/tests/test_macos_torch_readme_section.py` under the parent's standing order that a README unit commits its checks. The reviser decides: keep the file (the orchestrator then adds it to the unit's Files list) or drop it and keep only the greps of section 5 in the procedure. The planner did not edit the unit.
- **OP-2 AC4 `git diff --stat` misses untracked files.** With the new file untracked, `git diff --stat` still prints only ` README.md`, so the unit's AC4 is literally true and proves nothing about the new file. Step 6 uses `git status --short -- README.md air_llm/tests` instead. If OP-1 is rejected, the unit's AC4 stands as written.
- **OP-3 Stale line numbers in the unit.** "lines 183 to 192" (Decisions bullet 1) is the pre-BMX-22 range. Current: lines 185 to 266 for the section, 212 to 217 for the limits list, 219 for the Bonsai heading. The orchestrator may correct the unit.
- **OP-4 The anchor link rests on S1.** If the reviser prefers no link, bullet 3 can say "see the PyTorch backend subsection below" instead, and the link guard in section 5 is removed.
- **OP-5 No Python example.** D6: the unit names claims, not an example. An example with `backend="torch"` is useful to a reader but would add a run path nobody has run. Not added.
- **OP-6 Intro line 187 and bullets 1, 2 and 4 are unchanged.** They are true (D4). The unit says so, and so does `plans/BMX-22.md` D13.
- **OP-7 Baseline unknown.** The planner did not run the whole suite. Step 0 records it; Step 5 expects exactly +5 passed and no failure.
- **OP-8 `docs/apple-silicon-limitations.md` is not updated.** Rows F1, F3 and F9 describe the state before this route. The unit does not ask for a docs change; the orchestrator may annotate them.
- **OP-9 `plans/DECISIONS.md` lines 112 and 113 are stale.** The BMX-22 `BLOCKED` entry predates commit `cbe4861` and `plans/BMX-22.md` `status: done`. Not changed by this plan.

## Review parts

One part.

**Part 1 (MTC-08).** Steps 0 to 6 (section 4): the red run of Step 1 with the observed results, the two README edits of Steps 2 and 3 with the exact texts of sections 4.1 and 4.2, the green run of Step 4, the regression of Step 5, the tree of Step 6. The reviewer checks: the subsection is placed between bullet 4 and the Bonsai heading; bullet 3 is the exact text of 4.1; every fact in 4.2 is backed by K8 to K13; the new test file is the code of section 5 with its five tests; the AC table matches the unit's ACs with the two changes of OP-1 and OP-2; the tree after Step 6 lists exactly the two files.
