---
id: MTC-08
title: "README: the experimental PyTorch backend on macOS"
unit: units/MTC-08-readme-torch-backend.md
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
based_on: 5b3aee6
status: done
---

# MTC-08 — Plan: README the experimental PyTorch backend on macOS

This plan implements `units/MTC-08-readme-torch-backend.md`. It changes one file, `README.md`, the only entry of the unit's Files list: one subsection is inserted between the limits list and the Bonsai subsection, and the "No compression" item of the limits list gets one more sentence that links to it. No test file is added: the checks are the unit's shell acceptance commands, run exactly as written, and `T tests/test_bonsai_readme_example.py` (decision of the orchestrator on the draft's OP-1; section 7). No code, no install, no download, no Mac run: every check is `linux-local`.

The plan was revised on `5b3aee6` (clean tree). All six blockers are `status: done` (K15).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The heading is exactly `### PyTorch backend on macOS (experimental)`. It goes after the last bullet of the limits list (the `head_dim` bullet) and its blank line, and before `### Ternary-Bonsai 2.5 (MLX pack)`. Its body has no line that starts with `#`, so the AC2 range `/^### PyTorch backend on macOS/,/^##/p` ends at the Bonsai heading. | Unit, Scope; `units/README.md` row `README.md` (MXP-08, then BMX-22, then MTC-08) |
| D2 | The body states the five Scope points: `backend="torch"` and the MLX default; import by name; one backend per process with a `RuntimeError` and "new process", Bonsai not affected; `compression` needs an NVIDIA GPU and raises a `ValueError` on a Mac; LoRA import, best-device default, training on MPS unverified (`units/DAM-10`). | Unit, Scope bullets 1 to 5 |
| D3 | Status sentence: experimental, not verified on Apple silicon until `units/DAM-09` has a result. Code spans, not links, for `units/DAM-09` and `units/DAM-10`, as the Bonsai status line already does for `units/DAM-02`. | Unit, Scope bullet 3, Decisions bullet 4 |
| D4 | The "No compression" item keeps its text and gets one more sentence with the link `#pytorch-backend-on-macos-experimental`. The intro line ("uses the MLX backend by default") and the other limits items are unchanged: they stay true. | Unit, Scope last sentence, Decisions bullet 2 |
| D5 | Error types are the ones the code raises (K9, K11). The README names the type and the cause, not the full message. | K9, K11 |
| D6 | No Python example in the subsection: the unit lists claims, and an example would add a run path nobody has run. | Unit, Scope |
| D7 | Scope is closed: `README.md` only. No test file, no code, no `docs/`, `units/`, `modules/` or `plans/DECISIONS.md` change. | Unit, Files and Out of scope; orchestrator decision on OP-1 |

## 2. Facts checked and assumed

### 2.1 Checked by reading, grep or a run at `5b3aee6`

- **K1** The unit, read in full. `blocked_by` BMX-22, MTC-04, MTC-05, MTC-06, MTC-07, MTC-09; `unblocks` DAM-01; four ACs; Files `README.md` only.
- **K2** `modules/mac-torch-compat.md` "Cross-cutting decisions": MLX stays the macOS default; one backend per process, checked both ways, `RuntimeError`; torch and LoRA classes importable by name, default unchanged; the Bonsai class uses no persister and is not affected; nothing verified on a Mac (DAM-09, DAM-10).
- **K3** `units/README.md`: command T (`cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>`), `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`; tag `linux-local`; row `README.md` of the shared-file table: "MTC-08 adds a second subsection before it and changes one item of the limits list". Test runs in this container go through `flock -w 1800 $HOME/.airllm-test.lock` (from the orchestrator's limits, not from `units/README.md`).
- **K4** `README.md`: `## MacOS` line 185; intro line 187; `Limits of the MLX backend:` line 212; bullets 214 to 217, bullet 216 is `` * No compression: the `compression` argument is not supported on the MLX backend. ``; line 218 blank; line 219 `### Ternary-Bonsai 2.5 (MLX pack)`; line 267 `## Chat Models and Streaming Output`.
- **K5** `air_llm/tests/test_bonsai_readme_example.py`: its subsection starts at the line that starts with `### Ternary-Bonsai 2.5` and ends at the next line matching `#{1,2} `. A subsection placed before the Bonsai heading is outside that range. It is the only test under `air_llm/tests/` (outside notebooks) that reads `README.md`; no test greps the limits list (`grep -rn "No compression\|Limits of the MLX" air_llm/tests .github` prints nothing). Run at `5b3aee6` with `flock` and T: `2 passed`.
- **K6** Simulation: the two edits of section 4 applied to a copy of `README.md` in `/tmp` (not in the repo) give the AC outputs of section 5 and `git diff --no-index --stat` `1 file changed, 10 insertions(+), 1 deletion(-)`.
- **K8** `air_llm/airllm/auto_model.py`: line 104 `backend = kwargs.pop("backend", None)`; lines 106 and 107 accept `None`, `"mlx"`, `"torch"`; line 115 `if is_on_mac_os and backend != "torch":` is the MLX gate (so the Mac default is MLX and `backend="torch"` skips it); lines 151 to 153 the torch class; lines 66 to 70 and 110 to 112: a Bonsai pack with `backend="torch"` raises `ValueError` (it runs only on MLX).
- **K9** `air_llm/airllm/persist/model_persister.py` lines 43 to 56, `require`: a different active kind raises `RuntimeError` "This process already uses the {active} persister, and one process can use one backend only, so the {kind} persister cannot be used here. Start a new process to use the {kind} backend."
- **K10** `require` callers: `airllm_base.py` (`require("safetensors")`, MTC-03) and `airllm_llama_mlx.py` line 356 (`require("mlx")`, MTC-09). `grep -rni persist air_llm/airllm/bonsai_mlx/` prints nothing: the Bonsai class is not affected.
- **K11** `air_llm/airllm/airllm_base.py` lines 58 to 65 `check_compression_supported`: without CUDA, `ValueError` "compression=... needs an NVIDIA GPU with CUDA. It is not available on macOS (MPS) or on CPU. ...", called in `__init__` before the bitsandbytes check and before `require`. `airllm_llama_mlx.py` lines 336 to 338: the MLX class raises `ValueError` for any `compression`. So `compression` on a Mac gives a `ValueError` on both backends.
- **K12** `air_llm/airllm/utils.py` lines 88 to 101 `default_device()`: `"cuda:0"`, else `"mps"` when available, else `"cpu"`. `airllm_base.py`: `self.running_device = device if device is not None else default_device()`.
- **K13** `air_llm/airllm/airllm_lora.py`: `AirLLMLoRA(AirLLMQwen3_5)` and `AirLLMLoRAQwen4Exp(AirLLMQwen4Exp)` take `device=None` and pass it to `super().__init__`; `AirLLMQwen3_5` defines no `__init__`. So without a `device` argument the LoRA classes use CUDA, then MPS, then CPU.
- **K14** `air_llm/airllm/__init__.py` calls `export_torch_classes(globals(), __name__)` in the darwin branch and the other branch; `_exports.py` sets `AirLLMBaseModel` and `AutoModel` directly and imports `AirLLMLoRA` and `AirLLMLoRAQwen4Exp` in a loop that only warns on failure.
- **K15** `plans/BMX-22.md`, `MTC-04.md`, `MTC-05.md`, `MTC-06.md`, `MTC-07.md`, `MTC-09.md` are `status: done`.
- **K16** `units/DAM-09-torch-mps-route.md` (step 2 `backend="torch"`, `model.device` `mps`; step 4 both orders raise the `RuntimeError`; "this unit changes no code and no README text") and `units/DAM-10-mac-torch-exports-lora-example.md` (step 1 imports `AirLLMBaseModel`, `AirLLMLoRA`, `AirLLMLoRAQwen4Exp`; step 2 `compression="4bit"` raises the `ValueError` of MTC-04; step 4 LoRA without `device`, record `model.device`). Read for section 6.

### 2.2 Assumed (not run)

- **S1** GitHub's anchor rule gives `#pytorch-backend-on-macos-experimental` (lower case, punctuation dropped, spaces to hyphens). The README already uses `#configurations`.
- **S2** On a Mac, `backend="torch"` runs on MPS, the classes import without warning, and the LoRA default device is `mps`. Read from K8, K12 to K14, not run on a Mac; DAM-09 and DAM-10 are the checks. Hence "experimental" and "not verified" in the text.

### 2.3 Stale statements (not changed by this plan)

- Unit Decisions bullet 1 ("lines 183 to 192 today") predates BMX-22; the section is lines 185 to 266 (K4).
- `plans/DECISIONS.md` lines 112 and 113 (BMX-22 BLOCKED and its correction) are superseded by lines 129 and 130 (BMX-22 reopened and approved).

## 3. Files to change

1. `README.md`: (a) the "No compression" item, text of section 4.1; (b) the new subsection, text of section 4.2.

Not changed: every other file, in particular `air_llm/tests/*` (no new test file), `air_llm/airllm/*`, `docs/*`, `units/*`, `modules/*`, `plans/DECISIONS.md`. The implementer does not commit; the orchestrator commits `README.md` on `unit/MTC-08`.

## 4. Procedure

Run from the repository root on `unit/MTC-08`, branched from `feat/bonsai-mlx` after the revised plan is committed. Locate edits by text, not line number. Run every T through the lock: from `air_llm/`, `flock -w 1800 $HOME/.airllm-test.lock env PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>`. Install nothing.

**Step 0. Preconditions.** Stop and report if one fails.
- `git status --short` prints nothing.
- `grep -c "^### PyTorch backend on macOS" README.md` prints `0`.
- `` grep -cF '* No compression: the `compression` argument is not supported on the MLX backend.' README.md `` prints `1`.
- `grep -c "### Ternary-Bonsai 2.5" README.md` prints `1`.
- `T tests/test_bonsai_readme_example.py` prints `2 passed`.

**Step 1. Insert the subsection.** Replace the Bonsai heading line `### Ternary-Bonsai 2.5 (MLX pack)` (exactly one occurrence) with the text of section 4.2, a blank line, and the same heading line. The blank line after the `head_dim` bullet stays, so the order is: `head_dim` bullet, blank, new heading, ..., last LoRA bullet, blank, Bonsai heading.

**Step 2. Extend the "No compression" item.** Replace the whole line with the text of section 4.1.

**Step 3. Checks.** Run the commands of section 5 (AC1 to AC3 and the pre-commit AC4 commands) and record each output. Two guards, not ACs:
- `grep -n "^Limits of the MLX backend:\|^### PyTorch backend on macOS\|^### Ternary-Bonsai 2.5" README.md` prints three lines in that order (212, 219, 228 when nothing else moved).
- `grep -c "(#pytorch-backend-on-macos-experimental)" README.md` prints `1`.

### 4.1 The "No compression" item (exact new line)

```markdown
* No compression: the `compression` argument is not supported on the MLX backend. For the PyTorch backend, see [PyTorch backend on macOS (experimental)](#pytorch-backend-on-macos-experimental).
```

### 4.2 The subsection (exact new text, 8 lines)

```markdown
### PyTorch backend on macOS (experimental)

`AutoModel.from_pretrained(repo, backend="torch")` uses the PyTorch classes on the MPS device instead of MLX. The default of `AutoModel` on a Mac stays MLX. This route is experimental: it is not verified on Apple silicon until `units/DAM-09` has a result.

* The PyTorch classes can also be imported by name on a Mac, for example `from airllm import AirLLMBaseModel`. Importing them does not change the default.
* One process can use one backend. Creating a PyTorch model after an MLX Llama model, or an MLX Llama model after a PyTorch model, raises a `RuntimeError`; start a new process for the other backend. The Ternary-Bonsai pack is not affected by this check.
* `compression` needs an NVIDIA GPU with CUDA. On a Mac it raises a `ValueError`; load the model without `compression`.
* The LoRA classes (`AirLLMLoRA`, `AirLLMLoRAQwen4Exp`) can be imported on macOS. Without a `device` argument they use CUDA if available, then MPS, then CPU. Training on MPS is not verified until `units/DAM-10` has a result.
```

Source of each sentence: paragraph, K8 (keyword, gate at line 115), K12 (device), D3/S2 (status); bullet 1, K14; bullet 2, K9, K10 (`RuntimeError`, "new process", Bonsai has no persister); bullet 3, K11 (both backends raise `ValueError`); bullet 4, K12, K13, DAM-10.

## 5. One test for each acceptance criterion

Each test is the unit's command, run exactly as written from the repository root after Steps 1 and 2 (outputs from K6, K5).

| AC | Tag | Command | Expected output after Steps 1 and 2 | Before |
|---|---|---|---|---|
| AC1 | `linux-local` | `sed -n '/^## MacOS/,/^## /p' README.md \| grep -c "### PyTorch backend on macOS"` | `1` | `0` |
| AC2 | `linux-local` | `sed -n '/^### PyTorch backend on macOS/,/^##/p' README.md` piped to `grep -c 'backend="torch"'`, `grep -ci "experimental"`, `grep -c "compression"`, `grep -ci "new process"` (four runs) | `1`, `2`, `1`, `1` (each at least `1`) | each `0` |
| AC3 | `linux-local` | `grep -c "### Ternary-Bonsai 2.5" README.md`; then from `air_llm/`, T `tests/test_bonsai_readme_example.py` through `flock` (section 4) | `1`; `2 passed` | `1`; `2 passed` |
| AC4 | `linux-local` | Before the commit: `git diff --stat` and `git status --short`. After the orchestrator's commit on `unit/MTC-08`: `git diff --stat feat/bonsai-mlx...unit/MTC-08 -- . ':(exclude)plans/'` | Before the commit, `git diff --stat` prints ` README.md \| 11 ++++++++++-` and ` 1 file changed, 10 insertions(+), 1 deletion(-)`, and `git status --short` prints only ` M README.md` (it also shows untracked files, which `git diff --stat` misses). After the commit, the three-dot command prints the same two lines. | n/a |

## 6. Agreement with other units

- **BMX-22 (done).** The new `###` subsection is before the Bonsai heading, outside the range of `test_bonsai_readme_example.py` (K5). Bonsai text unchanged; AC3 holds.
- **MXP-08 (done).** The intro line and limits bullets 1, 2, 4 stay true ("by default", "the MLX backend"); not edited.
- **MTC-03, MTC-09 (done).** Bullet 2 matches their `RuntimeError` in both orders and its "Start a new process" text (K9, K10).
- **MTC-04, MTC-05, MTC-06 (done).** `ValueError` for compression (K11), the `backend` keyword (K8), LoRA `device=None` (K13). MTC-07 (example script) is not mentioned and needs no claim.
- **DAM-09 (deferred).** Step 2 checks `backend="torch"` gives a torch class with `model.device` `mps`, which is the paragraph's claim; step 4 checks the `RuntimeError` in both orders, bullet 2. DAM-09 changes no README text; if it fails, a new MTC unit changes the text. The pointer `units/DAM-09` does not need its `## Result` to exist.
- **DAM-10 (deferred).** Step 1 checks the import by name (bullet 1, bullet 4), step 2 the `ValueError` of `compression="4bit"` (bullet 3), step 4 the LoRA device without a `device` argument (bullet 4). The README text agrees with each expected result.
- **DAM-01** is unblocked by this unit; nothing in the README depends on it.

## 7. Open points and settled points

- **OP-1 (settled by the orchestrator).** No new test file: the Files list is `README.md` only and AC4 requires only `README.md`. The checks are the unit's shell commands with their stated outputs (section 5). This unit is documentation-only by its definition; the "code commit before a child ends" note of `plans/DECISIONS.md` line 131 does not add a file to the unit.
- **OP-2 (settled).** AC4 is checked with `git diff --stat` and `git status --short` before the commit and with `git diff --stat feat/bonsai-mlx...unit/MTC-08 -- . ':(exclude)plans/'` after it (section 5).
- **OP-3 (for the orchestrator).** Stale line numbers in the unit's Decisions bullet 1 and stale `plans/DECISIONS.md` lines 112 and 113 (section 2.3). Not changed here.
- **OP-4 (for the orchestrator).** `docs/apple-silicon-limitations.md` rows F1, F3, F9 still describe the state before the torch route. The unit asks for no docs change.

## Review parts

The plan is small: one part.

**Part 1 — README subsection and limits item.** Steps 0, 1, 2 and 3 (section 4), the exact texts of sections 4.1 and 4.2, and the four AC tests of section 5 with the two guards of Step 3. The reviewer checks: `README.md` is the only changed file; the subsection is between the `head_dim` bullet and the Bonsai heading; both texts are exactly those of 4.1 and 4.2; each sentence is backed by the facts named under 4.2; the recorded outputs equal the expected column of section 5 (AC1 `1`; AC2 `1`, `2`, `1`, `1`; AC3 `1` and `2 passed`; AC4 the two `--stat` lines and ` M README.md` only).

## Review result

Sonnet Part 1: APPROVED (patch id aa38348e35113f1912fb074f2ad28d60add44039). Checks at code SHA d42b7a3: AC1 prints 1; AC2 prints 1, 2, 1, 1; AC3 prints 1 and test_bonsai_readme_example.py 2 passed; AC4 diff --stat lists README.md only. Whole suite (deselect test_automodel, test_compression): 330 passed, 8 skipped, 0 failed.
