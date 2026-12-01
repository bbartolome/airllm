---
id: BMX-18
title: "Demo gate: AutoModel to generate on the tiny pack, stopping at EOS 248046 and 248044"
unit: units/BMX-18-demo-gate.md
module: bonsai-mlx
phase: phase:generation
milestone: M4
based_on: 91a87ac
status: planned
---

# BMX-18 — Plan: demo gate

This plan implements `units/BMX-18-demo-gate.md`. It adds one file, `air_llm/tests/test_bonsai_demo.py`, and no product code. It is based on HEAD `91a87ac` with a clean working tree (revised; the draft was based on `6243621`, before BMX-24 merged at `784b516`). Section 1 lists the decisions and their sources, section 2 the facts checked and assumed, section 3 the file, section 4 the procedure with the demo script, section 5 one test per criterion, section 6 the planner's choices, section 7 the review parts, section 8 agreement with the other units, section 9 open points and section 10 a summary.

Two points of the unit text bear on the plan (section 9): the Demo block writes the literal `6` twice, so DAM-02 must change both when it sets 200 (DAM-02 step 3 now says so, commit `91a87ac`; the test runs the Demo block verbatim, as AC7 requires); and DAM-01 runs the whole `tests` folder on the Mac, so AC1 must not assert a CPU device there.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Only public names: `AutoModel.from_pretrained`, `model.tokenizer`, `model.generate`, `model.generate_ids`. Every test, including the swapped packs and the second object of the determinism test, enters through `AutoModel.from_pretrained`. | Unit, Decisions bullet 1 and Scope. OP8 (`plans/DECISIONS.md` line 29): on Linux the class is reached through `AutoModel`, not the top-level export. CHECKED: `model.py` defines `generate_ids` (line 112) and `generate` (line 153). |
| D2 | EOS is forced with `swap_lm_head_rows` for both ids. The swaps use the greedy sequence `s` of the base pack. | Unit, Decisions bullet 2. The swap rule: `units/BMX-02-tiny-pack-fixture.md` Decisions ("BMX-15 and BMX-18 use this"). CHECKED by probe (C6). |
| D3 | The prompt is `"a b c"`. Plain tokenization and `apply_chat_template(..., return_dict=False)` both give `[[1, 2, 3]]`. | Unit, Decisions bullet 3; V19 (`units/README.md` line 228). CHECKED by probe (C6) for both calls. |
| D4 | Greedy: no sampling argument in any test or in the demo. `generate_ids` defaults to `do_sample=False`. | OP1 (`plans/DECISIONS.md` lines 25 and 53, Navigator entry "Torch import and default decoding"). CHECKED: `model.py` takes the greedy branch with `temperature=0.0`. |
| D5 | `generate_ids` returns ids without the EOS token; `generate` returns `str`, the decode of `generate_ids` with `skip_special_tokens=True`. | OP7 (`plans/DECISIONS.md` line 28). CHECKED: `model.py` breaks on an EOS before appending (line 146) and `generate` decodes (line 153 onward). |
| D6 | Batch size 1, one prefill; every input is shape `(1, 3)`. | OP10 (`plans/DECISIONS.md` line 23). CHECKED: `forward` checks shape and offset. |
| D7 | Tiny pack only. The criteria are tagged `linux-local`, not `linux-local (pack)`; the real pack is not read by this file. | Unit, Acceptance criteria tags; `units/README.md` "Test environments". |
| D8 | The demo is kept runnable by a test: the script is a constant of the test file, written to `tmp_path` and run in a subprocess. The constant is the Demo block of the unit, character for character. | Unit, Scope, Demo section and AC7 ("runs the script of the **Demo** section"). The script text is in section 4.1. |
| D9 | Nothing is written inside the repository: packs and the script live in `tmp_path`; no network; the subprocess sets `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` and `PYTHONDONTWRITEBYTECODE=1`. | `units/README.md` "Testing principles" (no write in the repository, no network) and "The check command" (`-p no:cacheprovider`). |

## 2. Facts checked and assumed

### 2.1 Checked

- **C1 Unit.** Read in full. `blocked_by: [BMX-15, BMX-16]`, `unblocks: [BMX-22]`, `parallel_with: [BMX-20, MTC-05]`. The Files section is one line: `air_llm/tests/test_bonsai_demo.py` (new). The test list in criterion 8 is at line 39 (nine criteria in all).
- **C2 Requirement sources and module.** `docs/apple-silicon-limitations.md` row B14 (line 240): stop at `248046` and `248044`; row B15 (line 241) is sampling, not used by the gate. `docs/apple-silicon-review.md` has no EOS requirement (grep). `modules/bonsai-mlx.md` (Ordering, Testing principles, Shared interfaces I3, I8) read in full. `units/README.md` read in full: M4 row, Files table, critical path (lines 187 to 201).
- **C3 Closure and existence.** Walking `blocked_by` from BMX-18 gives MXP-01, MXP-05, BMX-23 and BMX-01 to BMX-16. BMX-17 is not in it, and no unit of the closure is blocked by it. That is 19 units; with BMX-18 it is 20, as `units/README.md` line 201 says. The 18 files of criterion 8 all exist at HEAD (`git cat-file -e HEAD:air_llm/<file>`). `test_bonsai_demo.py` is the only new file. At `784b516` BMX-24 appended one test to `test_bonsai_package_init.py`, so the 18 files now hold 159 tests.
- **C4 Closure run.** The 18 files, run with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider -rs` from `air_llm/` in `$HOME/.venvs/airllm-bonsai`: `159 passed`, no skip, 51 s (reviser, at `e6aa8cd`, after BMX-24 merged; the draft's run at `556f84c` gave 158). Later commits change only unit and plan files. The real pack is present on this host, so the pack-reading tests of the closure ran and passed. The tree was clean before and after.
- **C5 Device.** `mx.default_device()` is `Device(cpu, 0)`; `mx.default_device().type == mx.DeviceType.cpu` is `True` in the venv (probe, no weights loaded).
- **C6 Probe on a tiny pack.** A tiny pack was built with `build_tiny_pack(..., seed=0)` in a fresh directory under `/tmp`, which was removed afterwards. Results:
  - `model.tokenizer("a b c", return_tensors="np")["input_ids"]` is `[[1, 2, 3]]`. `apply_chat_template([...], add_generation_prompt=True, return_tensors="np", return_dict=False)` is `[[1, 2, 3]]`, a NumPy array of dtype int64.
  - `s = generate_ids(chat_ids, max_new_tokens=6, eos_token_id=[])` is `[101706, 113111, 86095, 133902, 136822, 12013]`: six distinct ids, none an EOS id. The first four equal the sequence `plans/BMX-14.md` gives as P-4.
  - Swap `s[4]` with `248046`, load through `AutoModel`: `generate_ids(chat_ids, max_new_tokens=6)` is `s[:4]`. Swap `s[1]` with `248044`: the result is `s[:1]`.
  - The demo script (a variant that names the `6` once as `N = 6`; same logic as the unit's Demo block, so the same output) run as `python demo.py <swapped pack>` with `env -i`, `PYTHONPATH` set to `air_llm/`: exit 0. Stdout is exactly four lines: `AirLLMBonsaiMlx`, `ids: [101706, 113111, 86095, 133902]`, `text: ''`, `stopped at EOS`. Stderr carries one transformers warning per `from_pretrained` call ("You are using a model of type `prism_hadamard_qwen35` ..."). The test therefore reads stdout only.
- **C7 `generate_ids` and `generate`.** `model.py`: greedy branch when `do_sample` is false (`sample_next` with `temperature=0.0`); the EOS test is before the append (line 146); no forward after the last token (line 149). `_eos_set([])` is the empty set, so `eos_token_id=[]` disables the stop. `generate` returns `tokenizer.decode(generate_ids(...), skip_special_tokens=True)`.
- **C8 Stdout.** `auto_model.py` prints only in the generic path (line 90), never on the Bonsai route (`_bonsai_class()` at line 37, the routing at lines 97 and 98). `AirLLMBonsaiMlx` prints only with `show_memory_util` (`_report`). So the demo's stdout is its own prints.
- **C9 Import path on Linux.** `airllm/__init__.py` (Linux branch, read at lines 1 to 40) imports `airllm_base`, `auto_model`, `utils` and the optional subclasses with warnings only. The demo's `from airllm.auto_model import AutoModel` runs that code.
- **C10 Fixtures.** `air_llm/tests/bonsai_fixtures.py`: `EOS_IDS` (line 17), `build_tiny_pack` (line 112; `generation_config.json` has `eos_token_id` `[248046, 248044]`, `do_sample` true), `swap_lm_head_rows` (line 180), `real_pack_dir` (line 208). The tokenizer is a `WordLevel` with a `Whitespace` pre-tokenizer and no post-processor, so no special tokens are added.
- **C11 Precondition helper.** `air_llm/tests/test_bonsai_generate.py`, `_s`: asserts 8 distinct greedy tokens with no EOS, message "precondition of BMX-14 and BMX-15 failed: change the seed of tiny_pack_dir". The plan reuses this check with 6 tokens.
- **C12 Git.** `git status --short` is empty at HEAD and after the closure run. `.gitignore` lists `__pycache__` (line 7) and `.models` (line 10). The real pack `.models/Ternary-Bonsai-2.5-27B-mlx-2bit` exists on this host.
- **C13 Other units' Files.** `MTC-02`: `airllm/_exports.py` (new), `airllm/__init__.py`, `tests/test_package_exports.py` (new). `MTC-05`: `airllm/auto_model.py`, `tests/test_automodel_backend.py` (new); its first statement is `backend = kwargs.pop("backend", None)`, and `None` or `"mlx"` returns the Bonsai class on every system (unit lines 20 and 22). `MTC-03`: `airllm/airllm_base.py`; "On Linux the call changes nothing" (unit line 28). `MTC-04`: `airllm/airllm_base.py`, with a guard only when `compression` is set. `BMX-17`: merged at `bc00564` (`source.py`, `test_bonsai_model_init.py` one assertion, `test_bonsai_source.py` new). `BMX-24`: `tests/test_bonsai_package_init.py` (one appended test; merged at `784b516`, done at `b9fbc32`). `BMX-20`: `scripts/bonsai_check.py`, `tests/test_bonsai_check_script.py`. `BMX-22`: `README.md`, `tests/test_bonsai_readme_example.py`. `DAM-02`: manual; step 3 runs the demo with the pack path, the message and both `6`s changed to `200` (since `91a87ac`).
- **C14 Plans and decisions read.** `plans/BMX-14.md` (P-4 sequence), `plans/BMX-15.md` (section 6.4 on this unit, and OP-1: `input_ids` is the `["input_ids"]` entry of the `BatchEncoding`), `plans/BMX-16.md` (structure; C-15 and section 8 on this unit), `plans/BMX-17.md` (C-14), `plans/BMX-23.md` line 261, `plans/BMX-24.md` (C-9, C-10), `plans/DECISIONS.md` (OP1, OP7, OP8, OP10, S1 and the Navigator section), `plans/QUEUE.md`. `plans/BMX-16.md` and `plans/BMX-14.md` have `status: done`.

### 2.2 Assumed

- **A1** The implementer runs the file with `$HOME/.venvs/airllm-bonsai/bin/python -m pytest` from `air_llm/`, so `sys.executable` in the test is that venv's Python (the README check command).
- **A2** Metal gives the same greedy tokens as CPU for the tiny pack. This is the README assumption A2 (`units/README.md` line 235). It matters only for DAM-01 (section 9, O2), not for the Linux verdict.
- **A3** The units outside the closure keep their own criteria: `test_linux_exports_unchanged` (MTC-02), "On Linux the call changes nothing" (MTC-03), the default backend stays MLX (MTC-05). Their Linux behaviour is what lets this file pass in either merge order (section 8). This plan does not re-run them.

## 3. Files to change

1. `air_llm/tests/test_bonsai_demo.py` (new). Steps 2 to 7 of section 4.

Not changed: every other file, including `units/`, `modules/`, `docs/`, `README.md`, `air_llm/tests/conftest.py` and `air_llm/tests/bonsai_fixtures.py`. This plan file is written by the planner; the orchestrator commits it.

## 4. Procedure

### 4.1 The demo script

This is the Demo block of the unit, unchanged, comments included (AC7 runs "the script of the **Demo** section"; decision P4). The test writes this text to `tmp_path / "demo.py"`.

```python
import sys
from airllm.auto_model import AutoModel

model = AutoModel.from_pretrained(sys.argv[1])
print(type(model).__name__)                       # AirLLMBonsaiMlx
messages = [{"role": "user", "content": "a b c"}]
ids = model.tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="np", return_dict=False)
out = model.generate_ids(ids, max_new_tokens=6)
print("ids:", out)                                # 4 token ids
print("text:", repr(model.tokenizer.decode(out, skip_special_tokens=True)))
print("stopped at EOS" if len(out) < 6 else "ran to max_new_tokens")
```

### 4.2 Steps

1. **Preconditions.** HEAD contains the 18 closure files (C3) and `git status --short` is empty.
2. **Module header.** Imports: `os`, `subprocess`, `sys`, `pathlib.Path`, `mlx.core as mx`, `pytest`, `airllm.auto_model.AutoModel`, `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`, and `from .bonsai_fixtures import EOS_IDS, swap_lm_head_rows`. Constants: `AIR_LLM_DIR = Path(__file__).resolve().parents[1]`; `MESSAGES = [{"role": "user", "content": "a b c"}]`; `DEMO` is the text of 4.1.
3. **Helpers.**
   - `_chat_ids(model)` returns `model.tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, return_tensors="np", return_dict=False)`.
   - `_greedy_six(model, ids)` returns `s = model.generate_ids(ids, max_new_tokens=6, eos_token_id=[])` after the precondition `len(set(s)) == 6 and not set(s) & set(EOS_IDS)`, with the message of C11 (naming BMX-02 and BMX-14 in place of BMX-14 and BMX-15).
   - A module-scoped fixture `base` is `AutoModel.from_pretrained(str(tiny_pack_dir))`. The `tiny_pack_dir` fixture is read-only.
4. **Tests.** Section 5 gives each one. Every swapped pack is written to `tmp_path`, never to `tiny_pack_dir`.
5. **The subprocess test (AC7).** Write `DEMO` to `tmp_path / "demo.py"`. Build the pack `swap_lm_head_rows(tiny_pack_dir, tmp_path / "demo_eos246", s[4], 248046)`, with `s` from `_greedy_six(base, _chat_ids(base))`. Run `subprocess.run([sys.executable, str(script), str(pack)], cwd=AIR_LLM_DIR, env=env, capture_output=True, text=True, timeout=300)` with `env = {**os.environ, "PYTHONPATH": str(AIR_LLM_DIR), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}`. The script lives outside `air_llm/`, so `PYTHONPATH` is what makes `import airllm` work. Assert: return code 0; `lines = stdout.splitlines()`; `lines[0] == "AirLLMBonsaiMlx"`; some line starts with `text:`; `lines[-1].startswith("stopped at EOS")`. Do not assert on stderr.
6. **Run the file.** `cd air_llm && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_bonsai_demo.py`. Expect `7 passed`.
7. **Closure (AC8).** The same environment with `tests/test_conftest_guards.py tests/test_platform_guard.py tests/test_bonsai_package_init.py tests/test_bonsai_config.py tests/test_bonsai_fixtures.py tests/test_bonsai_keymap.py tests/test_bonsai_loader.py tests/test_bonsai_hadamard.py tests/test_bonsai_rope.py tests/test_bonsai_attention.py tests/test_bonsai_gated_delta.py tests/test_bonsai_gdn.py tests/test_bonsai_block.py tests/test_bonsai_sampling.py tests/test_bonsai_model_init.py tests/test_bonsai_forward.py tests/test_bonsai_generate.py tests/test_bonsai_automodel.py tests/test_bonsai_demo.py`. Expect `166 passed` (159 from C4 and 7 new), with no skip and no failure.
8. **Tree (AC9).** `git status --short` shows only `?? air_llm/tests/test_bonsai_demo.py`.

## 5. One test for each acceptance criterion

All criteria are `linux-local`. Commands are run from `air_llm/`, as in the README check command.

| AC | Test | Expected | Design |
|---|---|---|---|
| 1 | `tests/test_bonsai_demo.py::test_automodel_returns_bonsai_class` | 1 passed | `AutoModel.from_pretrained(str(tiny_pack_dir))`; `type(model) is AirLLMBonsaiMlx` and `type(model).__name__ == "AirLLMBonsaiMlx"`; `mx.default_device().type == mx.DeviceType.cpu`. Marked `skipif(mx.metal.is_available())` (P7). |
| 2 | `::test_generate_from_text_prompt` | 1 passed | `ids = model.tokenizer("a b c", return_tensors="np")["input_ids"]`; `text = model.generate(ids, max_new_tokens=4, eos_token_id=[])`; `isinstance(text, str)`; `len(model.generate_ids(ids, max_new_tokens=4, eos_token_id=[])) == 4`. |
| 3 | `::test_stops_at_im_end_248046` | 1 passed | `ids = _chat_ids(base)`; `s = _greedy_six(base, ids)`; `dst = swap_lm_head_rows(tiny_pack_dir, tmp_path / "eos246", s[4], 248046)`; `AutoModel.from_pretrained(str(dst)).generate_ids(ids, max_new_tokens=6) == s[:4]`. |
| 4 | `::test_stops_at_endoftext_248044` | 1 passed | As row 3 with `s[1]` and `248044`, and the expected value `s[:1]`. |
| 5 | `::test_generation_is_deterministic` | 1 passed | `a` from `AutoModel.from_pretrained(str(tiny_pack_dir)).generate_ids(ids, max_new_tokens=6, eos_token_id=[])`, and `b` from a second such object; `a == b` and `len(a) == 6`. |
| 6 | `::test_chat_prompt_and_decoded_text` | 1 passed | `ids = model.tokenizer.apply_chat_template(MESSAGES, add_generation_prompt=True, return_tensors="np", return_dict=False)`; `ids.tolist() == [[1, 2, 3]]`; `model.generate(ids, max_new_tokens=4, eos_token_id=[]) == model.tokenizer.decode(model.generate_ids(ids, max_new_tokens=4, eos_token_id=[]), skip_special_tokens=True)`. |
| 7 | `::test_demo_script_runs` | 1 passed | Section 4.2 step 5. |
| 8 | the closure command of section 4.2 step 7 (no single test) | `166 passed`, 0 failed | Covers the 18 closure files and this file, with the offline variables. |
| 9 | `git status --short` (no test) | only `?? air_llm/tests/test_bonsai_demo.py` | Checks that the run wrote nothing else (C12, D9). |

## 6. Decisions taken by the planner

- **P1** Criterion 2's `input_ids` is the `["input_ids"]` entry of the tokenizer's `BatchEncoding`, a NumPy array of shape `(1, 3)`. `generate_ids` takes no mapping (BMX-15 OP-1). No unit text needs to change for this.
- **P2** The swap tests take `s` from the chat ids, which are the demo's ids, so the swapped packs are the ones the demo runs on. Both id forms are `[[1, 2, 3]]` (C6), so no value changes.
- **P3** The swap tests assert the precondition of BMX-02 (distinct and no EOS, from the C11 helper) before swapping. It holds on HEAD (C6). If it ever fails, the fixture seed is the cause, and the failure names it.
- **P4** The `DEMO` constant is the unit's Demo block verbatim, with the literal `6` in both places. AC7 requires that script; DAM-02 step 3 changes both `6`s (O1).
- **P5** AC7 checks stdout only. Stderr carries the transformers warning (C6).
- **P6** The subprocess uses `sys.executable`, `cwd=air_llm/`, `PYTHONPATH=air_llm/`, the offline variables and `PYTHONDONTWRITEBYTECODE=1`. `PYTHONPATH` is the smallest change that lets a script outside `air_llm/` import `airllm`.
- **P7** AC1 asserts the CPU device only when Metal is not available: `@pytest.mark.skipif(mx.metal.is_available(), reason="the default device is the GPU when Metal is available")`. On Linux it runs as written (C5). The reason is open point O2.
- **P8** Greedy only (D4). No test passes `do_sample`, `temperature`, `top_k` or `top_p`.
- **P9** AC5 uses `eos_token_id=[]`, so its two runs return six ids and do not depend on the stop rule.

## 7. Review parts

One part: one new file, no product code.

| Part | Steps | Tests (criteria) |
|---|---|---|
| R1 Demo gate | 4.2 steps 1 to 8 | AC1 `test_automodel_returns_bonsai_class`, AC2 `test_generate_from_text_prompt`, AC3 `test_stops_at_im_end_248046`, AC4 `test_stops_at_endoftext_248044`, AC5 `test_generation_is_deterministic`, AC6 `test_chat_prompt_and_decoded_text`, AC7 `test_demo_script_runs`, AC8 the closure command of step 7, AC9 `git status --short` of step 8 |

The reviewer also checks that the `DEMO` constant equals the unit's Demo block character for character (section 4.1).

## 8. Agreement with the other units

### 8.1 This plan's file

`air_llm/tests/test_bonsai_demo.py` is named only in BMX-18's unit and in this plan. No other unit creates or changes it, so there is no merge order to fix.

### 8.2 Files of the closure that other units change

BMX-18 changes no file that another unit changes. The files it runs that other units change are these. Each row states that unit's change and why both orders pass.

- `air_llm/tests/conftest.py`: BMX-02 (in the closure, merged). BMX-14 kept the seed at 0 (C6). Nothing outstanding.
- `air_llm/airllm/bonsai_mlx/hadamard.py` and `air_llm/tests/test_bonsai_hadamard.py`: BMX-05 then BMX-06 (both in the closure, merged). Nothing outstanding.
- `air_llm/airllm/bonsai_mlx/model.py`: BMX-13, BMX-14, BMX-15 (in the closure, merged). The demo calls only `generate` and `generate_ids` (D1).
- `air_llm/airllm/bonsai_mlx/source.py` and `air_llm/tests/test_bonsai_model_init.py`: BMX-13, then BMX-17 (merged at `bc00564`). BMX-17 replaced the "not a local pack directory" branch with a Hub download for a repo id; a local directory is still returned as a `Path`. Every BMX-18 test passes a local directory, so the closure passes with or without that branch. Measured at `556f84c` (C4).
- `air_llm/tests/test_bonsai_package_init.py`: BMX-23, then BMX-24 (not in the closure; merged at `784b516`). Its appended test passes in the closure run (C4, 159 passed). Nothing outstanding.
- `air_llm/airllm/__init__.py`: MXP-05, then BMX-16 (both in the closure), then MTC-02 (not in the closure; wave 6, before BMX-18's wave 7). MTC-02 must keep the Linux export names (`test_linux_exports_unchanged`). The demo imports `airllm.auto_model`, which runs this file on Linux, so the Linux names are what matter. Both orders pass if MTC-02 keeps them.
- `air_llm/airllm/auto_model.py`: BMX-16 (in the closure), then MTC-05 (not in the closure; wave 7, parallel with BMX-18). MTC-05 pops `backend` first and returns the Bonsai class for `None` and `"mlx"` on every system (C13). The demo passes no `backend`. Both orders pass.
- `air_llm/tests/test_bonsai_automodel.py`: BMX-16 only. MTC-05 adds its tests to `test_automodel_backend.py`, so this file does not change.
- `air_llm/airllm/airllm_base.py`: MTC-03 then MTC-04 (not in the closure). The Linux import runs this module, but on Linux MTC-03 changes nothing and MTC-04 changes behaviour only when `compression` is set. The demo never builds the base class. Both orders pass.

### 8.3 Downstream and parallel units

- **BMX-20** (check script; blocked by BMX-15; `parallel_with` BMX-18). Different files. Its `test_ids_equal_generate_ids` uses the same prompt and the same `generate_ids` call. No conflict.
- **BMX-22** (README; blocked by BMX-18, BMX-17 and MXP-08). Its README example uses the calls of this demo: `AutoModel.from_pretrained`, `apply_chat_template(..., return_dict=False)`, `generate` (`plans/BMX-15.md` section 6.4). Its criteria are greps and `py_compile`, so no file or run depends on this test. Its "greedy by default" text is D4.
- **DAM-02** (manual, after DAM-01). Runs this script on the real pack with another message and both `6`s changed to `200` (step 3, as of `91a87ac`). A DAM run edits the script; no file changes (O1).
- **DAM-01** (manual, after all code units). Step 3 runs `python -m pytest tests` on the Mac, so this file runs on Metal (O2). Step 5 imports the darwin names `airllm.AirLLMBonsaiMlx`, `airllm.AirLLMLlamaMlx` and `airllm.AutoModel`; it does not use this file.
- **BMX-19, BMX-21, MTC-08**: no shared file, and no call of this demo.

## 9. Open points

Each point is decided with the simplest option. O1 was settled by a change to DAM-02 (commit `91a87ac`); O2 needs no unit change.

- **O1 Stop line and DAM-02.** The unit's Demo block writes `max_new_tokens=6` and `len(out) < 6`. DAM-02 step 3 said only `max_new_tokens=200`, so after an EOS stop at 6 or more tokens the stop line would print "ran to max_new_tokens" and fail DAM-02's third criterion. A script with a named `N` would not be "the script of the **Demo** section" of AC7. Settled by the reviser: DAM-02 step 3 now changes both `6`s to `200` (commit `91a87ac`), and this test runs the Demo block verbatim (P4). The Demo section's sentences "DAM-02 runs this same script, unchanged" and "only the pack and the message differ" are loose (the limit differs too) but do not affect this unit's test; they are left as they are.
- **O2 Metal run.** DAM-01 step 3 runs the whole `tests` folder on Apple silicon, so `test_bonsai_demo.py` runs there. AC1 asserts a CPU default device, which is false on Metal. Decided: AC1 is skipped when `mx.metal.is_available()` (P7). The other six tests run on Metal as written. If one of them fails there, the finding goes to BMX-18's test or to the owner of the code, as the unit's Out of scope says. Their outcome depends on A2 (Metal and CPU give the same greedy tokens), which is not checked.
- **O3 Pack-reading tests in the closure.** On this host the real pack is present, so closure tests tagged `(pack)` run here and passed (C4). AC8 counts them. No change.
- **O4 Stale notes.** `plans/DECISIONS.md` (the 2026-12-01 entries near line 93) already records two stale lines (`modules/bonsai-mlx.md` line 41 and DAM-01 step 0). They do not affect BMX-18.
- **O5 Criterion 8 wording.** The unit says the verdict "does not depend on which units outside the closure are merged". Section 8.2 shows this for the files, and depends on MTC-02, MTC-03 and MTC-05 keeping their own Linux criteria (A3). Nothing to change in the plan.

## 10. Summary of checked and assumed

- **Checked by reading:** the unit; `modules/bonsai-mlx.md`; `units/README.md`; `plans/DECISIONS.md`; `docs/apple-silicon-limitations.md` (B14, B15); `docs/apple-silicon-review.md` (grep); the code of `bonsai_mlx/model.py`, `source.py`, `__init__.py`, `airllm/__init__.py` and `auto_model.py` (routing and prints); `tests/bonsai_fixtures.py`, `tests/conftest.py` and `tests/test_bonsai_generate.py`; the Files sections of MTC-02, MTC-03, MTC-05, BMX-17, BMX-20, BMX-22, BMX-24 and DAM-02; the plans of BMX-14, BMX-15, BMX-16, BMX-17, BMX-23 and BMX-24.
- **Checked by running:** the closure file list at HEAD (`git cat-file`); the closure run (draft: 158 passed at `556f84c`; reviser: 159 passed, no skip, 51 s, at `e6aa8cd`, with the real pack present); `mx.default_device()` and its type; a probe on a tiny pack built outside the repository and then removed (tokenization, chat ids, greedy sequence, both swaps through `AutoModel`, and the demo script's stdout and stderr). `git status` is empty after every run.
- **Assumed, not run:** A1 (the venv's `sys.executable`), A2 (Metal gives the same greedy tokens as CPU), A3 (units outside the closure keep their Linux criteria).
