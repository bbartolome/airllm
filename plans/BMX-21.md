---
id: BMX-21
unit: units/BMX-21-real-pack-cpu-smoke.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: 899b7f8
status: planned
---

# BMX-21 — Plan: real-pack CPU smoke

This plan implements `units/BMX-21-real-pack-cpu-smoke.md`. It adds one test file, `air_llm/tests/test_bonsai_real_pack_smoke.py`, and a `## Result` section to the unit file. It changes no product code, no script and no other file. It is based on HEAD `899b7f8` (the commits after `8f37c92` touch only `plans/BMX-19.md` and this plan).

The plan follows the Navigator's decision on BMX-21 (`plans/DECISIONS.md`, entry "BMX-21 (Navigator decision, 2026-12-01)", option (b)). The unit closes as "not feasible on this host" for criterion 1. The implementation has the module-level skip (criterion 2) and the opt-in test `test_real_pack_cpu_smoke` (criterion 1), which also skips when the pack is missing or when the available RAM is too low. There are no component tests, and no full forward pass is run in this container. `## Result` records the reason why no run was attempted (criterion 3).

Findings first. Each is settled in sections 1 to 8.

1. **Criterion 1 is not run here.** The full run would need about 1.6 to 2.0 GB (A-1). The container is Linux aarch64 with about 3.9 GB of RAM in total, about 1.0 to 1.4 GB available and shared with other agents, and swap in use (C-4). A full 27B forward pass is forbidden in this container. The test is written, and here it is only collected and its skips are checked; it is never run for real (section 4).
2. **Criterion 3 is met by its "recorded reason" branch.** `## Result` holds the host figures and the reason no run was attempted; the time and memory estimates are stated as unmeasured (step 5, Navigator decision).
3. **Criterion 2 makes the whole module opt-in.** The skip is a module-level `pytest.skip(..., allow_module_level=True)` that names `BONSAI_REAL_SMOKE` (D2).
4. **A RAM guard inside criterion 1's test.** The Navigator's decision adds a skip when the available RAM is too low. It is inside the test function, after the module-level skips, so criterion 2's reason is unchanged (D15, OP-4).
5. **"Every logit of `first_step_top` is finite" checks only the top 10 values.** `_top` in `scripts/bonsai_check.py` sorts `-logits`, and NaN sorts last (C-7, probe). A NaN elsewhere in the 248,320 logits cannot appear in `first_step_top`. The criterion keeps its text (OP-5).
6. **The tiny pack cannot be a green dry run of criterion 1.** Its vocabulary has six words and two special ids (C-8), so random greedy ids decode to an empty string and the text assertion fails for a reason unrelated to the real pack (A-5). No dry run on the tiny pack is planned.
7. **The module's testing rule conflicts with criterion 1.** `modules/bonsai-mlx.md` line 310 says each `linux-local (pack)` test case reads at most one component. Criterion 1 reads all 67 through the script. The unit text governs this one test (OP-6).
8. **DAM-01 and the variable.** DAM-01 step 3 runs without `BONSAI_REAL_SMOKE`, so this module is skipped there. DAM-01 needs no change for BMX-21 to merge first (OP-8).
9. **The same real-pack command already has a deferred home.** DAM-02 step 2 runs `scripts/bonsai_check.py --raw --prompt "The capital of France is"` on the Mac (Metal, 20 tokens, compared with mlx-vlm), and DAM-03 step 1 records `peak_rss_mb` of a real-pack run. Neither runs the Linux CPU backend nor asserts the list of criterion 1 (C-12). A run on a larger host can fill `## Result` later without a contract change (Navigator decision).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Two files only: the new test file and the `## Result` section of the unit file. | Unit "Files"; `units/README.md` "Unit file format" (a unit changes no other file) | CHECKED (read) |
| D2 | The module is skipped unless `BONSAI_REAL_SMOKE` is `1` and `real_pack_dir()` is not None. Two module-level `pytest.skip(..., allow_module_level=True)` calls, right after the imports, in this order: the variable first, then the pack. So the reason names `BONSAI_REAL_SMOKE` even when the pack is also absent, and pytest reports one skip for the module file. | Unit Scope 1 ("the whole module is skipped") and Decisions 1; criterion 2 ("reports the module as skipped"); `air_llm/tests/bonsai_fixtures.py` lines 208 to 211 | Unit text. The order is a plan choice |
| D3 | Full run: `sys.executable scripts/bonsai_check.py --pack <pack> --raw --prompt "The capital of France is" --max-new-tokens 4 --json <tmp_path>/smoke.json`, with `cwd` the repository root, timeout 3600 s, and `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` added to a copy of `os.environ`. | Unit Scope 2 | CHECKED: every flag exists in `build_parser` of `scripts/bonsai_check.py` (lines 138 to 156) |
| D4 | The full test asserts the list of criterion 1. The text is checked only for "non-empty when the ids are non-empty", as the criterion says. | Unit Decisions 2; criterion 1 | Unit text |
| D5 | `peak_rss_mb` is the child's peak. The script takes `ru_maxrss / 1024` on Linux and `/ 2**20` on darwin. | Unit Decisions 4; `scripts/bonsai_check.py` lines 103 to 104 | CHECKED (read) |
| D12 | No write into the repository. The full run writes its JSON only under `tmp_path`. | `modules/bonsai-mlx.md` "Testing principles" (no write into the repository) | Module text |
| D13 | The module has no top-level `import airllm` or `from ..airllm`; only the script's subprocess imports it. So `conftest.py` does not ignore the file on macOS without MLX, and the module-level skip is what reports it. | `air_llm/tests/conftest.py` lines 16 to 32 (the regex `^(from|import)\s+(\.\.)?airllm`) | CHECKED (read) |
| D14 | Exit status 0 is the success case of the script. Statuses 1 to 3 are failures. | `scripts/bonsai_check.py` docstring lines 7 to 11; `plans/BMX-20.md` D14 | CHECKED (read) |
| D15 | RAM guard in `test_real_pack_cpu_smoke`, before the subprocess: a helper `_available_mib()` reads `MemAvailable` from `/proc/meminfo` (kB, integer-divided by 1024) and returns None when the file or the line is missing. When the value is not None and below `MIN_AVAILABLE_MIB = 2800`, the test calls `pytest.skip(f"available RAM {avail} MiB is below {MIN_AVAILABLE_MIB} MiB")`. The threshold equals the criterion's `peak_rss_mb` bound, so the run starts only when that much memory is free. Without `/proc/meminfo` (darwin) there is no guard. | Navigator decision (BMX-21, option (b)): "it also skips when ... the available RAM is too low" | Decision text; the threshold and the helper are plan choices (OP-4) |

D6 to D11 of the earlier draft served only the component tests, which the Navigator's decision removed. The numbers are not reused.

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit.** `blocked_by` is `[BMX-20]`, which is done (`plans/BMX-20.md`, `status: done`). `parallel_with` is `[BMX-22]` (wave 8, `units/README.md` line 155). `unblocks` names DAM-01, and `units/DAM-01-apple-host-and-suite.md` line 8 has BMX-21 in its `blocked_by`.
- **C-2 Unit history.** `git log -- units/BMX-21-real-pack-cpu-smoke.md`: `e725026` (created) and `0dc4a50` (the `unblocks` line only). The unit has no change note and no `## Result` section yet.
- **C-3 Module and README.** `modules/bonsai-mlx.md` line 40 (the dependency graph) and line 310 (the testing principle). `units/README.md`: the tags at lines 74 to 80, the wave table at line 155, and the "Files that more than one unit changes" table at lines 163 to 181, which has no row for either file of this unit. The 3 GB figure appears in V14 and A5 (`units/README.md` lines 222 and 238) and in the unit's Why. It is not a stated container rule.
- **C-4 The container's memory.** At planning, `free -m`: total 3916 MB, available 984 MB, swap 4095 MB with 2050 MB used. At revision, `/proc/meminfo`: `MemTotal` 4,010,616 kB (3916 MiB), `MemAvailable` 1,434,364 kB (1400 MiB), `SwapTotal` 4,194,300 kB, `SwapFree` 1,662,984 kB (2471 MiB of swap used). `nproc`: 6, the six cores of A5. The host is Linux aarch64. Other agents share the container, so these figures move; both readings are below the full run's estimated peak (A-1) and below `MIN_AVAILABLE_MIB` (D15).
- **C-5 Header of the real pack.** Read with `struct` and `json`; no tensor was read. The header is 303,102 bytes and holds 2390 tensors. The largest components, `embed` and `lm_head`, are 357,601,280 bytes each (341.0 MiB). The 8.6 GB file was not loaded.
- **C-6 Real-pack tests that already exist** (grep of `real_pack_dir` and `BONSAI_PACK_DIR` in `air_llm/tests`): `test_bonsai_config.py` (`config.json` only); `test_bonsai_keymap.py` (header only); `test_bonsai_model_init.py` line 109 (construction, which reads the header); `test_bonsai_loader.py` line 114 (`layers.0`: bytes, dtypes, shapes); `test_bonsai_block.py` lines 100 to 115 (`layers.0` and `layers.3`, strict load, prefill of 2 tokens, finite output). No test runs a full forward or a decode step on the real pack.
- **C-7 `scripts/bonsai_check.py` at HEAD.** `_top` (lines 43 to 47) is `np.argsort(-row, kind="stable")[:n]` and returns `[token_id, logit]` pairs. `_own_run` sets `peak_rss_mb = ru_maxrss / 1024` on Linux. `main` returns 3 for a missing pack or a failed own run, 2 for a reference failure, 1 for a mismatch, and 0 otherwise; the report has `prompt_token_count`, `first_step_top`, `generated_ids`, `generated_text` and `peak_rss_mb`. `--json` is written after the text report. Probe at planning, first venv, `python -I -B`, NumPy 2.5.5: `argsort(-[nan, 1, 2, 3, 0.5], kind="stable")[:3]` gives `[3, 2, 1]`. NaN sorts last, so a NaN in the full vocabulary does not appear among the top N.
- **C-8 Tiny tokenizer** (`air_llm/tests/bonsai_fixtures.py` lines 162 to 171): the vocabulary is `<unk>` = 0, `a` to `e` = 1 to 5, `<|endoftext|>` = 248044, `<|im_end|>` = 248046.
- **C-9 Import chain.** `air_llm/airllm/__init__.py` lines 17 to 20 import `airllm_base` off darwin, and `airllm_base.py` line 8 is `import torch`. So the script's child imports torch, and its RSS counts in `peak_rss_mb`. `bonsai_fixtures.py` imports only the standard library, numpy and safetensors (its docstring, line 3).
- **C-12 Downstream text.** DAM-01 line 8 (`blocked_by` includes BMX-21); its criterion 2 ("The tests that read the real pack are not skipped and pass"); its step 3 (`pytest tests -q -rs`, with no variable). DAM-02 step 2 runs `scripts/bonsai_check.py` with `--raw --prompt "The capital of France is"` on Metal with `--compare-mlx-vlm`, and its criterion is exit status 0 with the report recorded. DAM-03 step 1 runs a 16-token `--raw` real-pack run and records `peak_rss_mb` and `mlx_peak_memory_mb`, with no pass threshold. DAM-04 records times. None of them uses the Linux CPU backend, this test, or this unit's `## Result`.
- **C-13 CI.** MXP-06 runs `python -m pytest tests` with `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, with no pack and no variable (`units/MXP-06-ci-linux-workflow.md` lines 22 and 37).
- **C-14 BMX-22 and BMX-18.** BMX-22 does not mention the smoke, `BONSAI_REAL_SMOKE`, the pack's path or memory numbers, and its Out of scope excludes benchmarks and memory figures. BMX-18 names "BMX-21 on Linux" for the real pack in its Out of scope (`units/BMX-18-demo-gate.md` line 24). No overlap.
- **C-15 Other plans.** The draft or open plans are `plans/BMX-19.md`, `plans/MXP-04.md` and `plans/MXP-08.md`. None changes a file of this plan; `plans/BMX-19.md` line 200 says "no file in common" with BMX-21. `plans/BMX-20.md` (done) line 151 lists exactly the flags and JSON keys this plan uses.
- **C-16 Names.** No unit, plan or module other than this unit and this plan names `test_bonsai_real_pack_smoke.py` or `BONSAI_REAL_SMOKE` (grep of `units/`, `plans/`, `modules/`). No test in `air_llm/tests` uses `pytestmark` or `allow_module_level` yet.
- **C-17 Decision log.** `plans/DECISIONS.md` line 105 records the Navigator's decision for this unit (option (b)), which this plan follows. The orchestrator policy says DAM units never run in the container and never block a code unit.

C-10 and C-11 of the earlier draft (`model.py` and `loader.py` details) served only the component tests and are dropped.

### 2.2 Assumed (not run)

- **A-1 The full run.** It would finish in under 3600 s and below 2800 MB. Basis: the unit's A5 (about 7 to 10 min for the prefill, a similar time per decode step, 3 decode steps for 4 tokens, so 28 to 40 min), and V14 (1.56 GB probe peak, before torch was imported in the child). Unmeasured; not run here, and `## Result` says so.
- **A-5** Random greedy ids on the tiny pack are not in its vocabulary, so its `generated_text` is empty (inferred from C-8 and V12). Not run.
- **A-6** The first generated token for "The capital of France is" on the real pack is not EOS, and it decodes to a non-empty string (the unit's expectation; the test asserts `>= 1`). Not run.

A-2 to A-4 of the earlier draft concerned the component tests and are dropped.

## 3. Files to change

Exactly two files.

1. `air_llm/tests/test_bonsai_real_pack_smoke.py` (new). Procedure step 1.
2. `units/BMX-21-real-pack-cpu-smoke.md`: a new `## Result` section appended after `## Files`, and nothing else in the file by the implementer. Procedure step 5. (The checkboxes are marked separately, section 5.)

Not changed: everything under `air_llm/airllm/`; `scripts/bonsai_check.py` (BMX-20, done, only called); `air_llm/tests/conftest.py` and `bonsai_fixtures.py` (read only); every other unit and module file; `README.md`; `plans/DECISIONS.md` (the orchestrator writes it). This plan file is committed by the orchestrator.

## 4. Procedure

The implementer uses `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, the check command `T` of `units/README.md` from `air_llm/`, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

**Never in this container:**
- (a) a run of `test_real_pack_cpu_smoke` with `BONSAI_REAL_SMOKE=1` and the real pack present (only `--collect-only`, or a run with `BONSAI_PACK_DIR=/nonexistent`, is allowed);
- (b) `scripts/bonsai_check.py` on the real pack;
- (c) the full test with `BONSAI_PACK_DIR` set to the tiny pack, as a stand-in (A-5);
- (d) any load of a real-pack tensor by this unit's work.

**Step 0. Baseline.** `git status --short` must show nothing that the unit does not own. `T tests -rs` with the default environment: record passed, failed and skipped. The default run already reads the real pack in five other test files (C-6), so the count is a baseline only.

**Step 1. Write the test file** (section 5 gives the tests).
- Imports: `json`, `math`, `os`, `subprocess`, `sys`, `pathlib.Path`, `pytest`, and `from .bonsai_fixtures import real_pack_dir`. No top-level `airllm` import (D13).
- Right after the imports, the two module-level skips of D2: `if os.environ.get("BONSAI_REAL_SMOKE") != "1": pytest.skip("BONSAI_REAL_SMOKE is not 1: the real-pack smoke is opt-in", allow_module_level=True)`, then `if real_pack_dir() is None: pytest.skip("real Bonsai pack not present (set BONSAI_PACK_DIR)", allow_module_level=True)`.
- Constants: `REPO = Path(__file__).resolve().parents[2]`, `SCRIPT = REPO / "scripts" / "bonsai_check.py"`, `PEAK_LIMIT_MB = 2800`, `MIN_AVAILABLE_MIB = 2800`, `TIMEOUT_S = 3600`.
- The helper `_available_mib()` of D15.
- `test_real_pack_cpu_smoke(tmp_path)` (C1 of section 5): first the RAM guard of D15, then the run of D3 and the assertions.

**Step 2. Skip and collection checks** (no weights are read, and the test body never reaches the subprocess):
- (a) `T tests/test_bonsai_real_pack_smoke.py -rs` with the variable unset: 1 skipped (the module), 0 passed, 0 failed, and the `-rs` line names `BONSAI_REAL_SMOKE`. This is criterion 2.
- (b) `BONSAI_REAL_SMOKE=1 BONSAI_PACK_DIR=/nonexistent T tests/test_bonsai_real_pack_smoke.py -rs`: 1 skipped, 0 passed, 0 failed, and the reason names `BONSAI_PACK_DIR`.
- (c) `BONSAI_REAL_SMOKE=1 T tests/test_bonsai_real_pack_smoke.py --collect-only -q`: exactly 1 test collected, `test_bonsai_real_pack_smoke.py::test_real_pack_cpu_smoke`. Collection reads no weight and does not call the test body. This is the only check of criterion 1's test here, together with step 3.

**Step 3. Read, do not run, criterion 1.** `grep -n "def test_real_pack_cpu_smoke" air_llm/tests/test_bonsai_real_pack_smoke.py`, then read its body against the list of criterion 1 (exit status, `prompt_token_count`, the id count, finiteness of `first_step_top`, text, `peak_rss_mb`) and against D15 (the RAM guard comes before `subprocess.run`).

**Step 4. Full suite.** `T tests -rs` with the default environment: passed and failed unchanged from step 0; skipped up by 1 (this module).

**Step 5. `## Result`.** Append to `units/BMX-21-real-pack-cpu-smoke.md` a `## Result` section with:
- the date;
- the host, read at the time: Linux aarch64 (`uname -sm`), `nproc`, and `MemTotal`, `MemAvailable`, `SwapTotal` and `SwapFree` from `/proc/meminfo` (about 3.9 GB of RAM in total, about 1.0 to 1.4 GB available and shared with other agents, swap in use, per C-4);
- the reason, in the words of the Navigator's decision: no run was attempted; a full 27B forward pass is forbidden in this container; the time and memory estimates (28 to 40 min, 1.6 to 2.0 GB peak, A-1) are unmeasured; the unit closes as "not feasible on this host" for criterion 1 under its A5 clause;
- one line saying that a run on a larger host can fill this section later with its JSON report and decoded text, without a contract change.
No JSON report and no decoded text are written, since no run took place.

**Step 6. Tree check.** `git status --short` shows exactly `?? air_llm/tests/test_bonsai_real_pack_smoke.py` and ` M units/BMX-21-real-pack-cpu-smoke.md` (plus files of other agents' units, which are not touched). No `__pycache__` file changed (`PYTHONDONTWRITEBYTECODE=1`). The pack's files are unchanged.

## 5. One test for each acceptance criterion

All tests live in `air_llm/tests/test_bonsai_real_pack_smoke.py`. The module holds exactly one test function. The criterion text is not changed.

| # | Criterion (unit) | Tag | Test | Runs in this container? | Expected here |
|---|---|---|---|---|---|
| C1 | Full run: exit 0; `prompt_token_count >= 1`; `1 <= len(generated_ids) <= 4`; every logit of `first_step_top` finite; text non-empty when ids are non-empty; `peak_rss_mb < 2800` | `linux-local (pack)` | `test_real_pack_cpu_smoke(tmp_path)`: RAM guard (D15); `subprocess.run` of the script (D3) with `capture_output=True, text=True, timeout=TIMEOUT_S`; asserts `returncode == 0` (the last 2000 characters of stderr in the message); loads `tmp_path / "smoke.json"`; asserts `report["prompt_token_count"] >= 1`, `1 <= len(report["generated_ids"]) <= 4`, `all(math.isfinite(v) for _, v in report["first_step_top"])`, `report["generated_text"] != ""` when `generated_ids` is non-empty, `report["peak_rss_mb"] < PEAK_LIMIT_MB` | No. Collected (step 2c), skip with a missing pack checked (step 2b), body read (step 3); never run for real | 1 collected; not run |
| C2 | Without the variable, the module is skipped with a reason that names `BONSAI_REAL_SMOKE` | `linux-local` | The first module-level skip of D2 | Yes (step 2a) | 1 skipped; the `-rs` line names `BONSAI_REAL_SMOKE` |
| C3 | `## Result` holds the report of one run, or the recorded reason | `linux-local (pack)` | No pytest test. Checked by reading the file (step 5) | Yes, by reading | `## Result` holds the host and the reason of step 5 |

**Checkbox policy** (Navigator decision). Only the boxes change, never the criterion text.
- Criterion 2: ticked after step 2a passes.
- Criterion 3: ticked once `## Result` holds the reason of step 5 and the file has been read (by the reviewer and the orchestrator). Its "recorded reason" branch is satisfied.
- Criterion 1: stays unticked. The Navigator decided the unit is complete without it.

## 6. Agreement with the downstream units and the shared files

**Shared files: none.** This unit alone writes the new test file and the `## Result` section of its own unit file. So either merge order gives the same files. No other unit or draft plan changes any file of this plan (C-1 to C-16).

| Unit | Relation | Agreement |
|---|---|---|
| DAM-01 (blocked by BMX-21, line 8) | Its step 3 runs `pytest tests -q -rs` without the variable. Its criterion 2 says "the tests that read the real pack are not skipped and pass" | BMX-21 merges before DAM-01, since DAM-01 waits for it. In DAM-01's default run this module is skipped by design. DAM-01 needs no change for this plan. Its criterion is read as the default-run tests (OP-8). No DAM unit is changed to set `BONSAI_REAL_SMOKE=1` |
| DAM-02, DAM-03, DAM-04 | Use `scripts/bonsai_check.py` (BMX-20) on Metal, not this test or its result. DAM-02 step 2 is the same command as criterion 1, with `--compare-mlx-vlm` and 20 tokens; DAM-03 records `peak_rss_mb` | No change; none of them depends on BMX-21 |
| BMX-22 (README, parallel) | No file in common. It does not mention the smoke | Either order is correct. The README must not cite this unit's `## Result` (its Out of scope excludes numbers) |
| MXP-06 (CI) | Runs `pytest tests` with no pack and no variable | The module is skipped on the runner, as the unit's Decisions 1 intend |
| BMX-18, BMX-19, BMX-20 | BMX-18 names BMX-21 for the real pack, as a non-goal. BMX-19 has no file in common. BMX-20's plan line 151 lists the flags and keys used here | Consistent |

## 7. Review parts

One part (Part 1): every step and every test of this plan.

- Steps: 0, 1, 2, 3, 4, 5, 6.
- Tests: C1 `test_real_pack_cpu_smoke` (collected and read, never run for real here); C2 the module-level skip; C3 the `## Result` section.

The reviewer runs step 2 (expected: 2a 1 skipped naming `BONSAI_REAL_SMOKE`; 2b 1 skipped naming `BONSAI_PACK_DIR`; 2c exactly 1 test collected) and step 4 (skipped up by 1 from the baseline, passed and failed unchanged). Then the reviewer checks:
- the variable's skip comes first, at module level, with `allow_module_level=True`;
- there is no top-level `airllm` import;
- the module holds exactly one test function, and no component test;
- C1 has the RAM guard of D15 before `subprocess.run`, and asserts each item of criterion 1 and nothing weaker;
- nothing is written outside `tmp_path`;
- the full test was not run in the container (step 3 is a reading, not a run);
- `## Result` holds the date, the host figures and the reason of step 5, and no invented report;
- the criterion text is unchanged, and only the boxes of criteria 2 and 3 are ticked;
- `git status --short` matches step 6.

## 8. Open points

All points are settled.

- **OP-1. Settled by the Navigator (option (b)).** Criterion 1 is not run here; the unit closes as "not feasible on this host" for it. No component tests. `## Result` records the honest reason. Criterion 2 and criterion 3 are ticked as in section 5; criterion 1 stays unticked. A run on a larger host can fill `## Result` later without a contract change.
- **OP-4. The RAM guard in criterion 1's test** (D15). Required by the Navigator's decision. The threshold is 2800 MiB, the same figure as the criterion's peak bound; the guard is inside the test, so criterion 2's module-level skip and its reason are unchanged. On a host without `/proc/meminfo` there is no guard.
- **OP-5. The "every logit of `first_step_top`" criterion covers the top 10 only** (C-7). The criterion keeps its text. A stronger check (an `all_finite` field in the report) would change the merged BMX-20 script, which needs a unit change. Not made here.
- **OP-6. The module's rule of one component per test case** (`modules/bonsai-mlx.md` line 310). Criterion 1 reads all components, through the script. The unit text governs that one test. No file of this plan changes.
- **OP-8. DAM-01 wording.** Its default run skips this module (C-12), so "the tests that read the real pack are not skipped" holds for the other real-pack tests. Not changed here.
- **OP-9. The 3600 s timeout.** Kept as the unit says. On a host that runs the test, a timeout fails criterion 1, and `## Result` then records the timeout, which is the unit's "not feasible" route (A-1).
- **OP-10. A dry run on the tiny pack.** Not used (A-5, section 4).

OP-2, OP-3 and OP-7 of the earlier draft concerned the component tests and are dropped.

## 9. Summary of checked and assumed

Checked by reading, grep, `git`, `/proc/meminfo` and `free`, a header-only read of the real pack's `model.safetensors` (no tensor read), and one NumPy probe with `python -I -B` in the first venv (C-7): the unit and its history (C-1, C-2); the module, the README and the wave and file tables (C-3); the container's memory and cores (C-4); the largest component sizes from the header (C-5); the existing real-pack tests (C-6); the merged script and its sort (C-7); the tiny tokenizer (C-8); the import chain (C-9); the downstream units and the CI workflow (C-12 to C-14); the other plans and the decision log (C-15 to C-17). Assumed and not run: the full run's time and memory (A-1); the tiny pack's empty text (A-5); the first token of the real pack (A-6). No heavy test was run, and no weight was loaded while planning or revising.
