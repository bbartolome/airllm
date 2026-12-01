---
id: BMX-21
unit: units/BMX-21-real-pack-cpu-smoke.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: 8f37c92
status: draft
---

# BMX-21 — Plan: real-pack CPU smoke

This plan implements `units/BMX-21-real-pack-cpu-smoke.md`. It adds one test file, `air_llm/tests/test_bonsai_real_pack_smoke.py`, and a `## Result` section to the unit file. It changes no product code, no script and no other file. It is based on HEAD `8f37c92` with a clean tree (`git status --short` was empty at planning).

Criterion 1 is a full 64-layer forward on the real pack, and criterion 3 asks for that run's report or a recorded reason for not running it. The planning rules forbid a full forward in this container, so this plan does not run one. It gives the tests this container can run, and it raises the rest as open point OP-1 for the Navigator.

Findings first. Each is settled in sections 1 to 8.

1. **Criteria 1 and 3 cannot be tested here.** The full run would need about 2 GB (A-1), and the container had 984 MB available at planning out of 3916 MB (C-4). Criterion 3 needs either that run or a recorded reason. The reason recorded here is the planning rule, not a host limit (OP-1).
2. **A component test the container can run.** Five test cases, one per component (`embed`, `layers.0`, `layers.3`, `norm`, `lm_head`). Each reads only its component, in its own child process, and skips when the pack is missing or a component is above 512 MiB. No existing test loads `embed`, `norm` or `lm_head` of the real pack, and no test runs a decode step on real layer weights (C-6).
3. **Criterion 2 makes the component tests opt-in too.** Criterion 2 requires the whole module to be reported as skipped without the variable. So the component tests run only with `BONSAI_REAL_SMOKE=1` (OP-7).
4. **"Every logit of `first_step_top` is finite" checks only the top 10 values.** `_top` in `scripts/bonsai_check.py` sorts `-logits`, and NaN sorts last (C-7, probe). A NaN elsewhere in the 248,320 logits cannot appear in `first_step_top`. The component test checks every logit of `lm_head` for one token. The criterion keeps its text (OP-5).
5. **The tiny pack cannot be a green dry run of criterion 1.** Its vocabulary has six words and two special ids (C-8), so random greedy ids decode to an empty string and the text assertion fails for a reason unrelated to the real pack (A-5). No dry run on the tiny pack is planned.
6. **The module's testing rule conflicts with criterion 1.** `modules/bonsai-mlx.md` line 310 says each `linux-local (pack)` test case reads at most one component. Criterion 1 reads all 67 through the script. The unit text governs this one test (OP-6).
7. **The full run's time and memory are unmeasured.** The estimate is 28 to 40 minutes against the 3600 s timeout, and a peak of 1.6 to 2.0 GB against the 2800 MB bound (A-1). Both are for the Navigator to weigh (OP-1, OP-9).
8. **DAM-01 and the variable.** DAM-01 step 3 runs without `BONSAI_REAL_SMOKE`, so this module is skipped there. DAM-01 needs no change for BMX-21 to merge first (OP-8).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Two files only: the new test file and the `## Result` section of the unit file. | Unit "Files"; `units/README.md` "Unit file format" (a unit changes no other file) | CHECKED (read) |
| D2 | The module is skipped unless `BONSAI_REAL_SMOKE` is `1` and `real_pack_dir()` is not None. The variable's mark comes first in `pytestmark`, so the reason names `BONSAI_REAL_SMOKE` even when the pack is also absent. | Unit Scope 1 and Decisions 1; criterion 2; `air_llm/tests/bonsai_fixtures.py` lines 208 to 211 | Unit text. The order of the marks is a plan choice (O-7) |
| D3 | Full run: `sys.executable scripts/bonsai_check.py --pack <pack> --raw --prompt "The capital of France is" --max-new-tokens 4 --json <tmp>/smoke.json`, with `cwd` the repository root, timeout 3600 s, and `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`. | Unit Scope 2 | CHECKED: every flag exists in `build_parser` of `scripts/bonsai_check.py` |
| D4 | The full test asserts the list of criterion 1. The text is checked only for "non-empty when the ids are non-empty", as the criterion says. | Unit Decisions 2; criterion 1 | Unit text |
| D5 | `peak_rss_mb` is the child's peak. The script takes `ru_maxrss / 1024` on Linux and `/ 2**20` on darwin. | Unit Decisions 4; `scripts/bonsai_check.py` `_own_run` | CHECKED (read) |
| D6 | One test case per component. Each test case reads at most that component, and each runs in its own child process, so that the child's peak RSS is its own. | `modules/bonsai-mlx.md` line 310 (one component per test case) | The child process is a plan choice |
| D7 | The modules are built as `forward` builds them: `HadamardQuantizedEmbedding(hidden, vocab, packed_blocks["model.embed_tokens"])`; `BonsaiDecoderLayer(cfg, i)`; `nn.RMSNorm(hidden, eps=rms_norm_eps)`; `make_linear(packed_blocks, "lm_head", hidden, vocab)`. Each is loaded with `load_weights(..., strict=True)`. | `air_llm/airllm/bonsai_mlx/model.py` lines 66 to 110 (read); I5 | CHECKED (C-10) |
| D8 | Stored dtypes: packed `weight` U32; `scales` and `biases` F16; `signs` F32; every other tensor F32. The child asserts this for each key of its component. | `modules/bonsai-mlx.md` I1; V15 | CHECKED (V15; C-5 header read) |
| D9 | Size guard. The parent reads the safetensors header with `struct` and `json` (no mlx and no airllm import), sums the bytes of the component's keys, and skips when the sum is above 512 MiB. | Plan choice (O-2); real sizes in C-5 | Plan choice |
| D10 | Inputs are seeded random values, so these are checks of shape, dtype and finiteness and not a forward. `embed` gets the token id 0. A layer gets a float16 `(1, 1, 5120)` prefill, then one decode step with the returned state. `norm` and `lm_head` get float32 `(1, 1, 5120)`, as the residual stream is float32 after the first layer norm (module cross-cutting decision "Stored dtypes are kept"; V4). | Plan choice; the dtype flow of `model.py` and I5 | Plan choice |
| D11 | Child bound `peak_rss_mb < 2800`, the same bound as criterion 1. | Unit criterion 1 | Unit text |
| D12 | No write into the repository. The full run writes its JSON only under `tmp_path`. | `modules/bonsai-mlx.md` "Testing principles" (no write into the repository) | Module text |
| D13 | The module has no top-level `import airllm`. The children import it. So `conftest.py` does not ignore the file on macOS without MLX. | `air_llm/tests/conftest.py` lines 16 to 32 | CHECKED (read) |
| D14 | Exit status 0 is the success case of the script. Statuses 2 and 3 are failures. | `scripts/bonsai_check.py` docstring; `plans/BMX-20.md` D14 | CHECKED (read) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit.** `blocked_by` is `[BMX-20]`, which is done (`plans/BMX-20.md`, `status: done`). `parallel_with` is `[BMX-22]` (wave 8, `units/README.md` line 155). `unblocks` names DAM-01, and `units/DAM-01-apple-host-and-suite.md` line 8 has BMX-21 in its `blocked_by`.
- **C-2 Unit history.** `git log -- units/BMX-21-real-pack-cpu-smoke.md`: `e725026` (created) and `0dc4a50` (the `unblocks` line only). The unit has no change note and no `## Result` section yet. `plans/BMX-21.md` did not exist at planning.
- **C-3 Module and README.** `modules/bonsai-mlx.md` line 40 (the dependency graph) and line 310 (the testing principle). `units/README.md`: the tags at lines 74 to 80, the wave table at line 155, and the "Files that more than one unit changes" table at lines 163 to 181, which has no row for either file of this unit. The 3 GB figure appears in V14 and A5 (`units/README.md` lines 222 and 238) and in the unit's Why. It is not a stated container rule.
- **C-4 The container at planning.** `free -m`: total 3916 MB, available 984 MB, swap 4095 MB with 2050 MB used. `nproc`: 6, the six cores of A5. Other agents share the container, so these figures move.
- **C-5 Header of the real pack.** Read with `struct` and `json`; no tensor was read. The header is 303,102 bytes and holds 2390 tensors. Component sizes: `embed` 357,601,280 bytes (341.0 MiB); `lm_head` 357,601,280 bytes (341.0 MiB); `layers.0` 109,990,784 bytes (104.9 MiB, as V15); `layers.3` 104,933,376 bytes (100.1 MiB); `norm` 20,480 bytes. Stored dtypes: `language_model.model.embed_tokens.weight` U32 `[248320, 320]`; `language_model.lm_head.weight` U32 `[248320, 320]`; `language_model.model.norm.weight` F32 `[5120]`; `language_model.model.layers.0.linear_attn.in_proj_qkv.weight` U32 `[10240, 320]`. The 8.6 GB file was not loaded.
- **C-6 Real-pack tests that already exist** (grep of `real_pack_dir` and `BONSAI_PACK_DIR` in `air_llm/tests`): `test_bonsai_config.py` (`config.json` only); `test_bonsai_keymap.py` (header only); `test_bonsai_model_init.py` line 109 (construction, which reads the header); `test_bonsai_loader.py` line 114 (`layers.0`: bytes, dtypes, shapes); `test_bonsai_block.py` line 104 (`layers.0` and `layers.3`, strict load, prefill of 2 tokens). No test loads `embed`, `norm` or `lm_head` of the real pack, and no test runs a full forward on it.
- **C-7 `scripts/bonsai_check.py` at HEAD.** `_top` is `np.argsort(-row, kind="stable")[:n]`. `_own_run` sets `peak_rss_mb = ru_maxrss / 1024` on Linux. `main` returns 3 for a missing pack or a failed own run, 2 for a reference failure, 1 for a mismatch, and 0 otherwise. `--json` is written after the text report. Probe, first venv, `python -I -B`, NumPy 2.5.5: `argsort(-[nan, 1, 2, 3, 0.5], kind="stable")[:3]` gives `[3, 2, 1]`. NaN sorts last, so a NaN in the full vocabulary does not appear among the top N.
- **C-8 Tiny tokenizer** (`air_llm/tests/bonsai_fixtures.py` lines 162 to 171): the vocabulary is `<unk>` = 0, `a` to `e` = 1 to 5, `<|endoftext|>` = 248044, `<|im_end|>` = 248046.
- **C-9 Import chain.** `air_llm/airllm/__init__.py` lines 17 to 20 import `airllm_base` off darwin, and `airllm_base.py` line 8 is `import torch`. So each child imports torch, and its RSS counts in `peak_rss_mb`. The first venv has torch (`units/README.md`, "The Linux venv").
- **C-10 `model.py` lines 66 to 110, read.** `forward` builds the embedding, each layer, the norm and the head on every call, with `load_weights(..., strict=True)` and `mx.eval` after each, and calls `mx.clear_cache()` after the layers and after the head. The norm is `nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)` applied to `h[:, -1:, :]`.
- **C-11 `loader.py` `_check_arrays`** (called by `load`) already checks that signs are plus or minus one, that scales and biases are float16, and that packed weights are uint32. The component test adds the F32 tensors and the key set.
- **C-12 Downstream text.** DAM-01 line 8 (`blocked_by` includes BMX-21); line 39 (criterion: "The tests that read the real pack are not skipped and pass"); step 3 (`pytest tests -q -rs`, with no variable). DAM-02, DAM-03 and DAM-04 use `scripts/bonsai_check.py` from BMX-20 and no output of this unit (grep of `units/`).
- **C-13 CI.** MXP-06 runs `python -m pytest tests` with `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, with no pack and no variable (`units/MXP-06-ci-linux-workflow.md` lines 22 and 37).
- **C-14 BMX-22 and BMX-18.** BMX-22 does not mention the smoke, `BONSAI_REAL_SMOKE`, the pack's path or memory numbers, and its Out of scope excludes benchmarks and memory figures. BMX-18 names "BMX-21 on Linux" for the real pack in its Out of scope (`units/BMX-18-demo-gate.md` line 24). No overlap.
- **C-15 Other plans.** `plans/MXP-04.md` (`setup.py`) and `plans/MXP-08.md` (README) change no file of this plan. `plans/BMX-19.md` line 200 says "no file in common" with BMX-21. The latest DECISIONS entry unblocks BMX-19; that changes nothing here.
- **C-16 Names.** No unit or plan names `test_bonsai_real_pack_smoke.py` or `BONSAI_REAL_SMOKE` (grep of `units/`, `plans/`, `modules/`, `docs/`, `air_llm/`).
- **C-17 Decision log.** `plans/DECISIONS.md` names this unit only in the usage-limit line. The orchestrator policy (line 59) says DAM units never run in the container and never block a code unit.

### 2.2 Assumed (not run)

- **A-1 The full run.** It finishes in under 3600 s and below 2800 MB. Basis: the unit's A5 (about 7 to 10 min for the prefill, a similar time per decode step, 3 decode steps for 4 tokens, so 28 to 40 min), and V14 (1.56 GB probe peak, before torch was imported in the child). Not run here.
- **A-2 Component child peak.** About twice the component's size (mmap pages touched plus the MLX copy), plus torch and mlx: about 0.8 to 1.0 GB for `lm_head`. The implementer measures it in step 3.
- **A-3** `safe_open(..., framework="mlx").get_tensor` touches only that tensor's pages (unit A4). Not run.
- **A-4** On random input, the real `embed`, `norm` and `lm_head` give finite outputs. Not run; step 3 checks it.
- **A-5** Random greedy ids on the tiny pack are not in its vocabulary, so its `generated_text` is empty (inferred from C-8 and V12). Not run.
- **A-6** The first generated token for "The capital of France is" on the real pack is not EOS, and it decodes to a non-empty string (the unit's expectation; the test asserts `>= 1`). Not run.
- **A-7** `mx.clear_cache` exists in mlx 0.32.5. It is used by merged code (`model.py`), and that code's suite ran it; no probe in this plan.

## 3. Files to change

Exactly two files.

1. `air_llm/tests/test_bonsai_real_pack_smoke.py` (new). Procedure steps 1 to 3.
2. `units/BMX-21-real-pack-cpu-smoke.md`: a new `## Result` section appended after `## Files`, and nothing else in the file. Procedure step 6.

Not changed: everything under `air_llm/airllm/`; `scripts/bonsai_check.py` (BMX-20, done, only called); `air_llm/tests/conftest.py` and `bonsai_fixtures.py` (read only); every other unit and module file; `README.md`; `plans/DECISIONS.md` (the orchestrator writes it). This plan file is committed by the orchestrator.

## 4. Procedure

The implementer uses `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, the check command `T` of `units/README.md` from `air_llm/`, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

**Never in this container:**
- (a) `test_real_pack_cpu_smoke`, the full run;
- (b) any run of the module with `BONSAI_REAL_SMOKE=1` that does not select the component tests by node id;
- (c) `scripts/bonsai_check.py` on the real pack;
- (d) the full test with `BONSAI_PACK_DIR` set to the tiny pack, as a stand-in (A-5).

**Step 0. Baseline.** `git status --short` must show nothing that the unit does not own. `T tests -rs` with the default environment: record passed, failed and skipped. The default run already reads the real pack in five other tests (C-6), so the count is a baseline only.

**Step 1. Write the test file** (section 5 gives the tests). Imports: `json`, `math`, `os`, `struct`, `subprocess`, `sys`, `pathlib.Path`, `pytest`, and `from .bonsai_fixtures import real_pack_dir`. No top-level `airllm` import (D13). The module-level `pytestmark` is a list of two `skipif` marks in this order: the variable (reason: `BONSAI_REAL_SMOKE` is not 1, opt-in), then `real_pack_dir() is None` (reason: real Bonsai pack not present, set `BONSAI_PACK_DIR`). Constants: `REPO = Path(__file__).resolve().parents[2]`, `SCRIPT = REPO / "scripts" / "bonsai_check.py"`, `COMPONENTS = ["embed", "layers.0", "layers.3", "norm", "lm_head"]`, `MAX_COMPONENT_MIB = 512`, `PEAK_LIMIT_MB = 2800`.

**Step 2. Skip checks** (here, no weights are read):
- (a) `T tests/test_bonsai_real_pack_smoke.py -rs` with the variable unset: 6 skipped, and the reason names `BONSAI_REAL_SMOKE`. This is criterion 2.
- (b) `BONSAI_REAL_SMOKE=1 BONSAI_PACK_DIR=/nonexistent T tests/test_bonsai_real_pack_smoke.py -rs`: 6 skipped, and the reason names `BONSAI_PACK_DIR`.

**Step 3. Component run** (only after the memory check). Run `free -m`. Continue only when `available` is at least 1500 MB (OP-3). Otherwise record the figures in `## Result` and skip this step. Then: `BONSAI_REAL_SMOKE=1 T tests/test_bonsai_real_pack_smoke.py::test_real_pack_component_one_at_a_time -rs`, expecting 5 passed. Record each child's `peak_rss_mb` and its time. Run `free -m` again afterwards.

**Step 4. Read, do not run, criterion 1.** `grep -n "def test_real_pack_cpu_smoke" air_llm/tests/test_bonsai_real_pack_smoke.py`, then read its body against the list of criterion 1 (exit status, `prompt_token_count`, the id count, finiteness of `first_step_top`, text, `peak_rss_mb`). The full test is not executed (OP-1).

**Step 5. Full suite.** `T tests -rs` with the default environment: passed and failed unchanged from step 0; skipped up by 6.

**Step 6. `## Result`.** Append to `units/BMX-21-real-pack-cpu-smoke.md` a `## Result` section holding:
- the date and the host: the Linux container (`nproc`, the `free -m` figures of step 3, swap);
- the component table: component, `peak_rss_mb`, seconds, or the reason step 3 was skipped;
- criterion 1: "not run in this container" and the reason from OP-1;
- criterion 3: this recorded reason.
If criterion 1 is run later, on a host the Navigator names, the section gets that run's JSON report and its decoded text instead.

**Step 7. Tree check.** `git status --short` shows exactly `?? air_llm/tests/test_bonsai_real_pack_smoke.py` and ` M units/BMX-21-real-pack-cpu-smoke.md`. No `__pycache__` file changed (`PYTHONDONTWRITEBYTECODE=1`). The pack's files are unchanged.

## 5. One test for each acceptance criterion

All tests are `linux-local` or `linux-local (pack)` as tagged, and all live in `air_llm/tests/test_bonsai_real_pack_smoke.py`.

| # | Criterion (unit) | Tag | Test | Runs in this container? | Expected here |
|---|---|---|---|---|---|
| C1 | Full run: exit 0; `prompt_token_count >= 1`; `1 <= len(generated_ids) <= 4`; every logit of `first_step_top` finite; text non-empty when ids are non-empty; `peak_rss_mb < 2800` | `linux-local (pack)` | `test_real_pack_cpu_smoke(tmp_path)`: subprocess of the script (D3), timeout 3600 s; checks the return code (with the stderr tail in the message), then the JSON | No (OP-1). The test is written and read (step 4) | Not run |
| C2 | Without the variable, the module is skipped with a reason that names `BONSAI_REAL_SMOKE` | `linux-local` | The first `skipif` mark of `pytestmark` | Yes (step 2a) | 6 skipped, the reason names `BONSAI_REAL_SMOKE` |
| C3 | `## Result` holds the report of one run, or the recorded reason | `linux-local (pack)` | No pytest test. Checked by reading the file (steps 4 and 6) | Partly | The reason, and the component numbers if step 3 ran |

**Added tests.** These are not criteria. They are the part of the opt-in pack check that this container can run (the planning rule).

- **X1** `test_real_pack_component_one_at_a_time[embed]`, `[layers.0]`, `[layers.3]`, `[norm]`, `[lm_head]`: five test cases, each reading one component. The parent computes the component's bytes from the header (D9) and skips when it is above 512 MiB. Otherwise it runs a child process, passing the path of `air_llm` as an argument, which:
  1. loads the component with `BonsaiWeights.open(pack, cfg).load(component)` and checks that its keys equal `index.keys_for(component)`;
  2. checks the dtypes of D8 for every array;
  3. builds the module as D7 does and loads it with `strict=True`;
  4. runs it on the input of D10: `embed` gives float16 `(1, 1, 5120)`; a layer gives a prefill and then a decode step (offset 1), each float16 `(1, 1, 5120)`; `norm` gives float32 `(1, 1, 5120)`; `lm_head` gives float32 `(1, 1, 248320)`, and every logit of it is finite;
  5. prints one JSON line with `peak_rss_mb` (D5 rule).
  The parent asserts a return code of 0 and `peak_rss_mb < 2800` (D11).
  Coverage gained (C-6): `embed`, `norm` and `lm_head` of the real pack, the decode step of the real layers, the full-vocabulary finiteness that criterion 1 cannot see (C-7), and the dtype table for all five components.

## 6. Agreement with the downstream units and the shared files

**Shared files: none.** This unit alone writes the new test file and the `## Result` section of its own unit file. So either merge order gives the same files. No other unit changes any file of this plan (C-1 to C-16).

| Unit | Relation | Agreement |
|---|---|---|
| DAM-01 (blocked by BMX-21, line 8) | Its step 3 runs `pytest tests -q -rs` without the variable. Its criterion at line 39 says "the tests that read the real pack are not skipped and pass" | BMX-21 merges before DAM-01 in every order, since DAM-01 waits for it. In DAM-01's default run this module is skipped by design. DAM-01 needs no change. Its criterion should be read as the default-run tests (OP-8). If the owner wants the smoke on the Mac, step 3 would add `BONSAI_REAL_SMOKE=1`; that change is for the orchestrator and is not made here |
| DAM-02, DAM-03, DAM-04 | Use `scripts/bonsai_check.py` (BMX-20), not this test or its result | No change; none of them depends on BMX-21 |
| BMX-22 (README, parallel) | No file in common. It does not mention the smoke | Either order is correct. The README must not cite this unit's `## Result` (its Out of scope excludes numbers) |
| MXP-06 (CI) | Runs `pytest tests` with no pack and no variable | The module is skipped on the runner, as the unit's Decisions 1 intend |
| BMX-18, BMX-19 | BMX-18 names BMX-21 for the real pack, as a non-goal. BMX-19 has no file in common | Consistent |

## 7. Review parts

One part: one test file and one `## Result` section.

The reviewer runs step 2 and, if step 3 ran, step 3. Then the reviewer checks:
- the variable's mark is first in `pytestmark`;
- there is no top-level `airllm` import;
- each child reads one component;
- nothing is written outside `tmp_path`;
- the full test is not run in the container (step 4 is a reading, not a run);
- the `## Result` gives the reason for criterion 1;
- `git status --short` matches step 7.

## 8. Open points

Each is settled by the simplest option, unless the Navigator says otherwise.

- **OP-1. Navigator decides (main point).** Criteria 1 and 3 need the full forward. The planning rule forbids it here, and the container could not hold it: about 2 GB needed (A-1) against 984 MB available (C-4). Options: (a) BMX-21 merges with criterion 2 and the component tests passing here, and criterion 1 is recorded as "not run in this container" with the reason in `## Result`; the full run is left to a host outside the container; (b) BMX-21 waits until someone runs criterion 1 on a host with the memory and time; (c) criterion 1 is run in the implementation run, with the Navigator's approval. Planner's pick: (a). BMX-21 gates nothing, and DAM-01 needs only its merge. The unit's escape clause ("not feasible on this host") does not fit exactly, because the reason is the planning rule. The Navigator should confirm the wording of the `## Result`.
- **OP-2. The 512 MiB component guard** (D9). The largest real component is 341.0 MiB (C-5), so the real pack runs every case. A component above the limit skips, and the reason gives its size.
- **OP-3. The 1500 MB memory check before step 3.** A procedure rule, not part of the test, because other agents share the container (C-4). The figure comes from A-2 (about 1 GB peak) plus a margin.
- **OP-4. No RAM guard in criterion 1's test.** With the variable set and the pack present, the full test runs on any host. The unit's text has no RAM guard. A guard could skip the full test below 8 GB of total RAM (`os.sysconf`), so that the container cannot run it by accident. Planner's pick: no guard, because the unit does not ask for one and step 4 forbids the run. The Navigator may add it.
- **OP-5. The "every logit of `first_step_top`" criterion covers the top 10 only** (C-7). The criterion keeps its text. X1 covers every logit of `lm_head`. A stronger check (an `all_finite` field in the report) would change the merged BMX-20 script, which needs a unit change. Not made here.
- **OP-6. The module's rule of one component per test case** (`modules/bonsai-mlx.md` line 310). Criterion 1 reads all components, through the script. The unit text governs that one test. The orchestrator may record the exception in the module. No file of this plan changes.
- **OP-7. The variable's gate covers X1 too.** Criterion 2 requires the whole module to be skipped, so X1 is not in the default suite. The alternative is a second test module, which is a new file and changes this unit's Files list. Planner's pick: one module.
- **OP-8. DAM-01 wording.** Its default run skips this module (C-12), so "the tests that read the real pack are not skipped" is true only for the other real-pack tests. The orchestrator may clarify DAM-01 or set `BONSAI_REAL_SMOKE=1` in its step 3. Not changed here.
- **OP-9. The 3600 s timeout.** Kept as the unit says. A timeout fails criterion 1, and the `## Result` then records the timeout, which is the unit's "not feasible" route (A-1).
- **OP-10. A dry run on the tiny pack.** Not used (A-5, section 4).

## 9. Summary of checked and assumed

Checked by reading, grep, `git`, a header-only read of the real pack's `model.safetensors` (no tensor read), and one NumPy probe with `python -I -B` in the first venv (C-7): the unit and its history (C-1, C-2); the module, the README and the wave and file tables (C-3); the container's memory and cores (C-4); the component sizes and dtypes from the header (C-5); the existing real-pack tests (C-6); the merged script and its sort (C-7); the tiny tokenizer (C-8); the import chain (C-9); `model.py` and `loader.py` (C-10, C-11); the downstream units and the CI workflow (C-12 to C-14); the other plans and the decision log (C-15 to C-17). Assumed and not run: the full run's time and memory (A-1); the child's peak (A-2); the mmap behaviour (A-3); the finiteness of the real components on random input (A-4); the tiny pack's empty text (A-5); the first token of the real pack (A-6); `mx.clear_cache` (A-7). No heavy test was run, and no weight was loaded while planning.
