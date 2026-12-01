---
id: BMX-21
unit: units/BMX-21-real-pack-cpu-smoke.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: 899b7f8
status: draft
---

# BMX-21 — Plan: real-pack CPU smoke

This plan implements `units/BMX-21-real-pack-cpu-smoke.md`. It adds one test file, `air_llm/tests/test_bonsai_real_pack_smoke.py`, and a `## Result` section to the unit file. It changes no product code, no script and no other file. It is based on HEAD `899b7f8` (the commits after `8f37c92` touch only `plans/BMX-19.md` and this plan).

Criterion 1 is a full 64-layer forward on the real pack, and criterion 3 asks for that run's report or a recorded reason for not running it. The planning rules forbid a full forward in this container, and the container's free memory is below the run's estimated peak (C-4). So this plan does not run one. It specifies the tests this container can run, and it raises the rest as open point OP-1 for the Navigator. **OP-1 is not decided in this plan.** The parts that depend on it are marked "only under OP-1 (a)".

Findings first. Each is settled in sections 1 to 8.

1. **Criteria 1 and 3 cannot be tested here.** The full run would need about 1.6 to 2.0 GB (A-1). The container had 984 MB available at planning and 1400 MB at revision, out of 3916 MB, with 2.0 to 2.4 GB of the 4 GB swap already used (C-4). Other agents share the container. Criterion 3 needs either that run or a recorded reason (OP-1).
2. **A component test the container can run, only under OP-1 (a).** Five test cases, one per component (`embed`, `layers.0`, `layers.3`, `norm`, `lm_head`). Each reads only its component, in its own child process, and skips when a component is above 512 MiB. No existing test loads `embed`, `norm` or `lm_head` of the real pack, and no test runs a decode step on real layer weights (C-6). These cases are not required by any criterion; they are written only if the Navigator picks OP-1 (a).
3. **Criterion 2 makes everything in the module opt-in.** Criterion 2 requires the whole module to be reported as skipped without the variable. So the skip is a module-level `pytest.skip(..., allow_module_level=True)`, and the component tests, when present, also run only with `BONSAI_REAL_SMOKE=1` (OP-7).
4. **"Every logit of `first_step_top` is finite" checks only the top 10 values.** `_top` in `scripts/bonsai_check.py` sorts `-logits`, and NaN sorts last (C-7, probe). A NaN elsewhere in the 248,320 logits cannot appear in `first_step_top`. The criterion keeps its text (OP-5).
5. **The tiny pack cannot be a green dry run of criterion 1.** Its vocabulary has six words and two special ids (C-8), so random greedy ids decode to an empty string and the text assertion fails for a reason unrelated to the real pack (A-5). No dry run on the tiny pack is planned.
6. **The module's testing rule conflicts with criterion 1.** `modules/bonsai-mlx.md` line 310 says each `linux-local (pack)` test case reads at most one component. Criterion 1 reads all 67 through the script. The unit text governs this one test (OP-6).
7. **The full run's time and memory are unmeasured.** The estimate is 28 to 40 minutes against the 3600 s timeout, and a peak of 1.6 to 2.0 GB against the 2800 MB bound (A-1). Both are for the Navigator to weigh (OP-1, OP-9).
8. **DAM-01 and the variable.** DAM-01 step 3 runs without `BONSAI_REAL_SMOKE`, so this module is skipped there. DAM-01 needs no change for BMX-21 to merge first (OP-8).
9. **The same real-pack command already has a deferred home.** DAM-02 step 2 runs `scripts/bonsai_check.py --raw --prompt "The capital of France is"` on the Mac (Metal, 20 tokens, compared with mlx-vlm), and DAM-03 step 1 records `peak_rss_mb` of a real-pack run. Neither runs the Linux CPU backend nor asserts the list of criterion 1 (C-12, OP-1).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Two files only: the new test file and the `## Result` section of the unit file. | Unit "Files"; `units/README.md` "Unit file format" (a unit changes no other file) | CHECKED (read) |
| D2 | The module is skipped unless `BONSAI_REAL_SMOKE` is `1` and `real_pack_dir()` is not None. Two module-level `pytest.skip(..., allow_module_level=True)` calls, right after the imports, in this order: the variable first, then the pack. So the reason names `BONSAI_REAL_SMOKE` even when the pack is also absent, and pytest reports one skip for the module file. | Unit Scope 1 ("the whole module is skipped") and Decisions 1; criterion 2 ("reports the module as skipped"); `air_llm/tests/bonsai_fixtures.py` lines 208 to 211 | Unit text. The order is a plan choice |
| D3 | Full run: `sys.executable scripts/bonsai_check.py --pack <pack> --raw --prompt "The capital of France is" --max-new-tokens 4 --json <tmp_path>/smoke.json`, with `cwd` the repository root, timeout 3600 s, and `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` added to a copy of `os.environ`. | Unit Scope 2 | CHECKED: every flag exists in `build_parser` of `scripts/bonsai_check.py` (lines 138 to 156) |
| D4 | The full test asserts the list of criterion 1. The text is checked only for "non-empty when the ids are non-empty", as the criterion says. | Unit Decisions 2; criterion 1 | Unit text |
| D5 | `peak_rss_mb` is the child's peak. The script takes `ru_maxrss / 1024` on Linux and `/ 2**20` on darwin. | Unit Decisions 4; `scripts/bonsai_check.py` lines 103 to 104 | CHECKED (read) |
| D6 | Only under OP-1 (a). One test case per component. Each test case reads at most that component, and each runs in its own child process, so that the child's peak RSS is its own. | `modules/bonsai-mlx.md` line 310 (one component per test case) | The child process is a plan choice |
| D7 | Only under OP-1 (a). The modules are built as `forward` builds them: `HadamardQuantizedEmbedding(hidden, vocab, cfg.packed_blocks["model.embed_tokens"])`; `BonsaiDecoderLayer(cfg, i)`; `nn.RMSNorm(hidden, eps=cfg.rms_norm_eps)`; `make_linear(cfg.packed_blocks, "lm_head", hidden, vocab)`. Each is loaded with `load_weights(list(weights.load(component).items()), strict=True)`. | `air_llm/airllm/bonsai_mlx/model.py` lines 77 to 104 (read) | CHECKED (C-10) |
| D8 | Only under OP-1 (a). Stored dtypes: packed `weight` U32; `scales` and `biases` F16; `signs` F32; every other tensor F32. The child asserts this for each key of its component. | `modules/bonsai-mlx.md` I1; V15 | CHECKED (V15; C-5 header read) |
| D9 | Only under OP-1 (a). Size guard. The parent reads the safetensors header with `struct` and `json` (no mlx and no airllm import), sums `data_offsets[1] - data_offsets[0]` over the keys that start with the component's prefix, and skips when the sum is above 512 MiB, with the size in the reason. Prefixes, as `keymap.py` lines 3 to 21: `language_model.model.embed_tokens.`, `language_model.model.layers.<i>.` (trailing dot), `language_model.model.norm.`, `language_model.lm_head.`. | Plan choice (OP-2); real sizes in C-5 | Plan choice |
| D10 | Only under OP-1 (a). Inputs are seeded random values (`mx.random.seed(0)`), so these are checks of shape, dtype and finiteness and not a forward. `embed` gets `mx.array([[0]])` and returns float16 `(1, 1, 5120)`. A layer gets a float16 `(1, 1, 5120)` prefill with state `None` and offset 0, then a float16 `(1, 1, 5120)` decode step with the returned state and offset 1; each returns float32 `(1, 1, 5120)`, because the residual adds a float32 branch (`test_bonsai_block.py` line 62; V4). `norm` gets float32 `(1, 1, 5120)` and returns float32. `lm_head` gets float32 `(1, 1, 5120)` and returns float32 `(1, 1, 248320)` (V3). | Plan choice; the dtype flow of `model.py`, `hadamard.py` lines 9 to 17 and `block.py` lines 37 to 43 | CHECKED (read); the outputs on real weights are A-4 |
| D11 | Only under OP-1 (a). Child bound `peak_rss_mb < 2800`, the same bound as criterion 1. | Unit criterion 1 | Unit text |
| D12 | No write into the repository. The full run writes its JSON only under `tmp_path`; the children run with `cwd=tmp_path`. | `modules/bonsai-mlx.md` "Testing principles" (no write into the repository) | Module text |
| D13 | The module has no top-level `import airllm` or `from ..airllm`. The children import it. So `conftest.py` does not ignore the file on macOS without MLX, and the module-level skip is what reports it. | `air_llm/tests/conftest.py` lines 16 to 32 (the regex `^(from|import)\s+(\.\.)?airllm`) | CHECKED (read) |
| D14 | Exit status 0 is the success case of the script. Statuses 1 to 3 are failures. | `scripts/bonsai_check.py` docstring lines 7 to 11; `plans/BMX-20.md` D14 | CHECKED (read) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit.** `blocked_by` is `[BMX-20]`, which is done (`plans/BMX-20.md`, `status: done`). `parallel_with` is `[BMX-22]` (wave 8, `units/README.md` line 155). `unblocks` names DAM-01, and `units/DAM-01-apple-host-and-suite.md` line 8 has BMX-21 in its `blocked_by`.
- **C-2 Unit history.** `git log -- units/BMX-21-real-pack-cpu-smoke.md`: `e725026` (created) and `0dc4a50` (the `unblocks` line only). The unit has no change note and no `## Result` section yet.
- **C-3 Module and README.** `modules/bonsai-mlx.md` line 40 (the dependency graph) and line 310 (the testing principle). `units/README.md`: the tags at lines 74 to 80, the wave table at line 155, and the "Files that more than one unit changes" table at lines 163 to 181, which has no row for either file of this unit. The 3 GB figure appears in V14 and A5 (`units/README.md` lines 222 and 238) and in the unit's Why. It is not a stated container rule.
- **C-4 The container's memory.** At planning, `free -m`: total 3916 MB, available 984 MB, swap 4095 MB with 2050 MB used. At revision, `/proc/meminfo`: `MemTotal` 4,010,616 kB (3916 MiB), `MemAvailable` 1,434,364 kB (1400 MiB), `SwapTotal` 4,194,300 kB, `SwapFree` 1,662,984 kB (2471 MiB of swap used). `nproc`: 6, the six cores of A5. Other agents share the container, so these figures move; both readings are below the full run's estimated peak (A-1).
- **C-5 Header of the real pack.** Read with `struct` and `json`; no tensor was read (re-checked at revision). The header is 303,102 bytes and holds 2390 tensors. Component sizes: `embed` 4 keys, 357,601,280 bytes (341.0 MiB); `lm_head` 4 keys, 357,601,280 bytes (341.0 MiB); `layers.0` 32 keys, 109,990,784 bytes (104.9 MiB, as V15); `layers.3` 32 keys, 104,933,376 bytes (100.1 MiB); `norm` 1 key, 20,480 bytes. Stored dtypes: U32, F16 and F32 in `embed`, `lm_head` and the layers; F32 only in `norm`. The 8.6 GB file was not loaded.
- **C-6 Real-pack tests that already exist** (grep of `real_pack_dir` and `BONSAI_PACK_DIR` in `air_llm/tests`): `test_bonsai_config.py` (`config.json` only); `test_bonsai_keymap.py` (header only); `test_bonsai_model_init.py` line 109 (construction, which reads the header); `test_bonsai_loader.py` line 114 (`layers.0`: bytes, dtypes, shapes); `test_bonsai_block.py` lines 100 to 115 (`layers.0` and `layers.3`, strict load, prefill of 2 tokens, finite output). No test loads `embed`, `norm` or `lm_head` of the real pack, and no test runs a full forward or a decode step on it.
- **C-7 `scripts/bonsai_check.py` at HEAD.** `_top` (lines 43 to 47) is `np.argsort(-row, kind="stable")[:n]` and returns `[token_id, logit]` pairs. `_own_run` sets `peak_rss_mb = ru_maxrss / 1024` on Linux. `main` returns 3 for a missing pack or a failed own run, 2 for a reference failure, 1 for a mismatch, and 0 otherwise; the report has `prompt_token_count`, `first_step_top`, `generated_ids`, `generated_text` and `peak_rss_mb`. `--json` is written after the text report. Probe at planning, first venv, `python -I -B`, NumPy 2.5.5: `argsort(-[nan, 1, 2, 3, 0.5], kind="stable")[:3]` gives `[3, 2, 1]`. NaN sorts last, so a NaN in the full vocabulary does not appear among the top N.
- **C-8 Tiny tokenizer** (`air_llm/tests/bonsai_fixtures.py` lines 162 to 171): the vocabulary is `<unk>` = 0, `a` to `e` = 1 to 5, `<|endoftext|>` = 248044, `<|im_end|>` = 248046.
- **C-9 Import chain.** `air_llm/airllm/__init__.py` lines 17 to 20 import `airllm_base` off darwin, and `airllm_base.py` line 8 is `import torch`. So each child imports torch, and its RSS counts in `peak_rss_mb`. `bonsai_fixtures.py` imports only the standard library, numpy and safetensors (its docstring, line 3).
- **C-10 `model.py` lines 66 to 110, read.** `forward` builds the embedding, each layer, the norm and the head on every call, with `load_weights(..., strict=True)` and `mx.eval` after each, and calls `mx.clear_cache()` after each layer and after the head. The norm is applied to `h[:, -1:, :]`. A layer is called as `layer(h, state, offset)` and returns `(h, new_state)` (`block.py` line 37).
- **C-11 `loader.py`.** `BonsaiWeights.open(pack_dir, config)` reads the header only; `load(component)` reads that component's keys with `safe_open(..., framework="mlx")` and calls `_check_arrays`, which already checks signs, float16 scales and biases, and uint32 packed weights. `weights.index.keys_for(component)` gives `{local: full}`.
- **C-12 Downstream text.** DAM-01 line 8 (`blocked_by` includes BMX-21); its criterion 2 ("The tests that read the real pack are not skipped and pass"); its step 3 (`pytest tests -q -rs`, with no variable). DAM-02 step 2 runs `scripts/bonsai_check.py` with `--raw --prompt "The capital of France is"` on Metal with `--compare-mlx-vlm`, and its criterion is exit status 0 with the report recorded. DAM-03 step 1 runs a 16-token `--raw` real-pack run and records `peak_rss_mb` and `mlx_peak_memory_mb`, with no pass threshold. DAM-04 records times. None of them uses the Linux CPU backend, this test, or this unit's `## Result`.
- **C-13 CI.** MXP-06 runs `python -m pytest tests` with `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE`, with no pack and no variable (`units/MXP-06-ci-linux-workflow.md` lines 22 and 37).
- **C-14 BMX-22 and BMX-18.** BMX-22 does not mention the smoke, `BONSAI_REAL_SMOKE`, the pack's path or memory numbers, and its Out of scope excludes benchmarks and memory figures. BMX-18 names "BMX-21 on Linux" for the real pack in its Out of scope (`units/BMX-18-demo-gate.md` line 24). No overlap.
- **C-15 Other plans.** The draft or open plans are `plans/BMX-19.md`, `plans/MXP-04.md` and `plans/MXP-08.md`. None changes a file of this plan; `plans/BMX-19.md` line 200 says "no file in common" with BMX-21. `plans/BMX-20.md` (done) line 151 lists exactly the flags and JSON keys this plan uses.
- **C-16 Names.** No unit, plan or module other than this unit and this plan names `test_bonsai_real_pack_smoke.py` or `BONSAI_REAL_SMOKE` (grep of `units/`, `plans/`, `modules/`). No test in `air_llm/tests` uses `pytestmark` or `allow_module_level` yet.
- **C-17 Decision log.** `plans/DECISIONS.md` names this unit only in the usage-limit line (line 101). The orchestrator policy says DAM units never run in the container and never block a code unit.

### 2.2 Assumed (not run)

- **A-1 The full run.** It finishes in under 3600 s and below 2800 MB. Basis: the unit's A5 (about 7 to 10 min for the prefill, a similar time per decode step, 3 decode steps for 4 tokens, so 28 to 40 min), and V14 (1.56 GB probe peak, before torch was imported in the child). Not run here.
- **A-2 Component child peak.** About twice the component's size (mmap pages touched plus the MLX copy), plus torch and mlx: about 0.8 to 1.0 GB for `lm_head`. Measured in step 3 only under OP-1 (a).
- **A-3** `safe_open(..., framework="mlx").get_tensor` touches only that tensor's pages (unit A4). Not run.
- **A-4** On random input, the real `embed`, layers, `norm` and `lm_head` give finite outputs. Not run; step 3 checks it under OP-1 (a).
- **A-5** Random greedy ids on the tiny pack are not in its vocabulary, so its `generated_text` is empty (inferred from C-8 and V12). Not run.
- **A-6** The first generated token for "The capital of France is" on the real pack is not EOS, and it decodes to a non-empty string (the unit's expectation; the test asserts `>= 1`). Not run.

## 3. Files to change

Exactly two files.

1. `air_llm/tests/test_bonsai_real_pack_smoke.py` (new). Procedure step 1.
2. `units/BMX-21-real-pack-cpu-smoke.md`: a new `## Result` section appended after `## Files`, and nothing else in the file. Procedure step 6.

Not changed: everything under `air_llm/airllm/`; `scripts/bonsai_check.py` (BMX-20, done, only called); `air_llm/tests/conftest.py` and `bonsai_fixtures.py` (read only); every other unit and module file; `README.md`; `plans/DECISIONS.md` (the orchestrator writes it). This plan file is committed by the orchestrator.

## 4. Procedure

The implementer uses `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`, the check command `T` of `units/README.md` from `air_llm/`, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`.

**Never in this container** (unless the Navigator's OP-1 decision says otherwise):
- (a) `test_real_pack_cpu_smoke`, the full run;
- (b) any run of the module with `BONSAI_REAL_SMOKE=1` that does not select the component tests by node id;
- (c) `scripts/bonsai_check.py` on the real pack;
- (d) the full test with `BONSAI_PACK_DIR` set to the tiny pack, as a stand-in (A-5).

**Step 0. Baseline.** `git status --short` must show nothing that the unit does not own. `T tests -rs` with the default environment: record passed, failed and skipped. The default run already reads the real pack in five other test files (C-6), so the count is a baseline only.

**Step 1. Write the test file** (section 5 gives the tests).
- Imports: `json`, `math`, `os`, `subprocess`, `sys`, `pathlib.Path`, `pytest`, and `from .bonsai_fixtures import real_pack_dir`; under OP-1 (a) also `struct`. No top-level `airllm` import (D13).
- Right after the imports, the two module-level skips of D2: `if os.environ.get("BONSAI_REAL_SMOKE") != "1": pytest.skip("BONSAI_REAL_SMOKE is not 1: the real-pack smoke is opt-in", allow_module_level=True)`, then `if real_pack_dir() is None: pytest.skip("real Bonsai pack not present (set BONSAI_PACK_DIR)", allow_module_level=True)`.
- Constants: `REPO = Path(__file__).resolve().parents[2]`, `SCRIPT = REPO / "scripts" / "bonsai_check.py"`, `PEAK_LIMIT_MB = 2800`, `TIMEOUT_S = 3600`; under OP-1 (a) also `COMPONENTS = ["embed", "layers.0", "layers.3", "norm", "lm_head"]` and `MAX_COMPONENT_MIB = 512`.
- `test_real_pack_cpu_smoke(tmp_path)` (C1 of section 5).
- Under OP-1 (a) only: `test_real_pack_component_one_at_a_time(component, tmp_path)`, parametrized over `COMPONENTS` (X1 of section 5), with the child code as a module string constant run by `sys.executable -c`.

**Step 2. Skip checks** (no weights are read):
- (a) `T tests/test_bonsai_real_pack_smoke.py -rs` with the variable unset: 1 skipped (the module), and the `-rs` line names `BONSAI_REAL_SMOKE`. This is criterion 2.
- (b) `BONSAI_REAL_SMOKE=1 BONSAI_PACK_DIR=/nonexistent T tests/test_bonsai_real_pack_smoke.py -rs`: 1 skipped, and the reason names `BONSAI_PACK_DIR`.
- (c) `BONSAI_REAL_SMOKE=1 T tests/test_bonsai_real_pack_smoke.py --collect-only -q`: lists `test_real_pack_cpu_smoke` (and the five X1 ids under OP-1 (a)). Collection reads no weight.

**Step 3. Component run, only under OP-1 (a)** (only after the memory check). Run `free -m`. Continue only when `available` is at least 1500 MB (OP-3). Otherwise record the figures in `## Result` and skip this step. Then: `BONSAI_REAL_SMOKE=1 T tests/test_bonsai_real_pack_smoke.py::test_real_pack_component_one_at_a_time -rs`, expecting 5 passed. Record each child's `peak_rss_mb` and its time. Run `free -m` again afterwards.

**Step 4. Read, do not run, criterion 1.** `grep -n "def test_real_pack_cpu_smoke" air_llm/tests/test_bonsai_real_pack_smoke.py`, then read its body against the list of criterion 1 (exit status, `prompt_token_count`, the id count, finiteness of `first_step_top`, text, `peak_rss_mb`). The full test is not executed here unless OP-1 says otherwise.

**Step 5. Full suite.** `T tests -rs` with the default environment: passed and failed unchanged from step 0; skipped up by 1 (this module).

**Step 6. `## Result`.** Append to `units/BMX-21-real-pack-cpu-smoke.md` a `## Result` section holding what the Navigator's OP-1 decision names. In every option it holds the date and the host: the Linux container (`nproc`, `MemTotal`, `MemAvailable` and swap from `/proc/meminfo` at the time). Under OP-1 (a) it also holds the component table (component, `peak_rss_mb`, seconds, or the reason step 3 was skipped) and, for criteria 1 and 3, the recorded reason the full run was not run. If criterion 1 is run, on any host, the section gets that run's JSON report and its decoded text instead.

**Step 7. Tree check.** `git status --short` shows exactly `?? air_llm/tests/test_bonsai_real_pack_smoke.py` and ` M units/BMX-21-real-pack-cpu-smoke.md` (plus files of other agents' units, which are not touched). No `__pycache__` file changed (`PYTHONDONTWRITEBYTECODE=1`). The pack's files are unchanged.

## 5. One test for each acceptance criterion

All tests live in `air_llm/tests/test_bonsai_real_pack_smoke.py`.

| # | Criterion (unit) | Tag | Test | Runs in this container? | Expected here |
|---|---|---|---|---|---|
| C1 | Full run: exit 0; `prompt_token_count >= 1`; `1 <= len(generated_ids) <= 4`; every logit of `first_step_top` finite; text non-empty when ids are non-empty; `peak_rss_mb < 2800` | `linux-local (pack)` | `test_real_pack_cpu_smoke(tmp_path)`: `subprocess.run` of the script (D3) with `capture_output=True, text=True, timeout=TIMEOUT_S`; asserts `returncode == 0` (the last 2000 characters of stderr in the message); loads `tmp_path / "smoke.json"`; asserts `report["prompt_token_count"] >= 1`, `1 <= len(report["generated_ids"]) <= 4`, `all(math.isfinite(v) for _, v in report["first_step_top"])`, `report["generated_text"] != ""` when `generated_ids` is non-empty, `report["peak_rss_mb"] < PEAK_LIMIT_MB` | No (OP-1). The test is written and read (step 4) | Not run |
| C2 | Without the variable, the module is skipped with a reason that names `BONSAI_REAL_SMOKE` | `linux-local` | The first module-level skip of D2 | Yes (step 2a) | 1 skipped; the `-rs` line names `BONSAI_REAL_SMOKE` |
| C3 | `## Result` holds the report of one run, or the recorded reason | `linux-local (pack)` | No pytest test. Checked by reading the file (step 6) | Depends on OP-1 | The content the OP-1 decision names |

**Added tests, only under OP-1 (a).** These are not criteria. They are written only if the Navigator picks OP-1 (a); otherwise they are left out (YAGNI) and `struct`, `COMPONENTS` and `MAX_COMPONENT_MIB` are not added.

- **X1** `test_real_pack_component_one_at_a_time[embed]`, `[layers.0]`, `[layers.3]`, `[norm]`, `[lm_head]`: five test cases, each reading one component. The parent computes the component's bytes from the header (D9) and skips when it is above 512 MiB. Otherwise it runs a child process (`sys.executable -c CHILD`, arguments: the path of `air_llm`, the pack, the component; `cwd=tmp_path`; `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`; timeout 600 s), which:
  1. puts the `air_llm` path first on `sys.path`, builds `cfg = load_bonsai_config(pack)` and `weights = BonsaiWeights.open(pack, cfg)`, loads the component with `weights.load(component)` and checks that its keys equal `weights.index.keys_for(component).keys()`;
  2. checks the dtypes of D8 for every array;
  3. builds the module as D7 does and loads it with `strict=True`;
  4. runs it on the input of D10 and checks the shapes and dtypes of D10, and that every output value is finite (for `lm_head`, all 248,320 logits);
  5. prints one JSON line with `peak_rss_mb` (D5 rule) and the elapsed seconds.
  The parent asserts a return code of 0 (stderr tail in the message) and `peak_rss_mb < 2800` (D11).
  Coverage gained (C-6): `embed`, `norm` and `lm_head` of the real pack, the decode step of the real layers, the full-vocabulary finiteness that criterion 1 cannot see (C-7), and the dtype table for all five components.

## 6. Agreement with the downstream units and the shared files

**Shared files: none.** This unit alone writes the new test file and the `## Result` section of its own unit file. So either merge order gives the same files. No other unit or draft plan changes any file of this plan (C-1 to C-16).

| Unit | Relation | Agreement |
|---|---|---|
| DAM-01 (blocked by BMX-21, line 8) | Its step 3 runs `pytest tests -q -rs` without the variable. Its criterion 2 says "the tests that read the real pack are not skipped and pass" | BMX-21 merges before DAM-01, since DAM-01 waits for it. In DAM-01's default run this module is skipped by design. DAM-01 needs no change for this plan. Its criterion is read as the default-run tests (OP-8). Whether DAM-01 should set `BONSAI_REAL_SMOKE=1` is part of OP-1 (b) |
| DAM-02, DAM-03, DAM-04 | Use `scripts/bonsai_check.py` (BMX-20) on Metal, not this test or its result. DAM-02 step 2 is the same command as criterion 1, with `--compare-mlx-vlm` and 20 tokens; DAM-03 records `peak_rss_mb` | No change; none of them depends on BMX-21. They do not cover the Linux CPU backend or the 2800 MB bound (OP-1) |
| BMX-22 (README, parallel) | No file in common. It does not mention the smoke | Either order is correct. The README must not cite this unit's `## Result` (its Out of scope excludes numbers) |
| MXP-06 (CI) | Runs `pytest tests` with no pack and no variable | The module is skipped on the runner, as the unit's Decisions 1 intend |
| BMX-18, BMX-19, BMX-20 | BMX-18 names BMX-21 for the real pack, as a non-goal. BMX-19 has no file in common. BMX-20's plan line 151 lists the flags and keys used here | Consistent |

## 7. Review parts

One part (Part 1): every step and every test of this plan.

- Steps: 0, 1, 2, 3 (only under OP-1 (a)), 4, 5, 6, 7.
- Tests: C1 `test_real_pack_cpu_smoke` (read, not run, unless OP-1 says otherwise); C2 the module-level skip; C3 the `## Result` section; X1 `test_real_pack_component_one_at_a_time` (only under OP-1 (a)).

The reviewer runs step 2 and, if step 3 ran, step 3. Then the reviewer checks:
- the variable's skip comes first, at module level, with `allow_module_level=True`;
- there is no top-level `airllm` import;
- C1 asserts each item of criterion 1 and nothing weaker;
- under OP-1 (a), each child reads one component, and the dtypes of D10 match;
- nothing is written outside `tmp_path`;
- the full test was not run in the container unless OP-1 allows it (step 4 is a reading, not a run);
- the `## Result` holds what OP-1 names;
- `git status --short` matches step 7.

## 8. Open points

OP-2 to OP-10 are settled by the option given, unless the Navigator says otherwise. OP-1 is open.

- **OP-1. Navigator decides (open, not settled by this plan).** Criteria 1 and 3 need a full 64-layer forward on the real pack. The planning rules forbid it in this container, and the container could not hold it reliably: about 1.6 to 2.0 GB needed (A-1) against 984 MB (planning) and 1400 MB (revision) available, out of 3916 MB, with 2.0 to 2.4 GB of swap in use and other agents running (C-4); the run would also take 28 to 40 minutes (A-1). The deferred units do not cover criterion 1 as written: DAM-02 step 2 runs the same command on Metal and DAM-03 records the peak, but neither runs the Linux CPU backend nor checks `peak_rss_mb < 2800` (C-12). Options:
  - (a) A local component-wise procedure: X1 and step 3 are written and run here; criterion 2 is ticked; `## Result` records the component table and the reason the full run was not run, which ticks criterion 3 by its "recorded reason" branch; criterion 1 stays unticked, and the unit is closed as "not feasible on this host" under the unit's A5 clause.
  - (b) The unit is complete with criterion 2 only: no X1; criteria 1 and 3 stay unticked and are left to a host with the memory (for example by adding `BONSAI_REAL_SMOKE=1` to a deferred DAM unit, which is not done here); `## Result` gets only the host and the reason.
  - (c) Criterion 1 is run in the implementation run, in this container, with the Navigator's explicit approval, after a `free -m` check; a failure or timeout is recorded in `## Result` (the unit's A5 route).
  Planner's recommendation: (a), because BMX-21 gates nothing and DAM-01 needs only its merge. The recommendation does not settle the point.
- **OP-2. The 512 MiB component guard** (D9, OP-1 (a) only). The largest real component is 341.0 MiB (C-5), so the real pack runs every case. A component above the limit skips, and the reason gives its size.
- **OP-3. The 1500 MB memory check before step 3** (OP-1 (a) only). A procedure rule, not part of the test, because other agents share the container (C-4). The figure comes from A-2 (about 1 GB peak) plus a margin.
- **OP-4. No RAM guard in criterion 1's test.** With the variable set and the pack present, the full test runs on any host. The unit's text has no RAM guard, so none is added; step 4 forbids the run here.
- **OP-5. The "every logit of `first_step_top`" criterion covers the top 10 only** (C-7). The criterion keeps its text. Under OP-1 (a), X1 covers every logit of `lm_head` on random input. A stronger check (an `all_finite` field in the report) would change the merged BMX-20 script, which needs a unit change. Not made here.
- **OP-6. The module's rule of one component per test case** (`modules/bonsai-mlx.md` line 310). Criterion 1 reads all components, through the script. The unit text governs that one test. No file of this plan changes.
- **OP-7. The variable's skip covers X1 too.** Criterion 2 requires the whole module to be skipped, so X1 is not in the default suite. The alternative is a second test module, which is a new file outside this unit's Files list. Settled: one module.
- **OP-8. DAM-01 wording.** Its default run skips this module (C-12), so "the tests that read the real pack are not skipped" holds for the other real-pack tests. Not changed here.
- **OP-9. The 3600 s timeout.** Kept as the unit says. A timeout fails criterion 1, and the `## Result` then records the timeout, which is the unit's "not feasible" route (A-1).
- **OP-10. A dry run on the tiny pack.** Not used (A-5, section 4).

## 9. Summary of checked and assumed

Checked by reading, grep, `git`, `/proc/meminfo` and `free`, a header-only read of the real pack's `model.safetensors` (no tensor read, at planning and at revision), and one NumPy probe with `python -I -B` in the first venv (C-7): the unit and its history (C-1, C-2); the module, the README and the wave and file tables (C-3); the container's memory and cores (C-4); the component sizes and dtypes from the header (C-5); the existing real-pack tests (C-6); the merged script and its sort (C-7); the tiny tokenizer (C-8); the import chain (C-9); `model.py`, `block.py`, `hadamard.py`, `keymap.py` and `loader.py` (C-10, C-11, D9, D10); the downstream units and the CI workflow (C-12 to C-14); the other plans and the decision log (C-15 to C-17). Assumed and not run: the full run's time and memory (A-1); the child's peak (A-2); the mmap behaviour (A-3); the finiteness of the real components on random input (A-4); the tiny pack's empty text (A-5); the first token of the real pack (A-6). No heavy test was run, and no weight was loaded while planning or revising.
