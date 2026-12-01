---
id: LMX-02
unit: units/LMX-02-rope-theta-from-rope-parameters.md
module: llama-mlx
phase: phase:llama-fixes
milestone: M6
based_on: 827a022
status: planned
---

# LMX-02 — Plan: rope_theta from rope_parameters

This plan implements `units/LMX-02-rope-theta-from-rope-parameters.md`. It changes two files: `air_llm/airllm/airllm_llama_mlx.py` (one import, and the three statements in `get_model_args_from_config` that read `rope_theta`) and `air_llm/tests/test_mlx_rope_theta.py` (one import, five new test methods). No other file changes. The plan is `linux-local` only.

The main finding behind the unit: on transformers 5.24.1 (the version in the Linux venv) an `AutoConfig` object has no top-level `rope_theta` attribute. The value is only in `config.rope_parameters`. So the current code reads `None` for every checkpoint and uses 10000, including Llama 3 (500000). This was first found by LMX-01 (its C-9 and OP-a); this plan re-checked it by a probe (section 2.1, C-10).

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | When the top-level `rope_theta` is `None` or absent, read `config.rope_parameters["rope_theta"]`. `rope_parameters` may be a dict, `None` or absent; only a dict is read. | Unit LMX-02, Scope bullet 1; L1 (`docs/apple-silicon-limitations.md` line 124, "Read `rope_theta` from `rope_parameters` when the top-level value is missing") |
| D2 | When neither field gives a value: `warnings.warn` one `UserWarning` whose text contains `rope_theta`, and use 10000. | Unit LMX-02, Scope bullet 2 and AC 3 |
| D3 | The fallback is kept at 10000, with the warning. Nothing is raised. S2 says "keep the `rope_theta` fallback to 10000 when the top-level field is missing, and log a warning. Do not raise." The unit's `warnings.warn` is the warning; no `logging` call is added. | `plans/DECISIONS.md` S2 (lines 10 to 11); unit LMX-02, Decisions bullet 1; `air_llm/tests/test_mlx_rope_theta.py` lines 76 to 79 (pins 10000, still green) |
| D4 | The top-level value wins when both exist. The code reads `rope_parameters` only when the top-level value is `None`. | Unit LMX-02, Decisions bullet 2; test `test_top_level_wins` |
| D5 | Only the standard library `warnings` is used. No `mlx` attribute is used, so the mock path of `test_mlx_rope_theta.py` keeps working. | Unit LMX-02, Decisions bullet 3; `modules/llama-mlx.md` "Cross-cutting decisions" (mock path, line 54); mock at `test_mlx_rope_theta.py` lines 22 to 51 |
| D6 | `rope_scaling` (LMX-03), the head dimension (F5) and the bias flags (LMX-04) are out of scope. | Unit LMX-02, Out of scope |
| D7 | `rope_parameters` is read with `getattr` and `.get`, and never written. LMX-03 reads the same dict later (section 7). | Planner choice; LMX-03 Scope (`config.rope_parameters`) |
| D8 | `sanitize_config` (lines 46 to 47, the silent 10000) is left unchanged. Its only caller is line 71 of `get_model_args_from_config`, so after this change those two lines are not reached from that path. Removing them is not in the unit's Files list. | Planner choice (simplest; grep of `air_llm/`: `sanitize_config` is called only at line 71). See OP-4 |
| D9 | The new check is `isinstance(rope_parameters, dict)`. transformers 5.24.1 returns a `dict` (probe C-10). | Planner choice; probe C-10 |
| D10 | `warnings.warn(..., UserWarning, stacklevel=2)`, so the warning points at the caller. | Planner choice (no test depends on it) |
| D11 | New tests are `unittest` methods of `TestMlxRopeTheta`, in the file's style (`_base_config`, `assertEqual`). `warnings` is recorded with `catch_warnings(record=True)` and `simplefilter("always")`. | Existing file, lines 56 to 83; planner choice |
| D12 | Order and dependency: `blocked_by` is MXP-01 only, and MXP-01 is done (`plans/QUEUE.md` line 19). The unit is in wave 1 with the units in its `parallel_with` list, none of which shares its two files. | Unit LMX-02 front matter; `units/README.md` wave table (line 148) and "Files that more than one unit changes" (lines 176 and 177); `plans/DECISIONS.md` OP2 (lines 8 to 9) |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1** The unit file, read in full: front matter, Scope, Out of scope, Decisions, the five acceptance criteria, Files. The body has no revision note. Its git history (`a2a4339`, the Navigator commit) changed only `parallel_with`. Its `blocked_by` (MXP-01), `unblocks` (LMX-03) and `parallel_with` match wave 1 of `units/README.md` (line 148).
- **C-2** `modules/llama-mlx.md`, read in full: the chain (line 7 and graph lines 11 to 18), the mock-path rule (line 54), the testing principles (lines 59 to 63), and the out-of-scope list (lines 65 to 69).
- **C-3** `units/README.md`, read in full: phase `phase:llama-fixes` (line 133), wave 1 (line 148), the shared-file rows for `airllm_llama_mlx.py` (line 176: LMX-02, LMX-03, LMX-04, LMX-05, LMX-06, then MTC-09) and `test_mlx_rope_theta.py` (line 177: LMX-02, LMX-03, LMX-04). The test command T is at line 98.
- **C-4** `plans/DECISIONS.md`: S2 (lines 10 to 11) and OP2 (lines 8 to 9). Its header says only the orchestrator writes to it. No other entry names LMX-02.
- **C-5** Current `air_llm/airllm/airllm_llama_mlx.py`: line 5 `import gc` (the new `import warnings` goes after it); line 32 `rope_theta: float` in `ModelArgs`; lines 35 to 51 `sanitize_config`, with lines 46 to 47 `if "rope_theta" not in config: config["rope_theta"] = 10000`; lines 53 to 75 `get_model_args_from_config`: line 63 `params["rope_traditional"] = False`, lines 64 to 66 the comment, lines 67 to 69 `rope_theta = getattr(config, "rope_theta", None)` and the `if ... is not None` store, line 71 `sconfig = sanitize_config(params)`. Grep of `air_llm/`: `get_model_args_from_config` is called only at line 259 and `sanitize_config` only at line 71.
- **C-6** Current `air_llm/tests/test_mlx_rope_theta.py`: line 9 `import unittest` (the new `import warnings` goes after it); lines 22 to 51 the mock; line 53 the import of `get_model_args_from_config`; lines 56 to 67 `_base_config(**overrides)`, a `SimpleNamespace` with `hidden_size` 4096 and the other Llama 3 8B fields and no rope attribute; class `TestMlxRopeTheta` at line 70; tests at lines 71 to 83 (the last is `test_explicit_10000_stays_10000`, ending at line 83); `if __name__` at line 86. The mock provides only `mx.array`, `mx.ones`, `nn.Module`, `nn.Linear`, `nn.RoPE` (lines 30 to 45).
- **C-7** `air_llm/tests/mlx_llama_fixtures.py` line 20: `TINY_LLAMA_CONFIG` has a top-level `"rope_theta": 10000.0`. `air_llm/tests/test_mlx_llama_generate.py` has six tests (LMX-01) and none of them checks a warning.
- **C-8** No `pytest.ini`, `pyproject.toml`, `setup.cfg` or `tox.ini` at the repository root or in `air_llm/` (`ls`). So no `filterwarnings = error` applies; the existing 10000 test still passes when a warning is emitted.
- **C-9** transformers 5.24.1 source in `~/.venvs/airllm-bonsai/lib/python3.12/site-packages/transformers` (dist-info name checked): `standardize_rope_params` at `modeling_rope_utils.py` line 806, which moves a top-level `rope_theta` into `rope_parameters`; `rope_scaling` is a property that returns `rope_parameters` (`configuration_utils.py` lines 721 to 722); `LlamaConfig` takes `rope_parameters` as an argument (`models/llama/configuration_llama.py` line 79) and has no `rope_theta` attribute. `_compute_llama3_parameters` at `modeling_rope_utils.py` line 581.
- **C-10** Probe, run with the venv Python (3.12.3, `python -I`, from `/tmp`, configs in a temp directory under `/tmp`, nothing written in the repository). Each config is loaded with `AutoConfig.from_pretrained(dir, trust_remote_code=True)`, as the class does:

  | `config.json` (other fields as in the tiny Llama config) | top-level `rope_theta` attribute | `config.rope_parameters` | `config.rope_scaling` |
  |---|---|---|---|
  | no `rope_theta` key | absent | `{'rope_theta': 10000.0, 'rope_type': 'default'}` | same as `rope_parameters` |
  | top-level `rope_theta` 500000.0 | absent | `{'rope_theta': 500000.0, 'rope_type': 'default'}` | same |
  | `rope_parameters` with `rope_theta` 500000.0 | absent | `{'rope_type': 'default', 'rope_theta': 500000.0}` | same |
  | top-level 500000.0 and `rope_parameters` 10000.0 | absent | `{'rope_type': 'default', 'rope_theta': 10000.0}` | same |

  `type(config.rope_parameters)` is `dict`. What this shows:
  - The current code (line 67) reads `None` for all four rows and uses 10000. For a Llama 3 config that is the L1 bug.
  - With D1, the `rope_parameters` path returns the value for rows 2 and 3.
  - The "neither exists" warning cannot be reached through `AutoConfig` on 5.24.1: row 1 already holds 10000.0 from transformers (OP-1).
  - When both fields are present, transformers keeps the `rope_parameters` value and drops the top-level one (row 4; OP-2).
- **C-11** Downstream units that change `get_model_args_from_config` or the constructor of the same file: LMX-03 (Scope: `get_model_args_from_config` copies `config.rope_scaling`, or `config.rope_parameters` when `rope_type` is `llama3`), LMX-04 (Scope: copies `attention_bias` and `mlp_bias`), LMX-06 (Scope: `device` and `dtype` warnings and `compression` in the constructor), MTC-09 (Scope: one statement in the constructor, after LMX-06). Their units were read in full. No draft plan exists for LMX-03, LMX-04, LMX-05, LMX-06 or MTC-09 (`ls plans/`).
- **C-12** Other units and their files: MXP-06 (`.github/workflows/tests-linux.yml`, `air_llm/tests/test_ci_workflow_linux.py`) and MXP-07 (`.github/workflows/tests-macos.yml`, `air_llm/tests/test_ci_workflow_macos.py`) read from their Files sections. MXP-04 and MXP-08 mention `airllm_llama_mlx.py` only in text (line numbers). BMX-01 and BMX-07 plans mention `config.rope_parameters` for the Bonsai config only. None of these changes the two files of this plan. MXP-01 (done) changes `test_mlx_input_types.py`, not `test_mlx_rope_theta.py`.
- **C-13** The earlier plans for files of this unit: `plans/LMX-01.md` (done) C-9 and OP-a (the same finding, which C-10 confirms), and its section 7 (LMX-01 tests stay green with LMX-02 in either order). `plans/MXP-01.md` (done) line 262 (LMX-02 relies on the mock path, unchanged by MXP-01).
- **C-14** Docs, read: `docs/apple-silicon-limitations.md` row L1 (line 124): "The config for Llama 3.1 8B sets the top-level value, so this is not needed for that checkpoint." Section 5.4 (line 103): "`rope_theta` is read only from the top level of the config. Newer transformers versions store it in `rope_parameters`. Without it, the code uses 10000." `docs/apple-silicon-review.md` (lines 28 to 36): no `rope_theta` row; line 35 is about `rope_scaling` (LMX-03).
- **C-15** Tree state. `git rev-parse --short HEAD` was `1376069` at planning time and is `827a022` at review time; `git diff --stat 1376069 827a022` touches only `.github/workflows/tests-macos.yml`, `air_llm/tests/test_ci_workflow_macos.py`, `plans/BMX-22.md`, `plans/DECISIONS.md`, `plans/LMX-02.md`, `plans/MXP-07.md` and `units/MXP-07-ci-macos-workflow.md`, none of which this plan changes or depends on. At planning time: `git diff --stat 3481eb9 HEAD` touches none of the files this plan changes or reads (`plans/BMX-22.md`, `plans/DECISIONS.md` one line for MXP-07 and BMX-21 reviews). `git status --short` is empty at planning time.

### 2.2 Assumed (not run)

- **A-1** transformers 4.49 to 4.5x: `LlamaConfig` exposes a top-level `rope_theta`, so the first `getattr` returns it and the new branch is not reached. Not checked: the venv holds only 5.24.1, and this plan installs nothing.
- **A-2** `warnings.catch_warnings(record=True)` with `simplefilter("always")` records each `UserWarning` once per call. Standard library behaviour; the implementer's run decides.
- **A-3** `T tests/test_mlx_rope_theta.py --noconftest` imports `airllm_llama_mlx` under the mock today (3 passed, MXP-01 A-6; LMX-01 section 7). The planner did not run it.
- **A-4** Nothing in the test suite depends on a warning being absent from `get_model_args_from_config` on the Linux path. The planner did not run the suite. Step 4 checks it.
- **A-5** No test run was done by the planner. Every expected result in section 5 is from reading the code and the probe C-10.

## 3. Files to change

Exactly these two files. The implementer changes no other file. The orchestrator commits by path.

1. `air_llm/airllm/airllm_llama_mlx.py` (changed):
   - (a) one import, `import warnings`, inserted after line 5 (`import gc`);
   - (b) lines 67 to 69 (the three statements that read `rope_theta`) replaced by the block of step 2.
   - Not changed: lines 35 to 51 (`sanitize_config`, including its lines 46 to 47), `ModelArgs`, the constructor, `Attention`, and lines 63 to 66 (the comment is kept).
2. `air_llm/tests/test_mlx_rope_theta.py` (changed):
   - (a) one import, `import warnings`, inserted after line 9 (`import unittest`);
   - (b) five new methods inserted in `TestMlxRopeTheta` after line 83, so that they come before the blank lines and `if __name__`. The three existing tests are not changed.

Not changed: `air_llm/tests/mlx_llama_fixtures.py`, `air_llm/tests/test_mlx_llama_generate.py`, `air_llm/tests/conftest.py`, `plans/DECISIONS.md`, `units/`, `modules/`, `docs/`, `README.md`. This plan file, `plans/LMX-02.md`, is committed by the orchestrator.

## 4. Procedure

The implementer works in the worktree of `unit/LMX-02`, with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. T is `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -rs -p no:cacheprovider <path>` (the T of `units/README.md` line 98 plus `-rs`, which only prints skip reasons).

**Step 0. Baseline.** Run `T tests --deselect tests/test_automodel.py` and `T tests/test_mlx_rope_theta.py --noconftest`. Record the counts. Expected for the second: `3 passed`.

**Step 1. Add the tests first, and run them before the code change.** Insert after line 83 of `test_mlx_rope_theta.py`, with four spaces of indent inside the class:

```python
    def test_theta_from_rope_parameters(self):
        """transformers >= 5 keeps rope_theta only in rope_parameters (L1)."""
        args = get_model_args_from_config(
            _base_config(rope_parameters={"rope_theta": 500000, "rope_type": "default"})
        )
        self.assertEqual(args.rope_theta, 500000)

    def test_top_level_wins(self):
        args = get_model_args_from_config(
            _base_config(rope_theta=500000, rope_parameters={"rope_theta": 10000, "rope_type": "default"})
        )
        self.assertEqual(args.rope_theta, 500000)

    def test_missing_theta_warns(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            args = get_model_args_from_config(_base_config())
        user = [w for w in caught if issubclass(w.category, UserWarning)]
        self.assertEqual(len(user), 1)
        self.assertIn("rope_theta", str(user[0].message))
        self.assertEqual(args.rope_theta, 10000)

    def test_rope_parameters_without_theta_warns(self):
        """Not an acceptance criterion: covers the None and no-key cases of Scope bullet 1."""
        for rope_parameters in (None, {"rope_type": "default"}):
            with self.subTest(rope_parameters=rope_parameters):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    args = get_model_args_from_config(_base_config(rope_parameters=rope_parameters))
                user = [w for w in caught if issubclass(w.category, UserWarning)]
                self.assertEqual(len(user), 1)
                self.assertEqual(args.rope_theta, 10000)

    def test_no_warning_when_present(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_model_args_from_config(_base_config(rope_theta=500000))
        self.assertEqual([w for w in caught if issubclass(w.category, UserWarning)], [])
```

Add `import warnings` after line 9 in the same step (it is needed by the tests). Run `T tests/test_mlx_rope_theta.py --noconftest`. Expected before the code change:
- fails: `test_theta_from_rope_parameters` (10000, not 500000), `test_missing_theta_warns` (no warning), `test_rope_parameters_without_theta_warns` (no warning);
- passes, as regression guards: `test_top_level_wins`, `test_no_warning_when_present`, and the three existing tests.

Record this output in the report. If `test_top_level_wins` fails here, the test is wrong.

**Step 2. Change the code.** In `air_llm/airllm/airllm_llama_mlx.py`, add `import warnings` after line 5. Replace lines 67 to 69 (keep the comment on lines 64 to 66 above them) with:

```python
    rope_theta = getattr(config, "rope_theta", None)
    if rope_theta is None:
        # transformers >= 5 keeps rope_theta only in config.rope_parameters (L1)
        rope_parameters = getattr(config, "rope_parameters", None)
        if isinstance(rope_parameters, dict):
            rope_theta = rope_parameters.get("rope_theta")
    if rope_theta is None:
        warnings.warn(
            "rope_theta was not found in the config (neither the top level nor rope_parameters); using 10000",
            UserWarning,
            stacklevel=2,
        )
        rope_theta = 10000
    params["rope_theta"] = rope_theta
```

Leave line 71 (`sconfig = sanitize_config(params)`) and everything else as it is.

**Step 3. Green.** `T tests/test_mlx_rope_theta.py` (with the conftest) and `T tests/test_mlx_rope_theta.py --noconftest` must each give `8 passed`: the three existing tests and the five new ones. No skip.

**Step 4. Regression.** `T tests/test_mlx_llama_generate.py` gives `6 passed` (LMX-01 tests; their fixture writes a top-level 10000.0, so the new branch is not used and no warning is raised). `T tests --deselect tests/test_automodel.py` gives the Step 0 result plus 5 passed and no new failure.

**Step 5. One check, not committed.** Using the venv Python with `-I -B` from `/tmp`, with configs in a temp directory outside the repository, check through `AutoConfig` and `get_model_args_from_config`. `airllm` is not installed in the venv and `-I` ignores `PYTHONPATH` and the current directory, so the script first runs `sys.path.insert(0, "<worktree>/air_llm")` and then `from airllm.airllm_llama_mlx import get_model_args_from_config` (`-B` writes no `__pycache__`; this import was checked by the reviser against the main tree: it works and writes nothing):
- a config whose `rope_parameters` holds `rope_theta` 500000.0 and has no top-level key gives `args.rope_theta == 500000.0`, with no warning;
- a config with no `rope_theta` key at all gives `10000.0`, with no warning from this code (transformers already put 10000.0 in `rope_parameters`; OP-1);
- print `type(config.rope_parameters)`, which must be `dict` (OP-7).
Report the three results. Do not add this check to the repository.

**Step 6. Tree.** `git status --short` must show exactly:

```
 M air_llm/airllm/airllm_llama_mlx.py
 M air_llm/tests/test_mlx_rope_theta.py
```

The implementer does not commit. No `__pycache__` or `.pytest_cache` may appear (`PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider` are in T).

## 5. One test for each acceptance criterion

All tests are `linux-local`. Each row gives the state before and after Step 2.

| AC | Tag | Test | Before Step 2 | After Step 2 |
|---|---|---|---|---|
| AC1 | `linux-local` | `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_theta_from_rope_parameters` (new) | fails: 10000 is returned, 500000 expected | passes |
| AC2 | `linux-local` | `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_top_level_wins` (new) | passes (guard: the top-level value is read today) | passes |
| AC3 | `linux-local` | `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_missing_theta_warns` (new) | fails: no warning | passes: one `UserWarning` containing `rope_theta`, value 10000 |
| AC4 | `linux-local` | `T tests/test_mlx_rope_theta.py::TestMlxRopeTheta::test_no_warning_when_present` (new) | passes (guard: no warning today) | passes |
| AC5 | `linux-local` | `T tests/test_mlx_rope_theta.py` with the conftest, and `T tests/test_mlx_rope_theta.py --noconftest` | Step 0 baseline: 3 passed each (existing tests) | 8 passed each (after Step 1 and Step 2) |

The extra test `test_rope_parameters_without_theta_warns` is not an acceptance criterion. It covers the `None` and no-key cases that Scope bullet 1 names. It fails before Step 2 and passes after.

The existing test `test_missing_theta_falls_back_to_10000` (lines 76 to 79) pins 10000 and stays green: the warning does not change the value (S2).

## 6. Review parts

The plan is small, so it has one part.

**Part 1: rope_theta from `rope_parameters`, warning on the fallback.**
- Steps: Step 0 (baseline), Step 1 (tests, red run), Step 2 (code), Step 3 (green), Step 4 (regression), Step 5 (manual check, not committed), Step 6 (tree).
- Tests: AC1 to AC5 of section 5, plus the extra test.
- The reviewer checks that the diff adds one import to each file and changes only lines 67 to 69 of the source; that the new branch reads `rope_parameters` with `isinstance(..., dict)` and never writes to it; that `warnings` is the only new name; that the mock path has no new `mlx` use (`--noconftest` passes); and that the 10000 fallback and the warning happen together and nothing is raised.

## 7. Agreement with the other units

**Merge order.** The units that change `air_llm/airllm/airllm_llama_mlx.py` are LMX-02, LMX-03, LMX-04, LMX-05, LMX-06 and MTC-09. Each is a blocker of the next (`units/README.md` line 176), so LMX-02 is merged first. The units that change `air_llm/tests/test_mlx_rope_theta.py` are LMX-02, LMX-03 and LMX-04 (line 177), also in that order. The edits are made correct in either order as far as the text allows:
- the new code is anchored on content, not on line numbers: LMX-02 replaces the three statements that read `rope_theta` and changes no other statement of `get_model_args_from_config`, so a block that LMX-03 or LMX-04 inserts in the same function (before or after it) does not conflict with it;
- `sanitize_config` and the `sconfig = sanitize_config(params)` line are not touched by LMX-02;
- the new tests are methods added after `test_explicit_10000_stays_10000`; LMX-03 and LMX-04 add their own methods without changing these;
- the `import warnings` line: if a later unit (LMX-03 or LMX-06) lands first and adds `import warnings` itself, the second copy is removed by whichever unit merges second. The line is harmless if duplicated.

**LMX-03 (chain; `blocked_by` LMX-01 and LMX-02).** Its Scope says `get_model_args_from_config` copies `config.rope_scaling` when present, else `config.rope_parameters` when `rope_type` is `llama3`. On transformers 5.24.1 `config.rope_scaling` is the same dict as `rope_parameters` (C-10), and it always holds a `rope_theta` key and `rope_type` `default` for a plain checkpoint. So with a real `AutoConfig` on 5.24.1, "copies `config.rope_scaling` when present" copies a `default` dict for a plain checkpoint, not `None`. LMX-03's criterion `::test_rope_scaling_is_copied` uses a test double (`SimpleNamespace`) and is not affected, and its constructor branch acts only on `rope_type` `llama3`, so the result is plain RoPE either way; LMX-03's planner should still decide on `rope_type`, not on the presence of the dict. LMX-02 only reads that dict and does not change it, so LMX-03 sees the value that transformers stores. LMX-02's new tests set `rope_type` `default` or no `rope_parameters`, so LMX-03's warning for an unsupported `rope_type` is not raised by them, and `test_missing_theta_warns` keeps exactly one `UserWarning` in either merge order.

**LMX-04 (chain).** Adds `attention_bias` and `mlp_bias` copies to the same function. No overlap with LMX-02's three statements.

**LMX-05 (chain).** `generate` input handling and the `test_missing_max_new_tokens_raises_today` replacement. No overlap.

**LMX-06 (chain).** The constructor warnings for `device` and `dtype`, the `compression` check and the layer helper. It needs `warnings`, which LMX-02 has already imported (D5). LMX-06 must not add a second `import warnings` if LMX-02 is merged, and it must not change `get_model_args_from_config`.

**MTC-09 (chain, after LMX-06).** One statement in the constructor. No overlap with LMX-02.

**LMX-01 (done).** Its fixture writes a top-level `rope_theta` 10000.0. On 5.24.1 that gives `rope_parameters` 10000.0 (probe C-10, row 1 and row 2 with 10000.0), so the value is the same before and after LMX-02 and no warning is raised. Its six tests stay green (Step 4).

**LMX-07 (done), LMX-08 (wave 1, `utils.py`), MTC-03 (wave 1, `airllm_base.py`), BMX-02 (wave 1, `conftest.py` and the fixture), BMX-23 (wave 1, `bonsai_mlx/__init__.py`), MXP-06 and MXP-07 (wave 1, workflow files and their own tests).** No shared file with this plan (checked against their Files sections, C-12). They are the `parallel_with` units of LMX-02, and that list matches wave 1 of `units/README.md`.

**BMX units.** None reads or changes `airllm_llama_mlx.py` or `get_model_args_from_config`. BMX-01 and BMX-07 use `rope_parameters` for the Bonsai config through their own code.

**Docs (not changed here).** `docs/apple-silicon-limitations.md` line 124 (L1) says the Llama 3.1 8B config "sets the top-level value, so this is not needed for that checkpoint". Under transformers 5.24.1 the current code does not read that value (C-10 row 2), so the statement is wrong on that version; LMX-02 is the fix. The orchestrator may correct the doc; this unit does not change it (OP-5).

## 8. Open points

- **OP-1. The "neither exists" warning is not reached through `AutoConfig` on transformers 5.24.1.** Row 1 of C-10 shows that transformers puts 10000.0 in `rope_parameters` when the key is missing (the value the Llama 2 family uses). So a checkpoint without `rope_theta` gets 10000.0 from transformers and no warning from this code. The warning is reached only by objects with no `rope_parameters` (the `SimpleNamespace` of the tests, and transformers 4.x objects without the field). Decided: keep the unit's rule (simplest; the value is right for those checkpoints). Alternative, not chosen: read the raw `config.json` for the key and warn when it is absent. The owner may open that as a separate unit.
- **OP-2. Both fields present.** On 5.24.1 transformers keeps the `rope_parameters` value and drops the top-level one (C-10, row 4). So "the top-level value wins" (D4) is visible only to objects that keep both, that is, test doubles and transformers 4.x. Decided: keep D4 as the unit says. No code can see the dropped value through `AutoConfig`.
- **OP-3. transformers 4.49 to 4.5x are not checked here (A-1).** They were not installed and must not be installed by this plan. The new branch is a fallback and is not reached when the top-level attribute exists.
- **OP-4. `sanitize_config` lines 46 to 47 are no longer reached from `get_model_args_from_config`.** Left in place (D8): the unit's Files list does not include them, and removing them is a cleanup that LMX-06 could take. No other caller.
- **OP-5. Docs drift.** `docs/apple-silicon-limitations.md` line 124 (L1) and line 103 (section 5.4) describe the top-level-only reading as harmless for Llama 3.1 8B. On 5.24.1 it is not (C-10). The orchestrator may correct those lines after LMX-02 merges. This plan does not touch `docs/`.
- **OP-6. "log a warning" in S2 is implemented as `warnings.warn` (a `UserWarning`).** The unit's AC 3 asserts a `UserWarning`, and the module allows only the standard library's `warnings` (D5). Decided.
- **OP-7. `rope_parameters` type.** C-10 shows `dict`. Step 5 prints `type(config.rope_parameters)` again, and the reviewer checks it. If it is not a `dict` on the venv version, the `isinstance` check of D9 must change to `Mapping`.

## 9. Summary of checked and assumed

Checked (section 2.1): the unit, the module, the units README, DECISIONS S2 and OP2; the current code (lines 5, 32, 35 to 51, 53 to 75, call sites 71 and 259); the test file (lines 9, 22 to 51, 53 to 67, 70 to 86); the fixtures (line 20); the absence of any pytest warning filter; the transformers 5.24.1 source (lines 806, 721 to 722, 581 and `configuration_llama.py` line 79); a four-config `AutoConfig` probe of the rope fields (C-10); the downstream units LMX-03, LMX-04, LMX-06 and MTC-09 in full; the other units' Files sections (C-12); the docs rows (C-14); the tree state at `1376069` (C-15).

Assumed (section 2.2): transformers 4.49 to 4.5x layout (A-1), `catch_warnings` behaviour (A-2), the mock-path import (A-3), no effect on the rest of the suite (A-4), and that no test was run by the planner (A-5).
