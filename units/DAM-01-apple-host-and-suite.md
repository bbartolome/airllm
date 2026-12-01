---
id: DAM-01
title: Apple silicon host check, install, and the test suite on Metal
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [BMX-17, BMX-19, BMX-21, BMX-22, BMX-24, LMX-06, LMX-08, MTC-08, MXP-06, MXP-07]
parallel_with: [DAM-05, DAM-08]
unblocks: [DAM-02, DAM-03, DAM-04, DAM-06, DAM-07, DAM-09, DAM-10]
---

# DAM-01 — Apple host and test suite

## Why
Nothing in this plan has run on Apple silicon (doc section 1; review section 2). Before any Bonsai or Llama measurement, the Mac host must be shown to be usable: the right machine, the package installed with its declared dependencies, and the test suite green on the Metal backend. Section 10 also asks for the MLX default float dtype.

## Scope
On an Apple silicon Mac that meets review section 7:
0. Closure check, before anything else: this unit is blocked by the terminal units of every code module (BMX-17, BMX-19, BMX-21, BMX-22, BMX-24; MXP-06, MXP-07; LMX-06, LMX-08; MTC-08). Walk `blocked_by` transitively from this unit and confirm that the closure holds all 49 code units (24 BMX, 8 MXP, 8 LMX, 9 MTC) and that each is merged. If a code unit was added since and is not in the closure, add its terminal unit to `blocked_by` first. (The planner's generator asserts the same on every change.)
1. Create the venv outside the worktree (`$HOME/.venvs/airllm-bonsai`) with the install procedure of `units/README.md` ("The Linux venv", without the `--extra-index-url` line), then `pip install /path/to/mlx-vlm`. Separately, to prove P1: `python -m venv /tmp/p1 && /tmp/p1/bin/pip install ./air_llm && /tmp/p1/bin/python -c "import mlx.core, psutil, numpy"`.
2. Run `python3 scripts/apple_silicon_check.py --collect --hash-pack --model-dir .models/Ternary-Bonsai-2.5-27B-mlx-2bit`.
3. Run `cd air_llm && PYTHONDONTWRITEBYTECODE=1 python -m pytest tests -q -p no:cacheprovider -rs`.
4. Run `python -c "import mlx.core as mx, mlx.nn as nn; print(mx.default_device(), mx.metal.is_available(), nn.Embedding(8,8).weight.dtype)"`.
5. Run, from `air_llm/`: `python -c "import airllm; print(airllm.AirLLMBonsaiMlx, airllm.AirLLMLlamaMlx, airllm.AutoModel)"`.
Record the outputs in a `## Result` section of this file.

## Out of scope
- Fixing failures. A failing test becomes a finding for the unit that owns the code.
- The real-pack run (DAM-02).

## Decisions
- `pip install -e air_llm` is not used (README rule). The tests run from `air_llm/` as on Linux. P1 (MXP-04) is proven by the non-editable install into the throwaway venv `/tmp/p1`, which must bring `mlx` without it being named.
- `apple_silicon_check.py` is read-only and loads no weights (review section 8; CHECKED: its docstring, lines 1 to 20, and its three options at lines 342 to 345). Note: for the pack, its gate check prints an `INFO` line (the pack has no `architectures` field, lines 290 to 307), and its `airllm.exports` check may print `WARN` once BMX-16 adds a third export (line 233). `INFO` and `WARN` do not change the exit status (line 363).
- ASSUMED (A2): the tests that pass on the CPU backend pass on Metal within the same tolerances.

## Acceptance criteria
- [ ] `apple-manual` Step 2 exits with status 0 (no `FAIL` line); the pack hashes match `files.json`.
- [ ] `apple-manual` Step 3 reports 0 failed. The parity test file of BMX-19 is not skipped (mlx-vlm is installed) and passes on Metal. The tests that read the real pack are not skipped and pass.
- [ ] `apple-manual` Step 4 prints the GPU device, `True`, and the default float dtype; the dtype is recorded (section 10, "MLX default float dtype").
- [ ] `apple-manual` Step 5 prints three classes (proves the darwin export of BMX-16 and the guard of MXP-05 on arm64).
- [ ] `apple-manual` The `/tmp/p1` command of step 1 exits with status 0 (proves P1).

## Files
- `units/DAM-01-apple-host-and-suite.md` (the `## Result` section only)
