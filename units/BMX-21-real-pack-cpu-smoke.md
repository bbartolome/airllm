---
id: BMX-21
title: Opt-in smoke run of the real pack on the Linux CPU backend
module: bonsai-mlx
phase: phase:hardening
milestone: M5
deferred: false
blocked_by: [BMX-20]
parallel_with: [BMX-22]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)"]
---

# BMX-21 — Real-pack CPU smoke

## Why
The real pack is on the planning host, and one component at a time fits in its 3 GB of RAM (CHECKED, V14: the largest components are about 360 MB; the probe peaked at 1.56 GB). So the full 64-layer forward can be tried on the Linux CPU backend, slowly. This is not a comparison with mlx-vlm (the reference needs the whole model in memory), but it finds real-pack problems that the tiny pack cannot show: a shape or dtype of the 27B pack that the code mishandles, a NaN from real weights, a memory peak, or output that is not text. It is opt-in and gates nothing.

## Scope
- New test `air_llm/tests/test_bonsai_real_pack_smoke.py`. The whole module is skipped unless the environment variable `BONSAI_REAL_SMOKE` is `1` and `real_pack_dir()` is not None.
- The test runs `scripts/bonsai_check.py --pack <real pack> --raw --prompt "The capital of France is" --max-new-tokens 4 --json <tmp>/smoke.json` in a subprocess with a timeout of 3600 s.
- Add a `## Result` section to this unit file with the date, the host (CPU count, RAM), the JSON report, and the decoded text.

## Out of scope
- Speed targets: the CPU backend is not the product target. Parity with mlx-vlm (DAM-02). Any code change: a failure here becomes a finding for the unit that owns the code.

## Decisions
- Opt-in by an environment variable, so the normal suite never spends minutes here and CI never needs the pack.
- `--raw` and a short factual prompt: the first tokens of a good model are then readable text (for example " Paris"), which a person can judge. The test itself does not assert the text, only that it is not empty.
- ASSUMED (A5): the run finishes within the timeout and under 3 GB. Estimate from V14: about 1 s per packed projection for 8 tokens, 6 or 7 projections per layer, 64 layers, so about 7 to 10 minutes for the prefill and a similar order per decode step. When the assumption is wrong, record the failure in `## Result` (time reached or memory error) and close the unit as "not feasible on this host"; that outcome does not block anything.
- The memory bound is on `peak_rss_mb` of the report, which is the child process's peak.

## Acceptance criteria
- [ ] `linux-local (pack)` `BONSAI_REAL_SMOKE=1 T tests/test_bonsai_real_pack_smoke.py::test_real_pack_cpu_smoke` asserts: exit status 0; `prompt_token_count >= 1`; `1 <= len(generated_ids) <= 4`; every logit of `first_step_top` is finite; `generated_text` is not empty when `generated_ids` is not empty; `peak_rss_mb < 2800`.
- [x] `linux-local` Without the variable, `T tests/test_bonsai_real_pack_smoke.py -rs` reports the module as skipped with a reason that names `BONSAI_REAL_SMOKE`.
- [x] `linux-local (pack)` The `## Result` section of this file holds the report of one run, or the recorded reason why the run was not feasible.

## Files
- `air_llm/tests/test_bonsai_real_pack_smoke.py` (new)
- `units/BMX-21-real-pack-cpu-smoke.md` (the `## Result` section only)

## Result

Date: 2026-12-01 (host read at 20:35 UTC).

No run was attempted. `test_real_pack_cpu_smoke` was not run with `BONSAI_REAL_SMOKE=1`, and `scripts/bonsai_check.py` was not run on the real pack. The reason: this container is too small for the full 27B forward pass, so it is forbidden here. The unit closes as "not feasible on this host" for criterion 1 under its A5 clause.

Host (Linux aarch64, read from `uname -sm` and `/proc/meminfo`):
- CPUs (`nproc`): 6
- `MemTotal`: 4,010,616 kB (about 3.9 GB)
- `MemAvailable`: 1,829,688 kB (about 1.8 GB), shared with other agents
- `SwapTotal`: 4,194,300 kB; `SwapFree`: 1,595,916 kB (about 2.5 GB of swap in use)

The time and memory estimates are unmeasured: about 28 to 40 min and a peak of 1.6 to 2.0 GB. The estimated peak (1.6 to 2.0 GB) exceeds the free RAM here (about 1.8 GB, shared with other agents), and the measured `MemAvailable` is below the guard's 2800 MiB, so the test would skip on this host; no run is made.

A run on a larger host can fill this section later with its JSON report and decoded text, without a contract change. No JSON report and no decoded text are recorded, since no run took place.
