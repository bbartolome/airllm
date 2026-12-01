---
id: DAM-03
title: "Real pack: peak memory while decoding"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: ["Bonsai MLX check script (BMX-20)", DAM-01]
parallel_with: [DAM-02, DAM-04, DAM-06, DAM-07, DAM-09, DAM-10]
unblocks: []
---

# DAM-03 — Bonsai peak memory

## Why
Doc section 10, "Bonsai memory": read the peak memory while splitting and while decoding. The Bonsai class has no split (it reads the pack in place), so the open question is the peak while it decodes: is it close to one component (about 360 MB for the head) plus the cache, as the design intends (assumption A4), or does MLX keep more alive?

## Scope
On the Mac of DAM-01, with the real pack, one run at a time and no other heavy process:
1. `python scripts/bonsai_check.py --raw --prompt-tokens 16 --max-new-tokens 8 --json /tmp/mem-16.json`
2. `python scripts/bonsai_check.py --raw --prompt-tokens 2048 --max-new-tokens 8 --json /tmp/mem-2k.json`
3. For comparison, the resident peak of mlx-vlm for the same 16-token prompt (`/usr/bin/time -l python <pack>/quickstart.py "..."`, "maximum resident set size").
Record `peak_rss_mb` and `mlx_peak_memory_mb` of each report in `## Result`.

## Out of scope
- Reducing memory. A 16 GB machine if none is at hand: record the RAM of the machine used.

## Decisions
- Two numbers are recorded per run: the process peak RSS and MLX's own peak (`mx.get_peak_memory()`), because Metal memory is not all in the RSS.
- There is no pass or fail threshold from the doc. The provisional expectation, stated so that a surprise is visible: under 3 GB for the 16-token run and under 6 GB for the 2048-token run (the attention scores of 24 heads at 2K tokens are about 0.4 GB in float32, per attention layer, freed after each layer).
- When a number is above its expectation, the finding names the component with the largest growth (`scripts/bonsai_check.py` has no flag for this; construct the class directly with `AirLLMBonsaiMlx(pack, show_memory_util=True)` in a short script outside the repository and call `forward` once: BMX-14 prints the RSS per component).

## Acceptance criteria
- [ ] `apple-manual` Both runs exit with status 0 and their four numbers are recorded.
- [ ] `apple-manual` The mlx-vlm peak for the 16-token prompt is recorded next to them.
- [ ] `apple-manual` A one-line verdict is recorded: the peaks are within the expectations above, or a finding with the largest component is written.

## Files
- `units/DAM-03-bonsai-peak-memory.md` (the `## Result` section only)
