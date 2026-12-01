---
id: DAM-04
title: "Real pack: prefill time for 2K tokens and decode time per token"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [BMX-20, DAM-01, DAM-03]
parallel_with: []
unblocks: []
---

# DAM-04 — Bonsai speed

## Why
Doc section 10: "Bonsai prefill speed — time prefill for 2K tokens" (confirms N4) and "Decode speed — time one decode step; measure SSD read speed". The plan ports the chunked GDN path and no Metal kernel (decision OP3), and it reloads every component for every token (OP4). Both choices are only acceptable if the measured speed is usable.

## Scope
On the Mac of DAM-01, with the real pack:
1. `python scripts/bonsai_check.py --raw --prompt-tokens 2048 --max-new-tokens 4 --json /tmp/speed-2k.json`
2. `python scripts/bonsai_check.py --raw --prompt-tokens 16 --max-new-tokens 16 --json /tmp/speed-16.json`
3. The same two prompts through mlx-vlm (`--compare-mlx-vlm` prints nothing about time; time the pack's `quickstart.py` or `mlx_vlm.generate` with `--verbose`).
4. The disk read speed: `dd if=<pack>/model.safetensors of=/dev/null bs=64m` on a cold cache (after a reboot or `sudo purge`).
Record `prefill_seconds`, `decode_seconds_per_token`, the mlx-vlm numbers and the disk speed in `## Result`.

DAM-03 is a blocker: both units measure on the same Mac, and a memory run beside a speed run spoils both.

## Out of scope
- Writing a Metal kernel, a resident mode or a prefetcher. Each is a possible follow-up unit; this unit only supplies the numbers for the decision.

## Decisions
- The decision rule for OP3, provisional: when the 2048-token prefill of the 48 GDN layers costs more than half of the total prefill time, propose a unit that ports the Metal kernel of `gated_delta.py` lines 17 to 252 and 298 to 356. The per-layer times come from a short script outside the repository that constructs `AirLLMBonsaiMlx(pack, show_memory_util=True)` (BMX-14 prints one line per component) and timestamps the lines, or from a profiler. `scripts/bonsai_check.py` reports totals only.
- The decision rule for OP4, provisional: when `decode_seconds_per_token` is more than 10 times the mlx-vlm value, propose a `keep_resident` option.
- Expectation for decode, stated so that a surprise is visible: one token reads about 7.67 GB of language weights (64 layers of about 0.11 GB, the embedding and the head of 0.36 GB each; V15) from the page cache or the SSD, so the floor is the read time of that amount.

## Acceptance criteria
- [ ] `apple-manual` The four numbers of steps 1 and 2, the two mlx-vlm numbers and the disk speed are recorded.
- [ ] `apple-manual` A verdict on OP3 and a verdict on OP4 are recorded, each as "keep" or "propose a unit", by the rules above.

## Files
- `units/DAM-04-bonsai-speed.md` (the `## Result` section only)
