---
id: DAM-07
title: "70B split: peak memory and time"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [DAM-01, "Llama MLX index order and ignore list (LMX-08)"]
parallel_with: [DAM-02, DAM-03, DAM-04, DAM-06, DAM-09, DAM-10]
unblocks: []
---

# DAM-07 — 70B split

## Why
Review section 6 leaves open the peak memory and the speed of a 70B split. LMX-07 changes the single-file split path and LMX-08 the index order; the sharded path is unchanged, but it reads each whole shard into RAM (`air_llm/airllm/utils.py` lines 781 and 799; doc section 5.1), which is the limit on a 16 GB or 32 GB Mac.

## Scope
On the Mac of DAM-01, with enough free disk (about twice the checkpoint):
1. Split a 70B Llama-style checkpoint (for example `meta-llama/Llama-3.3-70B-Instruct`) by constructing `AutoModel.from_pretrained(repo_id)`; measure with `/usr/bin/time -l`: wall time and maximum resident set size.
2. Split a single-file checkpoint of at least 8 GB the same way (proves LMX-07 on a real file).
3. Generate 2 tokens from the 70B model and record the time per token.

## Out of scope
- The Bonsai pack (no split). Reducing the shard memory of the sharded path.

## Decisions
- When no Mac with the disk space for a 70B model is at hand, run step 1 with the largest sharded checkpoint that fits, record its size, and mark the 70B point as still open.
- The free-space check does not enforce twice the size (doc section 5.2); check the disk by hand before the run.

## Acceptance criteria
- [ ] `apple-manual` The wall time and the peak RSS of the sharded split are recorded, with the checkpoint name, its size and the largest shard size.
- [ ] `apple-manual` The peak RSS of the single-file split is recorded and is below the file size (the whole file was not loaded).
- [ ] `apple-manual` The time per generated token is recorded.

## Files
- `units/DAM-07-llama-70b-split.md` (the `## Result` section only)
