---
id: DAM-02
title: "Real pack: first logits and first 20 tokens against mlx-vlm"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: [BMX-20, DAM-01]
parallel_with: [DAM-03, DAM-06, DAM-07, DAM-09, DAM-10]
unblocks: []
---

# DAM-02 — Bonsai output against mlx-vlm

## Why
The new class is correct only if its output on the real pack equals mlx-vlm's. Doc section 10: "Compare the first logits and the first 20 tokens with mlx-vlm for one prompt." Doc section 9, step 10. This is the deferred form of the M4 demo.

## Scope
On the Mac of DAM-01, with the real pack:
1. `python scripts/bonsai_check.py --prompt "Explain what a Hadamard transform is in one sentence." --max-new-tokens 20 --compare-mlx-vlm --json /tmp/bonsai-parity.json`
2. The same with `--raw --prompt "The capital of France is"`.
3. Run the M4 demo script of BMX-18, unchanged except for the pack path, the message content (`"What is the capital of France? Answer in one sentence."`) and the token limit: `200` in place of each `6` (the `max_new_tokens=6` argument and the `len(out) < 6` test of the stop line). It prints the class name, the ids, the decoded `text:` line and the stop line.
Record both JSON reports and the demo output in `## Result`.

## Out of scope
- Sampling (the comparison is greedy). Images. Fixing a mismatch.

## Decisions
- The tool is `scripts/bonsai_check.py` (BMX-20); its exit status is the verdict. Status 2 means mlx-vlm could not load the pack; then record the traceback, and compare by hand with the pack's own `quickstart.py` output for the same prompt.
- A mismatch is localized with the cache comparison of BMX-19's test design: compare layer outputs for layers 0 to 3 between the two sides. That work is a new code unit in Bonsai MLX, not part of this unit.
- The pass bar is the one BMX-20 owns: the script's exit status with its default `--logit-tol`. This unit states no number of its own. Record the observed `max_top_logit_diff`; when it is far below the default, propose a tighter default as a change to BMX-20.
- Both sides stop by the same EOS rule (BMX-20), so equal ids means equal up to the first EOS.

## Acceptance criteria
- [ ] `apple-manual` Step 1 exits with status 0: the first-step argmax is equal, the greedy tokens (20, or fewer when EOS comes first) are equal, and the reported logits agree within the script's bar.
- [ ] `apple-manual` Step 2 exits with status 0.
- [ ] `apple-manual` Step 3 prints `AirLLMBonsaiMlx`, a `text:` line with a readable answer that names Paris, and `stopped at EOS`.
- [ ] `apple-manual` The `## Result` section holds the two reports, the mlx and mlx-vlm versions, and the machine.

## Files
- `units/DAM-02-bonsai-output-vs-mlx-vlm.md` (the `## Result` section only)
