---
id: DAM-08
title: First runs of the two CI workflows on GitHub
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: ["MLX platform Linux CI workflow (MXP-06)", "MLX platform macOS arm64 CI workflow (MXP-07)"]
parallel_with: [DAM-01, DAM-05]
unblocks: []
---

# DAM-08 — First CI runs

## Why
MXP-06 and MXP-07 add workflow files that were only parsed and replayed locally. Whether they run on GitHub's runners, and whether the suite is green on a real arm64 macOS runner, is only known after a push (P10, P11).

## Scope
1. Push the branch and open a pull request (the orchestrator or the repository owner does this; no agent pushes without being asked).
2. Read the two workflow runs.
3. Record for each: the runner image, the Python version, the mlx version, the test summary line, and the duration.

## Out of scope
- Fixing a red run: it becomes a finding for MXP-06, MXP-07 or the unit that owns the failing test.
- Branch protection and required checks.

## Decisions
- This unit has the tag `ci-remote`, not `apple-manual`: it needs GitHub, not a local Mac (decision OP9).
- ASSUMED (A10): `macos-14` is an arm64 runner. The workflow's own arm64 step fails fast when that is wrong; then the label is changed in a follow-up to the one GitHub documents for Apple silicon at that time.
- The macOS run doubles as an independent check of DAM-01 without the pack: the `linux-local (pack)` tests skip there.

## Acceptance criteria
- [ ] `ci-remote` The Linux workflow run is green; its summary line is recorded.
- [ ] `ci-remote` The macOS workflow run is green; the arm64 step printed `arm64`; its summary line is recorded.
- [ ] `ci-remote` In the macOS run, the tests in `test_bonsai_*.py` ran on the GPU device or the CPU device; which one is recorded (GitHub's macOS runners may not expose Metal).

## Files
- `units/DAM-08-first-ci-runs.md` (the `## Result` section only)
