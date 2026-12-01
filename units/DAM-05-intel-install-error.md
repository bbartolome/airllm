---
id: DAM-05
title: "Intel Mac or Rosetta: install result and import error"
module: deferred-apple-manual
phase: phase:deferred
milestone: MD
deferred: true
blocked_by: ["MLX platform setup.py dependencies (MXP-04)", "MLX platform arm64 import guard (MXP-05)"]
parallel_with: [DAM-01, DAM-08]
unblocks: []
---

# DAM-05 — Intel install error

## Why
Doc section 10, "Error on Intel": confirm F7 on an Intel Mac. After MXP-04 and MXP-05, the install and the import must fail with a clear message instead of a bare `ModuleNotFoundError`.

## Scope
On an Intel Mac, or on Apple silicon with an x86_64 Python under Rosetta (`arch -x86_64 /usr/bin/python3 -m venv ...`):
1. `python -c "import platform; print(platform.machine())"` (must print `x86_64`).
2. In a throwaway venv outside the worktree: `pip install ./air_llm` (non-editable; `pip install -e` is not used, README rule). Record whether it succeeds and which packages fail to resolve (`torch`, `mlx`).
3. From `air_llm/`, with that venv's Python: `python -c "import airllm"`. Record the exception type and text.

## Out of scope
- Making Intel Macs work.

## Decisions
- A Rosetta Python is an accepted stand-in for an Intel Mac for step 3, because `platform.machine()` is `x86_64` in both (review section 7). For step 2 the two differ only in what pip finds for `torch`; record which host was used.
- Expected after MXP-04: pip does not try to install `mlx` (the marker is false on `x86_64`). Expected after MXP-05: the import raises `ImportError` naming Intel and Rosetta.

## Acceptance criteria
- [ ] `apple-manual` Step 3 raises `ImportError` whose text contains `Intel` and `Rosetta`; the text is recorded.
- [ ] `apple-manual` The pip result of step 2 is recorded, with the first resolver error if there is one (F7 says `torch` 2.4.0 has no macOS x86_64 wheel).

## Files
- `units/DAM-05-intel-install-error.md` (the `## Result` section only)
