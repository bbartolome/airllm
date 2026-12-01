---
id: BMX-24
title: Check that every lazy export of bonsai_mlx resolves to its submodule's object
module: bonsai-mlx
phase: phase:hardening
milestone: M5
deferred: false
blocked_by: [BMX-23, BMX-06]
parallel_with: [BMX-11, BMX-13, "Llama MLX generate input handling (LMX-05)"]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)"]
---

# BMX-24 — Every lazy export resolves to its submodule's object

Split from BMX-23 by revision on 2026-12-01. See plans/DECISIONS.md, BMX-23.

## Why
BMX-23 creates `air_llm/airllm/bonsai_mlx/__init__.py` with the lazy exports of all 32 names. This unit adds the test that, for each submodule file present, each name of the package is the object of its submodule. As a criterion of BMX-23, that test would fail on `feat/bonsai-mlx` between the merge of BMX-05 and the merge of BMX-06: `hadamard.py` then exists, but `HadamardQuantizedEmbedding` is not defined yet (BMX-05 creates the file with three names, BMX-06 appends the fourth). That breaks the rule that the whole suite has 0 failed after every merge (M1). Blocked by BMX-06, the test arrives only after `hadamard.py` is complete. Every other submodule is created with all its names by one unit (BMX-01, 03, 04, 07, 08, 09, 10, 11, 12, 13), so the skip by missing file is enough from then on.

## Scope
- Append the test `test_every_export_resolves_when_its_module_exists` to `air_llm/tests/test_bonsai_package_init.py` (BMX-23 creates the file, with the table `EXPECTED` and `PACKAGE_DIR` at module level). Add `import importlib` to the file's imports if it is not there.

## Out of scope
- `air_llm/airllm/bonsai_mlx/__init__.py` (BMX-23 only) and every submodule.
- The four tests of BMX-23 in the same file: not changed.

## Decisions
- The test imports each present submodule by its full name, `airllm.bonsai_mlx.<module>`, and compares by identity (`is`).
- Blocked by BMX-06 (the last unit that adds a name to an existing submodule), and by BMX-23 (the owner of the test file; a shared-file chain).

## Acceptance criteria
The test file of the criterion is `tests/test_bonsai_package_init.py`.
- [x] `linux-local` `::test_every_export_resolves_when_its_module_exists` loops over `_EXPORTS`; for each submodule file that exists in the package directory it asserts `getattr(airllm.bonsai_mlx, name)` is `getattr(<submodule>, name)`. Names whose file does not exist yet are skipped, so the test tightens as units merge.

## Files
- `air_llm/tests/test_bonsai_package_init.py`
