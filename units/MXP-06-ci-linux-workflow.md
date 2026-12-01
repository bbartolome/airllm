---
id: MXP-06
title: Add the Linux test workflow with mlx[cpu]
module: mlx-platform
phase: phase:ci
milestone: M5
deferred: false
blocked_by: [MXP-01, MXP-02, MXP-03]
parallel_with: ["Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX package init with lazy exports (BMX-23)", "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Llama MLX index order and ignore list (LMX-08)", "Mac torch compat base class requires safetensors (MTC-03)", MXP-07]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Deferred Apple manual first CI runs (DAM-08)"]
---

# MXP-06 — Linux CI workflow

## Why
The repository has no test job; `.github/workflows/` holds only `release.yml` and `star-history.yml` (CHECKED with `ls`). P11 asks for a Linux test job. With `mlx[cpu]` the Linux job also runs the MLX and Bonsai tests (V1).

## Scope
- New `.github/workflows/tests-linux.yml`:
  - Triggers: `pull_request` and `push` to `main`.
  - One job on `ubuntu-latest`, Python 3.12.
  - Steps: checkout; setup-python; install exactly the package list of `units/README.md` ("The Linux venv"), including `"mlx[cpu]==0.32.5"` and the CPU index for torch; run `cd air_llm && python -m pytest tests -q -p no:cacheprovider` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
  - `permissions: contents: read`.
- New test `air_llm/tests/test_ci_workflow_linux.py` that parses the file with `yaml.safe_load` (`pytest.importorskip("yaml")`).

## Out of scope
- The macOS job (MXP-07). The first run on GitHub (DAM-08). Caching, matrices, coverage.

## Decisions
- A separate file, not a job in `release.yml`: the release workflow is environment-gated (CHECKED: its header comment, lines 11 to 13).
- The install list is the same as the local venv, so a green local run predicts a green CI run.
- The action versions are the ones `release.yml` already uses: `actions/checkout@v4` and `actions/setup-python@v5` (CHECKED: `release.yml` lines 29 and 31).
- ASSUMED (A10): `ubuntu-latest` has glibc 2.35 or later, which the `manylinux_2_35` wheels need.
- The test file is `tests/test_ci_workflow_linux.py`. MXP-07 has its own file, so the two units share nothing.

## Acceptance criteria
- [ ] `linux-local` `T tests/test_ci_workflow_linux.py::test_linux_workflow_parses` loads the file and asserts: one job; `runs-on` is `ubuntu-latest`; a step whose `run` contains `python -m pytest tests`; that step's `working-directory` is `air_llm` or its `run` contains `cd air_llm`; the env has `HF_HUB_OFFLINE` set to `1`.
- [ ] `linux-local` `T tests/test_ci_workflow_linux.py::test_linux_install_list_has_mlx_cpu` asserts that some `run` string contains `mlx[cpu]`.
- [ ] `linux-local` The exact test command of the workflow, copied into a shell with the venv's Python and the two offline variables, exits 0 (needs MXP-01, MXP-02, MXP-03 merged).

## Files
- `.github/workflows/tests-linux.yml` (new)
- `air_llm/tests/test_ci_workflow_linux.py` (new)
