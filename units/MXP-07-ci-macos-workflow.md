---
id: MXP-07
title: Add the macOS arm64 test workflow
module: mlx-platform
phase: phase:ci
milestone: M5
deferred: false
blocked_by: [MXP-01, MXP-02, MXP-03, MXP-04]
parallel_with: ["Bonsai MLX tiny pack fixture (BMX-02)", "Bonsai MLX package init with lazy exports (BMX-23)", "Llama MLX tiny Llama generate harness (LMX-01)", "Llama MLX rope_theta from rope_parameters (LMX-02)", "Llama MLX index order and ignore list (LMX-08)", "Mac torch compat base class requires safetensors (MTC-03)", MXP-06]
unblocks: ["Deferred Apple manual Apple host and test suite (DAM-01)", "Deferred Apple manual first CI runs (DAM-08)"]
---

# MXP-07 — macOS arm64 CI workflow

## Why
No test has ever run on Apple silicon (doc section 1; review section 2). P10 asks for a CI job on an arm64 macOS runner that runs the tests from `air_llm/`.

## Scope
- New `.github/workflows/tests-macos.yml`:
  - Triggers: `pull_request` and `push` to `main`.
  - One job on `macos-14`, Python 3.12.
  - Steps: checkout; setup-python; a step that fails unless `python -c "import platform; print(platform.machine())"` prints `arm64`; install the package list of `units/README.md` ("The Linux venv") without the `--extra-index-url` line (on macOS, `mlx[cpu]` resolves to `mlx` with its Metal backend, because the `cpu` extra is marked Linux-only); run `cd air_llm && python -m pytest tests -q -p no:cacheprovider` with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
  - A separate last step, `declared-dependencies`, proves P1 without touching the test environment: `python -m venv "$RUNNER_TEMP/p1"`, then `"$RUNNER_TEMP/p1/bin/pip" install ./air_llm`, then `"$RUNNER_TEMP/p1/bin/python" -c "import mlx.core, psutil, numpy"`.
  - `permissions: contents: read`.
- New test `air_llm/tests/test_ci_workflow_macos.py` that parses the file with `yaml.safe_load` (`pytest.importorskip("yaml")`).

## Out of scope
- The first run on GitHub (DAM-08). A run with the real pack (the pack is not in the repository).

## Decisions
- The tests run with the install procedure of `units/README.md`, the same as on Linux; `pip install -e air_llm` is not used anywhere (README rule).
- P1 is proven by the `declared-dependencies` step: a plain, non-editable `pip install ./air_llm` into a throwaway venv under `$RUNNER_TEMP` must bring `mlx` through the marker of MXP-04. This is why MXP-04 is a blocker. CHECKED: the `cpu` extra of `mlx` 0.32.5 is `mlx-cpu==0.32.5; platform_system == "Linux" and extra == "cpu"`, and `mlx-metal` is required on Darwin (PyPI metadata).
- ASSUMED (A10): the label `macos-14` is an arm64 runner. The arm64 step turns a wrong label into a clear failure.
- Torch comes from PyPI on macOS (no CPU index needed).

## Acceptance criteria
- [x] `linux-local` `T tests/test_ci_workflow_macos.py::test_macos_workflow_parses` loads the file and asserts: one job; `runs-on` starts with `macos-`; a step whose `run` contains `platform.machine()` and `arm64`; no `run` string contains `pip install -e`; a step whose `run` contains `python -m pytest tests`.
- [x] `linux-local` `T tests/test_ci_workflow_macos.py::test_declared_dependencies_step` asserts that one step's `run` contains `pip" install ./air_llm` or `pip install ./air_llm`, contains `RUNNER_TEMP`, contains `import mlx.core`, and does not list `mlx` as a package to install.

## Files
- `.github/workflows/tests-macos.yml` (new)
- `air_llm/tests/test_ci_workflow_macos.py` (new)
