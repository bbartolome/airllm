## MLX platform

This module makes the MLX code testable and installable. It gives the test suite a base that runs on Linux with real MLX and without the network, declares the Mac dependencies, adds a clear error for Macs that are not arm64, adds the two CI workflow files, and corrects the README for the Mac path. Only MXP-01 is on the critical path to the Bonsai demo.

### Ordering

MXP-01, MXP-02, MXP-03, MXP-04, MXP-05 and MXP-08 have no blockers and change six different files. MXP-06 and MXP-07 add workflow files that run the suite, so they wait until the suite is green offline (MXP-01 to MXP-03); MXP-07 also waits for MXP-04, because the Mac job has a step that installs the package into a throwaway venv to prove its declared dependencies.

### Dependency graph

```
MXP-01 conftest: real MLX first, MLX tests on any OS, macOS-without-mlx guard (P7, P8)   ─┐
MXP-02 CUDA-only tests skip without CUDA (P6)                                            ├─ ══> phase:test-base (all three), M1
MXP-03 test_automodel offline, current class names (P8)                                 ─┘
MXP-04 setup.py: mlx marker, psutil, numpy (P1, P2, F6)   ─┐
MXP-05 arm64 guard at import (P4, F7)                     ─┴─ ══> phase:packaging
MXP-06 Linux test workflow (P11)        (needs 01, 02, 03)      ─┐
MXP-07 macOS arm64 test workflow (P10)  (needs 01, 02, 03, 04)  ─┴─ ══> phase:ci
MXP-08 README: Mac path corrections (P3, P5, P12, P13, P15, F5)        ══> phase:docs
```

### Parallelism

- MXP-01, MXP-02, MXP-03, MXP-04, MXP-05, MXP-08 in parallel from the start.
- MXP-06 and MXP-07 in parallel (two workflow files).
- `air_llm/airllm/__init__.py` is also changed by Bonsai MLX's BMX-16; the two changes are correct in either order (see `units/README.md`).
- `README.md` is also changed by BMX-22, which comes after MXP-08. MXP-08 writes no Bonsai text; BMX-22 owns every Bonsai mention.

### Cross-cutting decisions

- **Real MLX runs on Linux.** `pip install "mlx[cpu]"` gives a working `mlx.core` on Linux aarch64 and x86_64 (CHECKED, V1). The suite therefore tests MLX code on Linux with the CPU backend. Tests must not require Metal.
- **The mock in `tests/test_mlx_rope_theta.py` stays** (lines 22 to 51). It lets that file run where MLX is not installed. MXP-01 only makes sure the mock is never installed when the real MLX can be imported, because a mocked `mlx` in `sys.modules` breaks every later test that needs the real one (CHECKED, V17).
- **How tests run:** from `air_llm/`, with `python -m pytest`, without installing the package (see `units/README.md`, command **T**). Some test files import `airllm` by its absolute name and some by `..airllm`; both work in that setup (CHECKED, V13). Do not convert them.
- **No new test dependency** beyond `pytest`, `pyyaml` (MXP-06, MXP-07) and what `setup.py` declares.
- **`setup.py` marker** for MLX is exactly `sys_platform == "darwin" and platform_machine == "arm64"` (P1). Linux users install `mlx[cpu]` themselves; it is not declared for Linux.
- **CI files only.** The units add workflow files and prove that they parse and that their commands run locally. The first runs on GitHub are DAM-08.

### Testing principles

- A change to a test file is proved by running that file with **T** and by `git status --short` showing only the unit's files.
- Import-time behaviour that depends on the platform is tested through a pure helper that takes the platform and the machine as arguments. Tests never patch `sys.platform` globally and re-import the package.
- README changes are proved by `grep` commands given in the unit.

### Out of scope

- F1 (the PyTorch MPS route), F3 (compression on a Mac), F9 (LoRA on macOS), F10 (`inference_example.py`): handled by the Mac torch compat module (MTC-01 … MTC-08).
- A change to `requirements.txt`. P3 asks only for a note; MXP-08 adds it to the README.
- `README_ja.md` (P16).
