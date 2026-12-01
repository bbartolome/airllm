---
id: MTC-01
title: "Persister kind by request: ModelPersister.require and one backend per process"
module: mac-torch-compat
phase: phase:torch-route
milestone: M7
deferred: false
blocked_by: []
parallel_with: ["Llama MLX single-file split (LMX-07)", MTC-06, MTC-07, "MLX platform conftest and MLX test guards (MXP-01)", "MLX platform CUDA test skips (MXP-02)", "MLX platform offline AutoModel test (MXP-03)", "MLX platform setup.py dependencies (MXP-04)", "MLX platform arm64 import guard (MXP-05)", "MLX platform README Mac path (MXP-08)"]
unblocks: [MTC-03]
---

# MTC-01 — Persister kind and require

## Why
The persister is one process-wide object chosen by the platform alone: on darwin it is always `MlxModelPersister` (`air_llm/airllm/persist/model_persister.py` line 4 for the global, lines 11 to 30 for the choice; CHECKED). The torch base class loads its shards through that object (`air_llm/airllm/utils.py` line 456), so on macOS it would get MLX arrays and `.mlx.npz` names and fail (F1: "the persister returns MLX arrays, so the torch base class fails as written"). A torch route on macOS first needs a way to ask for the safetensors persister.

## Scope
- In `air_llm/airllm/persist/model_persister.py`:
  - A pure function `persister_kind_for(platform: str) -> str`: `"mlx"` for `"darwin"`, else `"safetensors"`.
  - `ModelPersister.get_model_persister()` keeps its behaviour, now written with `persister_kind_for(sys.platform)`.
  - A new classmethod `ModelPersister.require(kind: str)`: `kind` is `"mlx"` or `"safetensors"` (else `ValueError`). When no persister exists yet, create one of that kind and return it. When one of the same kind exists, return it. When one of the other kind exists, raise `RuntimeError` whose text says that one process can use one backend only, names both kinds, and says to start a new process.
  - Only the torch base class calls `require` (MTC-03), with `"safetensors"`. So the guarded order is: an MLX persister is active, then a torch class is created. The other order is **not guarded**: when a torch class has created the safetensors persister and `AirLLMLlamaMlx` is created afterwards in the same process, `AirLLMLlamaMlx` calls `get_model_persister()`, gets the safetensors persister, and fails later with an unclear error. That order is unsupported and documented (MTC-08); `airllm_llama_mlx.py` is not changed.
  - The kind of an existing persister is read from its class name: `MlxModelPersister` is kind `"mlx"`, `SafetensorModelPersister` is kind `"safetensors"`; any other class raises `RuntimeError` naming the class. This is the same name test as `utils.py` line 682 and `airllm_base.py` line 806 already do.
- New test `air_llm/tests/test_persister_require.py`.

## Out of scope
- Calling `require` from any model class (MTC-03). A persister per model object instead of per process (decision in **Decisions**). Any change to `MlxModelPersister` or `SafetensorModelPersister`.

## Decisions
- **Chosen option for the persister part of F1: fix, with one backend per process.** A per-object persister would be the full fix, but `utils.py` calls `ModelPersister.get_model_persister()` at six places (lines 456, 664, 682, 739, 814, 816; the import is at line 28; CHECKED) and `utils.py` belongs to LMX-07 and LMX-08. The process-wide rule needs no change there. Open point MTC-OP1.
- In the guarded order, mixing raises instead of swapping the object: an MLX model object that already exists would otherwise load safetensors shards on its next token.
- `get_model_persister()` does not call `require`; code that does not ask for a kind behaves as today. So the MLX Llama class, the Bonsai class (which uses no persister) and every existing test are unaffected. CHECKED: the existing split tests assign the global directly (`tests/test_kimi_k3_split.py` line 35).
- `"mlx"` imports `mlx_model_persister` lazily, as today (line 25).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_persister_require.py::test_kind_for_platform` asserts `"mlx"` for `"darwin"` and `"safetensors"` for `"linux"` and `"win32"`.
- [ ] `linux-local` `::test_require_creates` sets the global to `None` with `monkeypatch` and asserts `require("safetensors")` returns a `SafetensorModelPersister` and that a second call returns the same object.
- [ ] `linux-local` `::test_require_conflict_raises` sets the global to a `SafetensorModelPersister` and asserts `require("mlx")` raises `RuntimeError` whose text contains `mlx`, `safetensors` and `process`; the global is unchanged afterwards.
- [ ] `linux-local` `::test_require_mlx` (`pytest.importorskip("mlx.core")`) sets the global to `None` and asserts `require("mlx")` returns an `MlxModelPersister`.
- [ ] `linux-local` `::test_require_invalid_kind` asserts `ValueError` for `"torch"`.
- [ ] `linux-local` `::test_darwin_branch_of_get_model_persister` (`pytest.importorskip("mlx.core")`) sets the global to `None`, sets `sys.platform` to `"darwin"` with `monkeypatch.setattr` (no module is re-imported; the method reads the platform at call time, lines 17 to 21), and asserts `get_model_persister()` returns an `MlxModelPersister`.
- [ ] `linux-local` `::test_unknown_persister_class` sets the global to an object of another class and asserts `require("safetensors")` raises `RuntimeError` naming that class.
- [ ] `linux-local` `::test_get_model_persister_unchanged` sets the global to `None` and asserts `get_model_persister()` returns a `SafetensorModelPersister` on the Linux host.
- [ ] `linux-local` `T tests/test_kimi_k3_split.py tests/test_qwen3_8_split.py tests/test_check_space.py` still pass in the same run as this file.

## Files
- `air_llm/airllm/persist/model_persister.py`
- `air_llm/tests/test_persister_require.py` (new)
