---
id: BMX-16
title: Route prism_hadamard_qwen35 from AutoModel to the Bonsai class before the architecture check
module: bonsai-mlx
phase: phase:generation
milestone: M4
deferred: false
blocked_by: [BMX-13, "MLX platform arm64 import guard (MXP-05)"]
parallel_with: [BMX-14, BMX-17, "Llama MLX constructor checks and cleanup (LMX-06)"]
unblocks: [BMX-18, "Mac torch compat Torch class exports on macOS (MTC-02)", "Mac torch compat AutoModel torch backend (MTC-05)"]
---

# BMX-16 — AutoModel routing

## Why
`AutoModel.from_pretrained` cannot reach the Bonsai class (F11, F2). On macOS it reads the architecture with `AutoConfig` and raises for anything that is not Llama or Mistral (`air_llm/airllm/auto_model.py` lines 31 and 65 to 74, CHECKED). On Linux it also calls `AutoConfig` (lines 42 to 50, reached from line 76). For the pack, `AutoConfig` itself raises `ValueError` (CHECKED, V11), on both systems. B1: read the config before the architecture check and route `prism_hadamard_qwen35` to the new class.

## Scope
- `air_llm/airllm/auto_model.py`:
  - Import `read_raw_config` and `is_bonsai_config` from `.bonsai_mlx.config` at the top of the file.
  - A helper `_bonsai_class()` that imports `AirLLMBonsaiMlx` from `.bonsai_mlx.model` inside a `try`; on `ImportError` it raises `ImportError` with the text: the Bonsai pack needs MLX; install `mlx` on Apple silicon or `mlx[cpu]` on Linux.
  - **Local directory.** At the top of `from_pretrained`: when `pretrained_model_name_or_path` is a directory that holds a `config.json`, read it with `read_raw_config` (a JSON error or a read error counts as "not a Bonsai pack"). When `is_bonsai_config(raw)`, return `_bonsai_class()(pretrained_model_name_or_path, *inputs, **kwargs)`. No network call, no `AutoConfig`.
  - **Repo id.** Otherwise the existing code runs first, unchanged. Only the two architecture lookups are wrapped: `AutoModel.get_architecture(...)` at line 68 (macOS branch) and `AutoModel.get_module_class(...)` at line 76 (other systems). When the lookup raises an exception `original`: try `huggingface_hub.hf_hub_download(repo_id, "config.json", token=kwargs.get("hf_token"))` and parse the file; when that gives a Bonsai config, return the Bonsai class as above; when the download or the parse fails, or the config is not a Bonsai config, re-raise `original`.
  - Nothing else changes: `MLX_ARCHITECTURES`, `ARCH_OVERRIDES`, `get_architecture`, `get_module_class`, the macOS gate at lines 69 to 73 and the constructor calls at lines 74 and 79 stay as they are. The constructor calls are not inside the `try`.
- `air_llm/airllm/__init__.py`: inside the darwin branch (lines 8 to 10) add `from .bonsai_mlx.model import AirLLMBonsaiMlx`.
- New test `air_llm/tests/test_bonsai_automodel.py`.

## Out of scope
- Exporting the class from `airllm` on Linux (OP8): it is imported as `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`.
- Downloading the pack (BMX-17). The arm64 guard (MXP-05).
- Lifting the macOS gate for any other architecture.

## Decisions
- The check is on the raw `model_type`, not on `architectures`: the pack's `config.json` has no top-level `architectures` field (CHECKED), and `AutoConfig` cannot load it (V11). Source: B1.
- **S1 (plans/DECISIONS.md):** no `config.json` download for every repo id. `get_architecture` already calls `AutoConfig` for every repo id (`auto_model.py` lines 42 to 47), before the macOS gate at line 65. The Bonsai fallback runs only after that call has failed, so a repo id that resolves today makes no extra network call. When the fallback also fails, the caller sees the original error.
- A local directory is read first, before `AutoConfig`: the read is a local file, and it avoids running `AutoConfig` with `trust_remote_code=True` (line 44) on a pack that does not need it.
- `auto_model.py` imports `bonsai_mlx.config` directly. That is safe without MLX: `bonsai_mlx/__init__.py` has only lazy exports and imports nothing when the package is imported (BMX-23), and `config.py` does not import `mlx` (module layout rule; BMX-01 proves it with a subprocess test). So there is no second copy of the config reader and no literal model-type string in `auto_model.py`. Only `bonsai_mlx.model` needs MLX, and it is imported inside `_bonsai_class()`.
- The routing is in `from_pretrained`, for both platform branches, so that Linux with `mlx[cpu]` and macOS behave the same. This is what makes the M4 demo run on Linux.
- Only the architecture lookup is inside the `try`, never the model constructor: an error raised while a model is built must not be turned into a Hub lookup.
- The darwin export cannot be executed on Linux. Its proof on Linux is a text check; the real import is DAM-01.
- This unit and MXP-05 both change `airllm/__init__.py`. MXP-05 is a hard blocker of this unit (`plans/DECISIONS.md`, Navigator decisions, "Hard blocker"), so the order is MXP-05, then this unit; this unit keeps the guard call above line 8 as MXP-05 wrote it.
- Every test of this unit patches `AutoConfig`, `get_architecture`, `get_module_class` or `hf_hub_download`; none needs the network and none runs `tests/test_automodel.py` (that file needs the network until MXP-03, which is not a blocker of this unit).

## Acceptance criteria
- [ ] `linux-local` `T tests/test_bonsai_automodel.py::test_routes_tiny_pack` asserts `type(AutoModel.from_pretrained(str(tiny_pack_dir))).__name__ == "AirLLMBonsaiMlx"`, with `AutoConfig.from_pretrained` and `huggingface_hub.hf_hub_download` patched to raise (neither is called).
- [ ] `linux-local` `::test_kwargs_are_passed` asserts `AutoModel.from_pretrained(str(tiny_pack_dir), compression="4bit")` raises the `ValueError` of BMX-13.
- [ ] `linux-local` `::test_other_local_models_keep_the_old_path` writes a directory with `config.json` `{"model_type": "llama", "architectures": ["LlamaForCausalLM"]}`, patches `AutoModel.get_module_class` to return a stub module and class, and asserts the stub is constructed (lines 76 to 79) and `hf_hub_download` is not called.
- [ ] `linux-local` `::test_repo_id_that_resolves_makes_no_extra_call` patches `get_module_class` to return a stub and `hf_hub_download` to fail the test when called; `from_pretrained("org/name")` constructs the stub.
- [ ] `linux-local` `::test_repo_id_fallback_routes_bonsai` patches `get_module_class` to raise `ValueError("unrecognized")`, patches `hf_hub_download` to return the `config.json` of the tiny pack, patches `bonsai_mlx.model.AirLLMBonsaiMlx` with a stub, and asserts the stub is constructed with the repo id.
- [ ] `linux-local` `::test_repo_id_fallback_reraises_original` asserts the original `ValueError("unrecognized")` object is raised (a) when `hf_hub_download` raises too, and (b) when it returns a config with `model_type` `llama`.
- [ ] `linux-local` `::test_constructor_errors_are_not_caught` patches `get_module_class` to return a stub class whose constructor raises `RuntimeError`; asserts the `RuntimeError` reaches the caller and `hf_hub_download` is not called.
- [ ] `linux-local` `::test_macos_branch` sets `auto_model.is_on_mac_os = True` and sets `auto_model.AirLLMLlamaMlx` to a stub with `monkeypatch.setattr(auto_model, "AirLLMLlamaMlx", stub, raising=False)` (`raising=False` is needed: `auto_model.py` binds that name on darwin only, lines 10 and 11). With `get_architecture` patched to return `"Qwen3_5ForConditionalGeneration"` it asserts the `ValueError` of lines 70 to 73; with `"LlamaForCausalLM"` the stub is constructed; with `get_architecture` raising and `hf_hub_download` returning the tiny config, the Bonsai class is constructed; with the tiny pack directory, the Bonsai class is constructed and `get_architecture` is not called.
- [ ] `linux-local` `::test_missing_mlx_message` makes the import of `airllm.bonsai_mlx.model` fail (insert `None` for that name in `sys.modules` with `monkeypatch.setitem`) and asserts an `ImportError` whose text contains `mlx[cpu]`.
- [ ] `linux-local` `::test_auto_model_imports_without_mlx` runs a subprocess that blocks `mlx` (a `sys.meta_path` finder that raises `ImportError` for `mlx` and `mlx.*`), reads `auto_model.py` as text and asserts it has no top-level import of `bonsai_mlx.model`, then imports `airllm.bonsai_mlx.config` by file path and asserts it succeeds.
- [ ] `linux-local` `::test_darwin_branch_exports_class` reads `airllm/__init__.py` as text and asserts the line `from .bonsai_mlx.model import AirLLMBonsaiMlx` is between `if is_on_mac_os:` and `else:`.

## Files
- `air_llm/airllm/auto_model.py`
- `air_llm/airllm/__init__.py`
- `air_llm/tests/test_bonsai_automodel.py` (new)
