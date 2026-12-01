---
id: BMX-19
title: "Plan: parity with mlx-vlm on the tiny pack (one new test file)"
unit: units/BMX-19-parity-mlx-vlm-tiny.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: afb76a2
status: planned
---

## Blocked

Step 0 of the plan (complete the second venv `$HOME/.venvs/airllm-bonsai-vlm` with the install command documented in units/README.md: torch, accelerate, psutil and others) was refused by the permission classifier ("Destructive or Unwanted Actions"). It was not retried, and no other route is used: no PYTHONPATH linking, no copying packages from the first venv. Criteria AC1 to AC5 (`linux-vlm`) need torch, accelerate and psutil importable in the second venv. The owner decides the venv question. After that, the status can go back to `planned`, and the unit can be implemented from this plan.

# BMX-19 — Plan: parity with mlx-vlm on the tiny pack

This plan implements `units/BMX-19-parity-mlx-vlm-tiny.md`. It adds one file, `air_llm/tests/test_bonsai_parity_mlx_vlm.py`, with four test functions (the four `linux-vlm` criteria AC2 to AC5), and changes no other file. AC1 is the run of that file and AC6 is the run in the first venv, so neither needs a function of its own (section 5).

Planning started at `8a01d9d`. HEAD is `afb76a2` at the time of writing. The commits between them add `air_llm/tests/test_bonsai_demo.py`, change the BMX-18 unit and plan, revise `plans/BMX-20.md`, and add one line to `plans/DECISIONS.md`. None of these changes a fact used here.

**The second venv is incomplete, and step 0 completes it.** The second venv has no `torch`, no `accelerate` and no `psutil`, and `import airllm` needs torch and accelerate. The procedure that `units/README.md` documents for the second venv already lists `torch>=2.4`, `accelerate>=1.0` and `psutil`, so completing the venv with that documented command is environment setup, not a plan decision. Step 0 of section 4 runs it before AC1 to AC5 are checked.

**Revision (reviser, at `67af27d`).** Changed: O-1 is resolved as step 0 (the README's documented install command for the second venv; a dry run resolved it, C7); A-B1 is checked with the same versions on `PYTHONPATH` (C16), and the old A-B2 to A-B5 are checked (C17, C16) or dropped with the pin; the CPU pin (old D6) is removed, so the plan agrees with DAM-01's criterion "passes on Metal" (Finding 4, O-3); O-2 is measured (C16); step 4 no longer uses `/usr/bin/time`, which this host does not have. No unit file was changed.

## Findings

Eight findings come first. None changes the unit text. Findings 4 and 6 are plan choices inside the unit's bars.

1. **The second venv cannot import `airllm` yet.** `import airllm.bonsai_mlx.model` fails there with `ModuleNotFoundError: No module named 'torch'`, raised by `air_llm/airllm/airllm_base.py` line 8. The non-darwin branch of `airllm/__init__.py` imports `airllm_base`, which also imports `accelerate` (line 12), and `profiler.py` imports torch. The mlx-vlm import chain works without torch (C5, C6). BMX-20 reached the same result (`plans/BMX-20.md`, C-17). The README's documented install for the second venv includes torch and accelerate; the venv was simply created without them. Step 0 runs that command. With the first venv's torch and accelerate put on `PYTHONPATH` for one probe (not installed), the import works and nothing else is missing (C16).
2. **The reference builds and loads the tiny pack exactly as the unit's steps 1 to 4 say.** The probe used the eight-layer tiny pack (V10 checked four layers). `load_weights(..., strict=True)` accepted all 265 `language_model.*` tensors. No processor, no vision tower and no `mlx_vlm.load` are needed. A13 is therefore checked (C8).
3. **On the tiny pack the port agrees with the reference far inside every bar.** Prefill logits differ by 3.5e-6 relative (bar 1e-3). The eight greedy ids are identical. GDN caches differ by at most 4.4e-6. Attention values differ by at most 2.6e-6, and attention keys by about 2e-4 (5 times under the bar, O-5). The embedding is exactly equal (bar 1e-4). The smallest top-1/top-2 gap of the reference is 0.0188 at step 6, against a bar of 0.0075 at that step, so no greedy choice is near a tie (C9). These numbers come from a probe outside the repository. The test must reproduce them.
4. **The test does not pin a device.** The reference picks its gated-delta path from `mx.default_device()`. It uses the Metal kernel only when the default device is the GPU and Metal is available (`qwen3_5/gated_delta.py` line 587). In the second venv the default device is `Device(cpu, 0)` and `mx.metal.is_available()` is `False` (checked), so on Linux, where every BMX-19 criterion runs, both sides take the chunked path without a pin; this is the case the unit's bar reason describes ("because Metal is absent"). A CPU pin would serve no BMX-19 criterion, and it would make DAM-01's criterion "passes on Metal" describe a run the test never performs. Without a pin, DAM-01 runs the file on Metal, where the reference uses its Metal kernel; whether the 1e-3 bar holds there is DAM-01's assumption A2, and a failure is a finding for the owning unit, as DAM-01 says (O-3, D6).
5. **Attention caches are buffers.** `KVCache` reserves 256 positions for 5 tokens (probe: buffer `(1, 2, 256, 128)`, offset 5). `KVCache.state` returns only the first `offset` positions (`cache.py` line 536), so the test compares `cache[i].state`, not `cache[i].keys`.
6. **The unit does not define "relative", and the plan does** (D8). For logits and caches, `max|a - ref| / max|ref|`. The embedding bar `1e-4` is absolute, as the unit writes it.
7. **DAM-02 describes BMX-19's design as "compare layer outputs for layers 0 to 3".** BMX-19 compares caches for all eight layers after the prefill. This is a wording mismatch with no code effect (O-4).
8. **A7 is settled by the same agreement.** The reference takes the mRoPE code path with the tiny pack's `mrope_section` `[6, 5, 5]`, and the port uses plain RoPE. The prefill logits agree to 3.5e-6 relative, so A7 holds on the tiny pack. AC2 and AC4 keep proving it.

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | The only new file is `air_llm/tests/test_bonsai_parity_mlx_vlm.py`. No other file changes. The only installation is step 0: the second venv is completed with the README's documented command, unchanged. The first venv is not touched, and `pip install -e air_llm` is not run. | Unit "Files"; README "The Linux venv" (second-venv command) | README procedure |
| D2 | `mlx_vlm = pytest.importorskip("mlx_vlm")` is the first statement that can skip, and it comes before any `airllm` import. In the first venv the module is skipped with a reason that names `mlx_vlm`. | Unit Scope and AC6; README "Test environments" | Unit text; placement is a plan choice |
| D3 | There is no `importorskip` for torch. If torch is missing in the second venv, the module fails at import instead of skipping, because AC1 requires 0 skipped and 0 failed. | Unit AC1; C6 | Plan choice |
| D4 | The reference is built by hand, following the unit's steps 1 to 4: `TextConfig` from `text_config` with `layer_types` removed; `LanguageModel(cfg, ns)` with the unit's namespace; `update_modules(tree_unflatten(...))` with `HadamardQuantizedEmbedding` for records whose `embedding` is true and `HadamardQuantizedLinear` for the rest, both called as `(width, rows, block)`; `load_weights(pairs, strict=True)` with the `language_model.` prefix removed. | Unit steps 1 to 4; `prism_hadamard_qwen35/prism_hadamard_qwen35.py` lines 86 to 119; `qwen3_5/config.py` line 62 | CHECKED (C8) |
| D5 | `config.json` is read freshly inside the fixture, because `TextConfig.__post_init__` edits `rope_parameters` in place (`qwen3_5/config.py` lines 91 to 98). The `layer_types` key is removed from a copy. | `config.py`; `bonsai_fixtures.py` `build_tiny_pack` (writes `layer_types`) | CHECKED (C8, C11) |
| D6 | No device pin. The test never calls `mx.set_default_device`. On Linux the default device is the CPU and Metal is absent, so both sides take the chunked GDN path; on a Mac (DAM-01) both sides run on the default GPU device. | `qwen3_5/gated_delta.py` line 587; DAM-01 criterion 2 ("passes on Metal") | Plan choice (Finding 4) |
| D7 | The test uses only the session fixture `tiny_pack_dir` (seed 0). It never calls `real_pack_dir()`, never writes files, and makes no network call. | Unit Scope; README "Testing principles"; `tests/conftest.py` line 42; BMX-20 D19 (the real pack is on this host) | Unit text |
| D8 | Logits and every cache tensor: `max|a - ref| <= 1e-3 * max|ref|`, which is the definition of "relative". The prefill argmax must be equal. The embedding: `max|a - ref| <= 1e-4`, absolute. Both sides are cast to float64 before the check. | Unit AC2 to AC5 and Decisions bullet 3 | Plan choice (O-6) |
| D9 | GDN caches are `cache[i][0]` (window) and `cache[i][1]` (state), through `ArraysCache.__getitem__` (`cache.py` line 1056). Attention caches are `cache[i].state` (keys, values), already sliced to `offset`. Shapes are asserted before values: window `(1, 3, 1792)`, state `(1, 6, 256, 64)`, keys and values `(1, 2, 5, 128)`. The port side is `cache.layers[i]`, a tuple in the same order (I6). | Unit Decisions bullet 5; module I6; `plans/BMX-10.md` line 223 (window before the convolution); `plans/BMX-14.md` (shapes) | CHECKED (C9) |
| D10 | Greedy decoding: the argmax of the prefill, then 7 decode steps, each fed the argmax back, so eight ids on each side. Reference: `lm(mx.array([[tok]]), cache=cache).logits[:, -1, :]`. Port: `forward(mx.array([[tok]]), cache)`. | Unit AC3 and step 5; `plans/BMX-14.md` OP-1 (eight tokens = prefill + 7) | Unit text |
| D11 | Module-scoped fixtures compute everything once and keep NumPy copies. Each test reads copies, so no test sees a cache that another test has advanced. | Plan choice | Plan choice |
| D12 | AC6 has no test function. The module-level skip is the behaviour, and the check is the first-venv run in section 4, step 3. The unit allows one file, so a second file is not an option. | Unit "Files" | Plan choice |
| D13 | Test commands run from `air_llm/` with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. | Unit AC1; README "The check command" | Unit text |

## 2. Facts checked and assumed

### 2.1 Checked

Checked by reading, by `ls`, by `grep` and by an out-of-repository probe. The probe (C8, C9) ran in `/tmp/bmx19-probe` with `PYTHONDONTWRITEBYTECODE=1`, on the tiny pack built by `build_tiny_pack(seed=0)` from `air_llm/tests/bonsai_fixtures.py`. No file in the repository was written. The probe's scratch files are still in `/tmp/bmx19-probe` and can be deleted.

- **C1 Unit.** `units/BMX-19-parity-mlx-vlm-tiny.md` read in full. Front matter: `blocked_by: [BMX-14]`, `parallel_with: [BMX-15, MTC-02, MTC-09]`, `unblocks` DAM-01. It contains no note that records a change of the unit.
- **C2 README.** Sections "Test environments" (tags, the first venv, the second venv), "Files that more than one unit changes", "Verified facts" (V10, V15), "Assumed, not checked" (A3, A6, A7, A13).
- **C3 Second venv** (`$HOME/.venvs/airllm-bonsai-vlm`, `$HOME` is `/Users/bbartolome`). `bin/python` links to `/usr/bin/python3.12`; `pyvenv.cfg` gives Python 3.12.3. Present: mlx 0.32.5 with mlx-cpu; mlx_vlm 0.8.1 (`direct_url.json` points at `file:///Users/bbartolome/workspace/mlx-vlm`); numpy 2.5.5; safetensors 0.8.0; transformers 5.24.1; tokenizers 0.23.3; huggingface_hub 2.5.0; scipy; sentencepiece; tqdm; pytest 9.2.0; pyyaml. **Absent: `torch`, `accelerate`, `psutil`.** All three are in the README's documented install command for this venv (step 0).
- **C4 Installed mlx-vlm equals the checkout.** `diff -q` of six files (`models/qwen3_5/language.py`, `config.py`, `gated_delta.py`, `models/cache.py`, `models/prism_hadamard_qwen35/prism_hadamard_qwen35.py`, `models/base.py`) against `/Users/bbartolome/workspace/mlx-vlm/mlx_vlm/`, read only: identical.
- **C5 mlx-vlm imports without torch.** `import mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35` succeeds in the second venv.
- **C6 `import airllm` needs torch and accelerate.** `import airllm.bonsai_mlx.model` in the second venv (from `air_llm/`) fails with `ModuleNotFoundError: No module named 'torch'` at `air_llm/airllm/airllm_base.py` line 8. The chain: the non-darwin branch of `airllm/__init__.py` imports `airllm_base`; `airllm_base.py` line 12 imports `accelerate`; `airllm/profiler.py` line 1 imports torch; `utils.py` line 26 imports `safetensors.torch`. The top-level imports of this chain were read; the reviser's probe (C16) and step 0 after the install are the proof.
- **C7 Network.** From the planning host, `https://pypi.org/simple/torch/` and `https://download.pytorch.org/whl/cpu/torch/` both answer HTTP 200. The uv cache (`~/.cache/uv/archive-v0/`) holds the unpacked `torch-2.15.0+cpu` that the first venv uses. Reviser: `uv pip install --dry-run` of the README's second-venv command (step 0) resolves 77 packages and would make exactly these changes: `+ accelerate==1.16.0`, `+ mpmath==1.3.0`, `+ networkx==3.7`, `+ psutil==7.2.2`, `+ setuptools==78.1.0`, `+ sympy==1.14.0`, `+ torch==2.15.0+cpu`, and a reinstall of `mlx-vlm` from `file:///Users/bbartolome/workspace/mlx-vlm` (checkout clean at `c745aa7`, `__version__` 0.8.1). `mlx`, `mlx-cpu`, `numpy` and every other installed package stay as they are. torch and accelerate are the versions of the first venv.
- **C8 Reference probe (second venv).** Output: `strict load ok, tensors: 265, layers: 8`. The prefill of `[1, 2, 3, 4, 5]` gives logits `(1, 248320)` of float32. Attention layers 3 and 7 hold keys `(1, 2, 5, 128)` at offset 5 in a buffer of 256. The greedy ids are `[173539, 95611, 107546, 105072, 32084, 151279, 241228, 152929]`, all distinct (A3 checked for the tiny pack). The top-1/top-2 gap per step is 0.327, 0.151, 0.360, 0.234, 0.159, 0.160, 0.0188 (step 6), 0.131; `max|logit|` at step 6 is 7.53.
- **C9 Port on the same pack** (first venv, cwd `air_llm/`, `AirLLMBonsaiMlx(<tiny pack>)`). Relative differences `max|a - ref| / max|ref|`:

  | Quantity | Observed | Bar |
  |---|---|---|
  | prefill logits | 3.45e-6 | 1e-3 |
  | logits, steps 1 to 7 (all eight steps) | 7.1e-7 to 9.2e-6 | 1e-3 |
  | greedy ids | equal, 8 of 8 | equal |
  | GDN window, layers 0 to 2, 4 to 6 | 0 to 3.2e-6 | 1e-3 |
  | GDN state, layers 0 to 2, 4 to 6 | 0 to 4.4e-6 | 1e-3 |
  | attention values, layers 3 and 7 | 0 and 2.6e-6 | 1e-3 |
  | attention keys, layers 3 and 7 | 2.0e-4 and 1.9e-4 | 1e-3 |
  | embedding of `[1, 2, 248046]` (absolute) | 0.0, both float16 | 1e-4 |

- **C10 mlx-vlm and mlx code points** (read; line numbers at the checkout, 0.8.1).
  - `qwen3_5/config.py`: `TextConfig` line 62; `__post_init__` lines 91 to 98 renames `rope_type` to `type`.
  - `qwen3_5/language.py`: `Qwen3_5Model` line 1295; `LanguageModel` line 1477; `__init__(args, config)` line 1480; `get_rope_index` line 1528, which reads `vision_config.spatial_merge_size` (line 1538) and the token ids (from line 1539); `make_cache` line 2046 returns `ArraysCache(size=2)` for linear layers and `KVCache()` for the others.
  - `base.py`: `LanguageModelOutput` line 55, with `.logits`.
  - `qwen3_5/gated_delta.py` line 587: the chunked path is used unless the Metal kernel applies. On the CPU default device, the chunked path runs for T > 1 with per-head gating (`g.ndim == 3`).
  - `cache.py`: `KVCache` line 500; `state` line 536 (sliced to `offset` when the buffer is larger); `ArraysCache` line 989; `__getitem__` line 1056.
  - `prism_hadamard_qwen35/prism_hadamard_qwen35.py`: `HadamardQuantizedLinear` line 26; `HadamardQuantizedEmbedding` line 61; `Model` line 86; the replacement loop lines 87 to 119 (`cls(width, rows, record["block"])` at 118, `update_modules(tree_unflatten(...))` at 119).
  - mlx 0.32.5 (both venvs): `mx.default_device` line 58 and `mx.set_default_device` line 61 of `mlx/core/__init__.pyi`; `nn.Module.update_modules(modules, strict=True)` line 391 of `mlx/nn/layers/base.py`.
- **C11 Tiny pack.** `bonsai_fixtures.py` `build_tiny_pack` writes `layer_types` into `text_config`, so the unit's step 1 must remove it. Every packed module has block 512 and dtype float16; `embedding` is true only for `model.embed_tokens`. `tests/conftest.py` line 42 builds `tiny_pack_dir` with `seed=0`.
- **C12 Port code.** `air_llm/airllm/bonsai_mlx/model.py`: `make_cache` line 57; `forward` line 66 (takes `(1, L)`, checks the offset, returns `(1, vocab)` of float32); `generate_ids` line 112. `forward` builds the embedding as `HadamardQuantizedEmbedding(hidden, vocab, packed_blocks["model.embed_tokens"])` and loads `weights.load("embed")` with `strict=True`. The test does the same for AC5.
- **C13 Downstream and parallel units.** DAM-01 (`units/DAM-01-apple-host-and-suite.md`): BMX-19 is in its `blocked_by` (line 8); its step 1 (line 21) installs mlx-vlm into the main venv `$HOME/.venvs/airllm-bonsai`, so on a Mac the test runs in that venv; its criterion (line 39) says the parity file "is not skipped (mlx-vlm is installed) and passes on Metal". DAM-02 (`units/DAM-02-bonsai-output-vs-mlx-vlm.md` line 30): "compare layer outputs for layers 0 to 3" with BMX-19's design. BMX-20 (`plans/BMX-20.md`): imports `mlx_vlm` only inside `reference_run`, has its own 0.05 bar, and lists BMX-19 as sharing nothing (line 151). BMX-18 (unit and plan): its closure does not contain BMX-19, and it adds `test_bonsai_demo.py`. MTC-02 (Files: `airllm/_exports.py`, `airllm/__init__.py`, one new test), MTC-09 (Files: `airllm_llama_mlx.py`, one new test) and BMX-15 (`model.py`, `test_bonsai_generate.py`): no file in common with BMX-19.
- **C14 Decisions.** No entry of `plans/DECISIONS.md` names BMX-19. The BMX-19 tests call only `forward`, so the sampling default of OP1 does not apply.
- **C15 History.** Commits after `8a01d9d`: `e6f9076` (BMX-18 test file), `815a504` (BMX-18 unit and plan), `afb76a2` (BMX-20 plan), `d69f7d8` (one DECISIONS line), `67af27d` (this draft). None changes a fact of this plan.
- **C16 Reviser probe, second venv, nothing installed.** A scratch directory `/tmp/bmx19-shim` held symlinks to the first venv's `torch`, `accelerate`, `psutil`, `sympy`, `mpmath`, `networkx` and their `dist-info`, and was put on `PYTHONPATH` (same Python 3.12.3). From `air_llm/`: `import torch, accelerate` gives 2.15.0+cpu and 1.16.0; `import airllm.bonsai_mlx.model` works with no other missing module; `mlx_vlm.__version__` is 0.8.1. A probe of the plan's reference construction and port calls (step 1, item 7 and 8) on `build_tiny_pack(seed=0)` reproduced C8 and C9: prefill 3.45e-6 relative; the eight greedy ids equal and identical to C8; shapes as D9; GDN up to 4.4e-6; keys 1.96e-4 and 1.90e-4; values 0 and 2.6e-6. It ran in 8.7 s wall with a peak RSS of 613 MB (pack build included). The scratch directories were deleted.
- **C17 Skip wording.** In the first venv, a scratch test with `pytest.importorskip("mlx_vlm")` reports `SKIPPED [1] test_s.py:2: could not import 'mlx_vlm': No module named 'mlx_vlm'`.
- **C18 Host tools.** `/usr/bin/time` does not exist on this host.

### 2.2 Assumed (not run)

- **A-B1** After step 0, `import airllm.bonsai_mlx.model` works in the second venv with no other missing module (the unit's A6). Checked with the same versions on `PYTHONPATH` (C16); step 0 confirms it after the real install.
- **A-B6** The test reproduces the probe's numbers (C9). The probe re-implements the test's code, so a difference is a bug in one of them, not a plan error.
- **A-B7** On a Mac (DAM-01), with no device pin, the reference's Metal GDN kernel and the port agree within the 1e-3 bar. Not run here; this is DAM-01's assumption A2, and a failure there is a finding for the owning unit.

## 3. Files to change

- `air_llm/tests/test_bonsai_parity_mlx_vlm.py` (new). This is the only file.

No other file changes. In particular: no change to `tests/conftest.py` (the session fixture `tiny_pack_dir` is used as it is); no product code; no file under `units/`, `modules/` or `docs/`; no installation except step 0 (second venv only, README command).

**Other units and shared files.** No other unit changes `air_llm/tests/test_bonsai_parity_mlx_vlm.py`, which is new, so the merge order does not matter for it. The inputs it reads are shared with other units, and this unit changes none of them: `air_llm/tests/conftest.py` (`tiny_pack_dir`, seed 0; BMX-02 and BMX-14 may change it, and BMX-14 is done with seed 0), `air_llm/tests/bonsai_fixtures.py` (BMX-02), and the package `air_llm/airllm/bonsai_mlx/` (BMX-04, 06, 11, 13, 14). If a later unit changes the seed, the tests still pass, because they assert equality between two implementations on the same pack and not literal token ids. Only the margin of C9 would need a new check. The `parallel_with` units (BMX-15, MTC-02, MTC-09) share no file with this unit (C13).

## 4. Procedure

**Step 0. Complete the second venv (README procedure).** Do not touch the first venv (`$HOME/.venvs/airllm-bonsai`) and do not run `pip install -e air_llm`. Do not create the venv again (it exists). Run exactly the install line that `units/README.md` documents for the second venv, from the repository root:

```bash
VLM="${AIRLLM_VLM_VENV:-$HOME/.venvs/airllm-bonsai-vlm}"
VIRTUAL_ENV="$VLM" uv pip install "/Users/bbartolome/workspace/mlx-vlm[cpu]" pytest safetensors \
    "torch>=2.4" "accelerate>=1.0" scipy sentencepiece psutil \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

Then verify, each without an error:

1. `PYTHONDONTWRITEBYTECODE=1 "$VLM/bin/python" -c "import torch, accelerate, psutil; print(torch.__version__, accelerate.__version__, psutil.__version__)"`.
2. `PYTHONDONTWRITEBYTECODE=1 "$VLM/bin/python" -c "import mlx.core, mlx_vlm, mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35; print(mlx_vlm.__version__, mlx.core.__version__)"` prints `0.8.1 0.32.5`.
3. From `air_llm/`: `PYTHONDONTWRITEBYTECODE=1 "$VLM/bin/python" -c "import airllm.bonsai_mlx.model"`.
4. `git -C /Users/bbartolome/workspace/mlx-vlm status --short` is empty, and `git status --short` in this repository shows nothing new from the install.

Installed versions. The reviser's dry run of this command (C7) resolved: torch 2.15.0+cpu, accelerate 1.16.0, psutil 7.2.2, sympy 1.14.0, networkx 3.7, mpmath 1.3.0, setuptools 78.1.0, and mlx-vlm 0.8.1 reinstalled from the checkout at `c745aa7`; mlx 0.32.5 and mlx-cpu 0.32.5 unchanged. The implementer compares the install output with this list and reports any difference. If the install fails (network, resolution), or an import above fails, stop and report; do not install anything else and do not change the command.

**Step 1. Write the file.** In this order:

1. A docstring: parity of `AirLLMBonsaiMlx` with the mlx-vlm reference on the tiny pack (BMX-19), on the default device (the CPU on Linux).
2. Standard imports: `json`, `types.SimpleNamespace`, `numpy`, `pytest`.
3. `mlx_vlm = pytest.importorskip("mlx_vlm")` (D2). Only after it: `mlx.core as mx`, `mlx.utils.tree_unflatten`, `mlx_vlm.models.qwen3_5.config.TextConfig`, `mlx_vlm.models.qwen3_5.language.LanguageModel`, `mlx_vlm.models.prism_hadamard_qwen35.prism_hadamard_qwen35` (`HadamardQuantizedEmbedding` as `RefEmbedding`, `HadamardQuantizedLinear` as `RefLinear`), `airllm.bonsai_mlx.hadamard.HadamardQuantizedEmbedding`, `airllm.bonsai_mlx.model.AirLLMBonsaiMlx`.
4. Constants: `PROMPT = [1, 2, 3, 4, 5]`, `EMBED_IDS = [1, 2, 248046]`, `STEPS = 8`, `VOCAB = 248320`, `TOL = 1e-3`, `EMBED_TOL = 1e-4`.
5. No device fixture (D6).
6. `rel(a, ref)`, returning `max|a - ref| / max|ref|` in float64 (D8).
7. The `reference(tiny_pack_dir)` fixture (module scope). Its body is the unit's steps 1 to 5, with a fresh read of `config.json` (D5):

   ```python
   raw = json.loads((tiny_pack_dir / "config.json").read_text())
   text = {k: v for k, v in raw["text_config"].items() if k != "layer_types"}
   cfg = TextConfig(**text)
   ns = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2), image_token_id=248056,
                        video_token_id=248057, image_token_index=248056, video_token_index=248057,
                        vision_start_token_id=248053, vision_end_token_id=248054, text_config=cfg)
   lm = LanguageModel(cfg, ns)
   mods = dict(lm.named_modules())
   reps = []
   for rec in raw["modules"]:
       rows, width = mods[rec["path"]].weight.shape
       cls = RefEmbedding if rec["embedding"] else RefLinear
       reps.append((rec["path"], cls(width, rows, rec["block"])))
   lm.update_modules(tree_unflatten(reps))
   w = mx.load(str(tiny_pack_dir / "model.safetensors"))  # keeps the stored dtypes (V7)
   lm.load_weights([(k[len("language_model."):], v) for k, v in w.items()
                    if k.startswith("language_model.")], strict=True)
   ```

   Then: `cache = lm.make_cache()`; the prefill `lm(mx.array([PROMPT]), cache=cache).logits[:, -1, :]`; for each layer, `is_linear = lm.layers[i].is_linear`, and a NumPy copy of `cache[i][0]` and `cache[i][1]` (GDN) or of `cache[i].state` (attention); then seven greedy steps; and `np.array(lm.model.embed_tokens(mx.array(EMBED_IDS)))`. Call `mx.eval` before each copy. Return a dict with `prefill`, `ids`, `steps`, `layers`, `embed`.
8. The `ours(tiny_pack_dir)` fixture (module scope). `m = AirLLMBonsaiMlx(tiny_pack_dir)`; `cache = m.make_cache()`; `m.forward(mx.array([PROMPT]), cache)`; the same NumPy copies from `cache.layers[i]` (the tuple is `(window, state)` for GDN and `(keys, values)` for attention; `m.config.is_linear_layer(i)` gives the kind); seven greedy steps with `m.forward(mx.array([[tok]]), cache)`; and the embedding from `HadamardQuantizedEmbedding(m.config.hidden_size, m.config.vocab_size, m.config.packed_blocks["model.embed_tokens"])` with `load_weights(list(m.weights.load("embed").items()), strict=True)` applied to `EMBED_IDS`. Return the same dict.
9. The four test functions, one per AC (section 5). Each asserts shapes before values, and each failure message names the layer or step and the value.

**Step 2. Sensitivity check, out of the worktree (recommended).** Copy `air_llm/` to a directory under `/tmp`. In that copy only, make one change: a wrong key/value head mapping in `airllm/bonsai_mlx/attention.py`, or a window of K instead of K - 1 in `airllm/bonsai_mlx/gdn.py`. Run the new file in the second venv from the copy. The head change must fail `test_prefill_logits_match`, and the window change must fail `test_caches_match_after_prefill`. Record the outcome. The worktree is not touched.

**Step 3. First venv (AC6).** `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_bonsai_parity_mlx_vlm.py -rs`. Expect `1 skipped`, with the reason naming `mlx_vlm`.

**Step 4. Second venv (AC1 to AC5).** `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VLM/bin/python" -m pytest -q -p no:cacheprovider tests/test_bonsai_parity_mlx_vlm.py -rs`. Expect `4 passed`, no skipped and no failed. Record the wall time that pytest prints (this host has no `/usr/bin/time`, C18), for O-2.

**Step 5. Regression.** The full suite in the first venv: `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests -rs`. Record the counts before and after the new file. Expect no failure, and one skip more than before (this module).

**Step 6. Worktree.** `git status --short` must show only `?? air_llm/tests/test_bonsai_parity_mlx_vlm.py`. Report the outputs of steps 3 to 5 and the measurements of step 4. Do not commit.

## 5. One test for each acceptance criterion

| AC | Tag | Test | What it asserts | Planning probe (C9) |
|---|---|---|---|---|
| 1 | `linux-vlm` | the run of the file in the second venv after step 0 (section 4, step 4; no function of its own; the four functions below are its content) | 4 passed, 0 skipped, 0 failed | the import works with the same versions (C16) |
| 2 | `linux-vlm` | `::test_prefill_logits_match` | `rel(ours, ref) <= 1e-3`; the argmax is equal; shapes `(1, 248320)` | 3.45e-6; argmax 173539 on both sides |
| 3 | `linux-vlm` | `::test_eight_greedy_tokens_match` | `ours["ids"] == ref["ids"]`, both of length 8 | equal |
| 4 | `linux-vlm` | `::test_caches_match_after_prefill` | for each layer: shapes first; GDN window and state `rel <= 1e-3`; attention keys and values `rel <= 1e-3` | GDN up to 4.4e-6; keys up to 2.0e-4; values up to 2.6e-6 |
| 5 | `linux-vlm` | `::test_embedding_matches` | `max|a - ref| <= 1e-4` for ids `[1, 2, 248046]`; shape `(3, 512)` | 0.0 |
| 6 | `linux-local` | no function; the module-level skip, checked by the first-venv run (section 4, step 3) | 1 skipped, reason names `mlx_vlm` | wording checked (C17) |

AC1 is the run of the file, and AC6 is the run in the first venv. A module that is skipped has no test to call, and the unit allows one new file, so neither can be moved to another file.

## 6. Agreement with the downstream units and the shared files

- **BMX-14 (blocker).** `forward`, `make_cache` and the cache layout the test reads (window `(1, 3, 1792)`, state `(1, 6, 256, 64)`, attention `(1, 2, T, 128)`) agree with the probe (C8, C9). No change.
- **BMX-07 (A7).** The prefill agreement (C9) proves A7 on the tiny pack. The test does not depend on BMX-07's text. No change.
- **BMX-08 (keys stored after norm and RoPE).** The reference also stores keys after norm and RoPE (`qwen3_5/language.py`, the attention layer). The residual of about 2e-4 (O-5) is inside the bar. No change.
- **BMX-10 (GDN window and state).** The window holds the rows before the convolution, and the state is `(1, Hv, Dv, Dk)` float32 (`plans/BMX-10.md` line 223). The probe agrees to 4.4e-6. No change.
- **BMX-02 (tiny pack).** Block 512, 2-bit, group 128 are accepted by the reference (C8). No change.
- **BMX-20 (check script).** Its bar is 0.05 on the real pack and it imports `mlx_vlm` only in `reference_run`. BMX-19's bar (1e-3, tiny pack, CPU) is separate, and `plans/BMX-20.md` line 156 records no shared item. BMX-20 runs its tests in the first venv; its C-17 and step-7 note say the second venv has no torch, which step 0 makes out of date but which changes nothing in BMX-20 (its test 7 skips on `mlx_vlm`, not on torch, O-10 there). No change.
- **BMX-18 and BMX-21.** Not in this unit's closure and no file in common. No change.
- **DAM-01 (blocked by BMX-19).** BMX-19 must be merged before DAM-01. DAM-01's step 1 installs mlx-vlm into the main venv, so on a Mac the test runs there, and torch is present. Its line 39 says the parity file "passes on Metal". The test pins no device (D6), so on a Mac it runs on the default GPU device, and that criterion describes the run as it happens. Whether the 1e-3 bar holds on Metal is DAM-01's A2 (A-B7). This plan does not change DAM-01 (O-3).
- **DAM-02 (deferred).** DAM-02 localises a mismatch with "BMX-19's test design: compare layer outputs for layers 0 to 3". BMX-19 compares caches for all eight layers after the prefill, not layer outputs. O-4. This plan does not change DAM-02.
- **BMX-15, MTC-02, MTC-09 (`parallel_with`).** No file in common (C13). MTC-02 changes `air_llm/airllm/__init__.py`. On Linux this test goes through the non-darwin branch, which imports `airllm_base` and therefore torch. A change in MTC-02 that breaks `import airllm.bonsai_mlx.model` on Linux would break this test. This is a note for MTC-02's reviewer.
- **Shared files.** None changed by BMX-19 (section 3).

## 7. Review parts

**Part 1 (the only part).** Steps 0 to 6 of section 4, with the tests of all six criteria: AC1 (the second-venv run, step 4), AC2 `::test_prefill_logits_match`, AC3 `::test_eight_greedy_tokens_match`, AC4 `::test_caches_match_after_prefill`, AC5 `::test_embedding_matches`, AC6 (the first-venv run, step 3). The reviewer checks that:

- only the new file changed (`git status --short`);
- the first venv is unchanged, and the second venv changed only by the README command of step 0, with the versions recorded there (or the reported differences);
- `mlx_vlm` is imported only in the new file, and `importorskip` comes before any `airllm` import;
- the test sets no default device (D6);
- the four test names match AC2 to AC5;
- the reference follows D4 and D5 (`layer_types` removed, `config.json` read freshly, strict load);
- the cache tests assert shapes before values, and the definitions are those of D8 and D9;
- the test does not read `real_pack_dir()`, does not write and makes no network call;
- the first-venv run shows one skip with the `mlx_vlm` reason, and the second-venv run shows four passes.

## 8. Open points

All points are decided with the simplest option. O-1 is now step 0 of section 4.

- **O-1. The second venv needs `torch` and `accelerate` (resolved: step 0).** Missing: torch, accelerate and psutil (C3, C6). The README's documented install command for the second venv lists all three, so step 0 runs that command unchanged; the reviser's dry run resolved it with the first venv's versions (C7), and the import works with those versions (C16). The planner's earlier suggestion (pinned `torch==2.15.0+cpu accelerate==1.16.0` only) is replaced by the README command.
- **O-2. Time and memory of the tests** (measured by the reviser's probe, C16). The probe of both sides on the tiny pack, pack build included, took 8.7 s with a peak RSS of 613 MB on the 3.9 GB host (about 1.8 GB available). Step 4 records the pytest wall time.
- **O-3. DAM-01 says "passes on Metal" (line 39)** (resolved by D6). The draft pinned the CPU, which made those words describe a run the test never performs. The pin served no BMX-19 criterion (all run on Linux, where the CPU is the only device), so it is removed. No unit text changes. Whether the bar holds on Metal is DAM-01's A2 (A-B7).
- **O-4. DAM-02 says "layer outputs for layers 0 to 3".** BMX-19 compares caches for all layers (D9). DAM-02 is deferred, names that localization as a new code unit, and does not use BMX-19's test, so the mismatch is wording only and blocks nothing here. Note for DAM-02's planner; no unit text changes.
- **O-5. Attention keys differ from the reference by about 2e-4 relative (layers 3 and 7); the values are almost exact.** This is inside the 1e-3 bar, about five times below it. The source is not traced. It is likely the order of the RoPE and norm arithmetic, or the float32 positions noted in `plans/BMX-07.md` OP-6. If a later change pushes it over 1e-3, the test fails and the fix belongs to the module unit (BMX-07 or BMX-08), as the unit's "Out of scope" says. The bar is not loosened.
- **O-6. "Relative" is defined here** (D8). The orchestrator may accept or change the definition. The embedding bar is absolute because the unit writes "to 1e-4".
- **O-7. `transformers` prints a model-type notice when `AirLLMBonsaiMlx` loads** (seen in C9). It is not an error, no criterion covers it, and it is not traced here. It belongs to BMX-13.
- **O-8. The installed mlx-vlm 0.8.1 equals the checkout for the six files of C4.** If the checkout changes, the installed copy must be reinstalled and the probe repeated. The planner does not do this.
- **O-9. Metal.** The Metal branch of the reference (`gated_delta.py` line 587 with a GPU default device) is not exercised by BMX-19 on Linux. Without a pin, DAM-01 exercises it when it runs this file on the Mac. No change here.
- **O-10. `units/README.md` line 115 ("torch is not yet installed in it") becomes out of date after step 0.** The README is not in this unit's Files; note for the orchestrator.

## 9. Summary of checked and assumed

**Checked:** the unit, the README, DECISIONS, the module file, the merged code and fixtures, the mlx-vlm code at the cited lines, the installed mlx-vlm against the checkout, the packages of the second venv (listed, nothing installed), the import chain of `airllm` (C6), the network reachability of the two package indexes and a dry run of step 0 (C7), the import and the reference-versus-port numbers in the second venv with the first venv's torch on `PYTHONPATH` (C16), the skip wording (C17), and the reference and the port on the tiny pack by a probe outside the repository (C8, C9). The probe's values are the planning host's numbers, and the test must reproduce them.

**Assumed, not run:** the import after the real install of step 0 (A-B1, checked with the same versions), that the test reproduces the probe (A-B6), and the Metal behaviour on a Mac (A-B7).

**Not done:** nothing was installed into any venv (step 0 is for the implementer), nothing was committed or pushed, and no file other than `plans/BMX-19.md` was changed.
