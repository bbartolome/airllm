# AirLLM on Apple silicon — units of work

Every file in this folder is one **unit of work**: one change set that one coding agent can finish in one session, with self-contained context and its own acceptance criteria. The goal of the plan is that AirLLM runs the Ternary-Bonsai-2.5-27B MLX pack (`model_type` `prism_hadamard_qwen35`) on Apple silicon Macs. This README is the single index: the shared conventions, the test environments, the phase table, the parallel groups and the verified facts. Each module has its own file in [`modules/`](../modules/) with its ordering notes, dependency graph, shared interfaces and the decisions every unit in that module inherits.

The requirement source is [`docs/apple-silicon-limitations.md`](../docs/apple-silicon-limitations.md) (change IDs L1–L12, P1–P17, F1–F13, and the B and N series; see **Traceability** for the IDs that exist) and [`docs/apple-silicon-review.md`](../docs/apple-silicon-review.md). Every unit names the change IDs it implements. The traceability table at the end of this file maps every ID to a unit or to a reason.

## Modules

| Prefix | Module (as named in blockers) | Slug | Purpose | Milestones |
|---|---|---|---|---|
| `MXP` | [MLX platform](../modules/mlx-platform.md) | `mlx-platform` | Test base on Linux, packaging, arm64 guard, CI, README corrections | M1, M5 |
| `BMX` | [Bonsai MLX](../modules/bonsai-mlx.md) | `bonsai-mlx` | The new model class for the Bonsai pack | M2, M3, M4, M5 |
| `LMX` | [Llama MLX](../modules/llama-mlx.md) | `llama-mlx` | Corrections to the existing Llama/Mistral MLX class and the split | M6 |
| `MTC` | [Mac torch compat](../modules/mac-torch-compat.md) | `mac-torch-compat` | The PyTorch classes on a Mac: persister choice, exports, opt-in `AutoModel` backend, compression error, LoRA default, example script (F1, F3, F9, F10) | M7 |
| `DAM` | [Deferred Apple manual](../modules/deferred-apple-manual.md) | `deferred-apple-manual` | Checks that need Apple silicon, the real pack, or a GitHub runner. Never block a code unit | MD |

## Milestones

| Milestone | Outcome | Demo |
|---|---|---|
| M1 | The test suite runs on Linux with real MLX, offline | The check command below prints `0 failed` with no network access |
| M2 | The pack can be read, and the packed modules compute | A tiny synthetic pack loads one component at a time with the stored dtypes; a packed linear matches a NumPy reference |
| M3 | Both layer types compute, with a cache | One Gated DeltaNet layer and one full-attention layer give the same last-token output for prefill and for prefill plus decode |
| **M4** | **Final demo on Linux** | `AutoModel.from_pretrained(<tiny pack>)` returns `AirLLMBonsaiMlx`; `generate` runs on mlx-cpu and stops at EOS `248046` and at EOS `248044` |
| M5 | Hardening | Parity with mlx-vlm on the tiny pack, check script, opt-in real-pack CPU smoke, README, packaging, CI files |
| M6 | Llama/Mistral corrections | A tiny random Llama model runs `generate` through the MLX class on Linux; L1–L12 are covered by tests |
| M7 | PyTorch classes on a Mac | `AutoModel.from_pretrained(x, backend="torch")` takes the torch path with `is_on_mac_os` patched to True; `airllm` exports the torch and LoRA classes from both branches; `compression` without CUDA raises a clear `ValueError`; `inference_example.py` runs its darwin branch with a fake model |
| MD | Deferred manual checks | Real-pack output equals mlx-vlm on a Mac; memory and speed are measured. See `DAM` |

M6 is independent of M2–M5. M7 is a separate milestone, not part of M5, because its units fix failures of the torch classes (F1, F3, F9, F10) and none of them is needed for the Bonsai pack; it comes last among the code milestones only because three of its units change files after BMX-16 and BMX-22. MD never gates anything.

## Unit file format

File name `<ID>-<slug>.md`, where `<ID>` is `<PREFIX>-<nn>`. Every unit has the same front matter, in this order:

```yaml
---
id: BMX-08                      # matches the file name
title: One-line summary of the change
module: bonsai-mlx              # module slug
phase: phase:layers             # the phase this unit belongs to
milestone: M3
deferred: false                 # true only in the deferred-apple-manual module
blocked_by: [BMX-01, BMX-05, BMX-07]
parallel_with: [BMX-04, BMX-06, BMX-10]
unblocks: [BMX-11]
---
```

Then `# <ID> — <short title>` and these sections, in this order:

- **Why** — the failure or requirement the unit removes, with the change IDs.
- **Scope** — the items that are in.
- **Out of scope** — the items that are not in, and where they are handled.
- **Decisions** — settled choices. Each one gives its source (doc ID, mlx-vlm file and line, or repo file and line) and is marked `CHECKED` or `ASSUMED`. `CHECKED (Vn)` refers to the verified-facts table below.
- **Acceptance criteria** — a checklist. Each item starts with its test-environment tag and ends with the exact test that proves it.
- **Files** — the exact list of files the unit creates or changes. A unit must not change any other file.

Gate units add a **Demo** section.

## Blocker notation

- A bare id (`BMX-06`) is a unit in the same module; it must be merged.
- In `DAM` units, every blocker is a bare id, also across modules.
- In all other units, a dependency on another module is a quoted string `"<Module> <title> (<ID>)"`, for example `"MLX platform conftest and MLX test guards (MXP-01)"`. The unit id in the brackets is what counts.
- `blocked_by` is the source of truth. `unblocks` is its exact inverse. `parallel_with` lists exactly the other units of the same wave (see **Parallel work**). It is symmetric, never pairs a unit with one it depends on, directly or transitively, and never pairs two units that change the same file. There is no exception to the last rule: a file that several units need has one owner unit or a fixed chain.
- **Waves are advisory.** The orchestrator makes a unit available from `blocked_by` alone. A wave is only the earliest point at which a unit can start. So any order that matters, including every order between two units that change the same file, must be a blocker, directly or transitively; the planner's generator checks this for every shared file.
- No code unit (`deferred: false`) is blocked by a `DAM` unit. `DAM` units may be blocked by code units.

## Test environments

Each acceptance criterion carries one tag.

| Tag | Meaning |
|---|---|
| `linux-local` | Runs in the Linux venv below with `mlx[cpu]`, NumPy, safetensors and pytest. No Metal, no network. Required to close the unit. |
| `linux-local (pack)` | As `linux-local`, and it reads the real pack from `BONSAI_PACK_DIR` (default `<repo>/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`). The test **skips** when the directory is absent. Required when the pack is present. |
| `linux-vlm` | Runs in the second venv, which adds mlx-vlm from the local checkout. Used by BMX-19 only. |
| `apple-manual` | Needs Apple silicon, Metal and the real pack. Only in `DAM` units. |
| `ci-remote` | Needs a run on a GitHub-hosted runner. Only in `DAM-08`. |

### The Linux venv

The venv must live **outside the repository worktree**, because recovery runs `git clean -fd`. The location is `$HOME/.venvs/airllm-bonsai` (override with `AIRLLM_VENV`). Do not run `pip install -e air_llm`; the tests run from `air_llm/` with `python -m pytest`, which puts the package on `sys.path`.

```bash
VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"
uv venv --python 3.12 "$VENV"            # or: python3 -m venv "$VENV"
VIRTUAL_ENV="$VENV" uv pip install "mlx[cpu]==0.32.5" numpy safetensors pytest \
    "torch>=2.4" "transformers>=4.49,<6" "accelerate>=1.0" huggingface-hub scipy \
    sentencepiece tqdm psutil tokenizers pyyaml \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

The check command, called **T** in the unit files:

```bash
cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <test path>
```

- `T tests` is the whole suite. `T tests/test_bonsai_config.py::test_x` is one test.
- `-p no:cacheprovider` and `PYTHONDONTWRITEBYTECODE=1` keep the worktree clean. After every run, `git status --short` must show only the files in the unit's **Files** list.
- Baseline on this branch before any unit (CHECKED, V13): `T tests --deselect tests/test_automodel.py` gives 60 passed, 2 failed (CUDA, fixed by MXP-02), 3 skipped (fixed by MXP-01). `tests/test_automodel.py` needs the network until MXP-03.

The second venv (BMX-19 only) is `$HOME/.venvs/airllm-bonsai-vlm` (override with `AIRLLM_VLM_VENV`):

```bash
VLM="${AIRLLM_VLM_VENV:-$HOME/.venvs/airllm-bonsai-vlm}"
uv venv --python 3.12 "$VLM"
VIRTUAL_ENV="$VLM" uv pip install "/Users/bbartolome/workspace/mlx-vlm[cpu]" pytest safetensors \
    "torch>=2.4" "accelerate>=1.0" scipy sentencepiece psutil \
    --extra-index-url https://download.pytorch.org/whl/cpu
```

Both venvs already exist on the planning host. The first holds the packages above. The second holds mlx-vlm 0.8.1 and its dependencies; torch is not yet installed in it.

## Phases

A phase closes when all its gate units are merged. Every unit of the phase must be in the blocker closure of at least one gate unit. A phase with no gate closes when all its units are merged. Inside a phase, a unit waits only on what it uses.

| Module | Phase | Milestone | Units | Gate | Notes |
|---|---|---|---|---|---|
| MLX platform | `phase:test-base` | M1 | MXP-01 … MXP-03 | all three | MXP-01 is the only unit of this phase on the critical path |
| Bonsai MLX | `phase:foundations` | M2 | BMX-23, BMX-01 … BMX-04 | all five | Package file with lazy exports (BMX-23, first), config, tiny pack fixture, key map, loader |
| Bonsai MLX | `phase:packed-modules` | M2 | BMX-05, BMX-06 | BMX-06 | Hadamard rotation, packed linear, packed embedding |
| Bonsai MLX | `phase:layers` | M3 | BMX-07 … BMX-11 | BMX-11 | RoPE, full attention, recurrence, GDN layer, block and cache |
| Bonsai MLX | `phase:generation` | **M4** | BMX-12 … BMX-18 | BMX-18 for M4; BMX-18 and BMX-17 for the phase | Sampler, class, streaming forward, generate, routing, Hub source, demo gate. BMX-17 is in the phase but is not a blocker of BMX-18: M4 is reached when BMX-18 merges, and the phase closes when BMX-17 has merged too |
| Bonsai MLX | `phase:hardening` | M5 | BMX-19 … BMX-22, BMX-24 | none | Parity, check script, opt-in CPU smoke, README, the check that each lazy export resolves (BMX-24, split from BMX-23). None blocks the demo |
| MLX platform | `phase:packaging` | M5 | MXP-04, MXP-05 | both | `setup.py` and the arm64 guard |
| MLX platform | `phase:ci` | M5 | MXP-06, MXP-07 | both | Workflow files. The first runs are DAM-08 |
| MLX platform | `phase:docs` | M5 | MXP-08 | MXP-08 | README corrections for the Mac path |
| Llama MLX | `phase:llama-harness` | M6 | LMX-01 | LMX-01 | Tiny random Llama model through the MLX class |
| Llama MLX | `phase:llama-fixes` | M6 | LMX-02 … LMX-06 | LMX-06 | One chain, because all change `airllm_llama_mlx.py` |
| Llama MLX | `phase:split` | M6 | LMX-07, LMX-08 | LMX-08 | `utils.py` only |
| Mac torch compat | `phase:torch-route` | M7 | MTC-01, MTC-02, MTC-03, MTC-05 | MTC-05 | F1: persister kind, exports, base class, `AutoModel` backend. MTC-02 and MTC-05 come after BMX-16 (same files) |
| Mac torch compat | `phase:torch-guards` | M7 | MTC-04, MTC-06, MTC-07, MTC-09, MTC-08 | MTC-08 | F3, F9, F10, the MLX-side persister check and the README. MTC-08 comes after BMX-22 (same file); MTC-09 comes after LMX-06 (same file) |
| Deferred Apple manual | `phase:deferred` | MD | DAM-01 … DAM-10 | none | `deferred: true`. Last in every order. They block no code unit. Inside the phase, DAM-01 waits for all code units; DAM-02, DAM-03, DAM-06, DAM-07, DAM-09 and DAM-10 wait for DAM-01; DAM-04 waits for DAM-03 |

## Parallel work

Two units may run at the same time when neither depends on the other and they change no common file. A common file is always an order: for every file that more than one unit changes, each unit is a blocker of the next, directly or transitively. The table below gives the order for each such file.

Waves are advisory: only `blocked_by` makes a unit available. The table gives, for each unit, the earliest wave in which it can start (every blocker is in an earlier wave); it is computed from `blocked_by` by the planner's generator. Every unit is in exactly one wave, and the `parallel_with` field of a unit is the rest of its wave. Inside a wave no two units change the same file. The `DAM` units are placed after all code waves.

| Wave | Units | Note |
|---|---|---|
| 0 | MXP-01, MXP-02, MXP-03, MXP-04, MXP-05, MXP-08, LMX-07, MTC-01, MTC-06, MTC-07 | No blockers |
| 1 | MXP-06, MXP-07, BMX-02, BMX-23, LMX-01, LMX-02, LMX-08, MTC-03 | Earliest start: every blocker is in an earlier wave |
| 2 | BMX-01, BMX-03, BMX-05, BMX-07, BMX-09, BMX-12, LMX-03, MTC-04 | Earliest start: every blocker is in an earlier wave |
| 3 | BMX-04, BMX-06, BMX-08, BMX-10, LMX-04 | Earliest start: every blocker is in an earlier wave |
| 4 | BMX-11, BMX-13, BMX-24, LMX-05 | Earliest start: every blocker is in an earlier wave |
| 5 | BMX-14, BMX-16, BMX-17, LMX-06 | Earliest start: every blocker is in an earlier wave |
| 6 | BMX-15, BMX-19, MTC-02, MTC-09 | Earliest start: every blocker is in an earlier wave |
| 7 | BMX-18, BMX-20, MTC-05 | Earliest start: every blocker is in an earlier wave |
| 8 | BMX-21, BMX-22 | Earliest start: every blocker is in an earlier wave |
| 9 | MTC-08 | Earliest start: every blocker is in an earlier wave |
| D1 | DAM-01, DAM-05, DAM-08 | Manual, after all code units (DAM-01 is blocked by the terminal units of every code module; its closure is all code units). Three different hosts |
| D2 | DAM-02, DAM-03, DAM-06, DAM-07, DAM-09, DAM-10 | Manual, after DAM-01. Run one at a time on the Mac when memory or speed is measured |
| D3 | DAM-04 | After DAM-03: memory and speed are never measured together |

### Files that more than one unit changes

| File | Units, in order | Rule |
|---|---|---|
| `air_llm/tests/conftest.py` | MXP-01, then BMX-02, then BMX-14 | BMX-02 only appends the `tiny_pack_dir` fixture. BMX-14 changes the fixture's seed only if its sixth criterion needs it |
| `air_llm/airllm/bonsai_mlx/hadamard.py` | BMX-05, then BMX-06 | BMX-06 only appends the embedding class |
| `air_llm/tests/test_bonsai_hadamard.py` | BMX-05, then BMX-06 | BMX-06 only appends the embedding tests |
| `air_llm/tests/test_bonsai_package_init.py` | BMX-23, then BMX-24 | BMX-24 only appends one test (it is blocked by BMX-06, so `hadamard.py` has all four names) |
| `air_llm/airllm/bonsai_mlx/model.py` | BMX-13, then BMX-14, then BMX-15 | A chain |
| `air_llm/airllm/bonsai_mlx/source.py` | BMX-13, then BMX-17 | BMX-17 replaces the "not a local pack directory" error branch |
| `air_llm/tests/test_bonsai_model_init.py` | BMX-13, then BMX-17 | BMX-17 changes the one assertion in `test_missing_files` that pins that branch |
| `air_llm/airllm/__init__.py` | MXP-05, then BMX-16, then MTC-02 | Each is a blocker of the next. MXP-05 inserts a guard above line 8. BMX-16 adds one import inside the darwin branch (lines 8 to 10). MTC-02 rewrites both branches to call one export function and keeps the two earlier edits |
| `air_llm/airllm/auto_model.py` | BMX-16, then MTC-05 | BMX-16 adds the Bonsai routing; MTC-05 adds the `backend` keyword around it and one sentence to the gate error |
| `air_llm/airllm/airllm_base.py` | MTC-03, then MTC-04 | Two statements in `__init__`, both before the split; a chain |
| `README.md` | MXP-08, then BMX-22, then MTC-08 | BMX-22 adds a subsection to the macOS section that MXP-08 rewrites; MTC-08 adds a second subsection before it and changes one item of the limits list |
| `air_llm/airllm/airllm_llama_mlx.py` | LMX-02, LMX-03, LMX-04, LMX-05, LMX-06, then MTC-09 | A chain. MTC-09 adds one statement to the constructor that LMX-06 rewrites |
| `air_llm/tests/test_mlx_rope_theta.py` | LMX-02, then LMX-03, then LMX-04 | Each appends tests |
| `air_llm/tests/test_mlx_input_types.py` | MXP-01, then LMX-05 | MXP-01 changes the skip condition; LMX-05 adds a test |
| `air_llm/tests/test_mlx_import_regression.py` | LMX-06 only | Listed because it is an existing file |
| `air_llm/tests/test_mlx_llama_generate.py` | LMX-01, then LMX-03, then LMX-04, then LMX-05, then LMX-06 | Each appends tests; LMX-05 also replaces `test_missing_max_new_tokens_raises_today` |
| `air_llm/airllm/utils.py` | LMX-07, then LMX-08 | Different functions; kept as a chain to avoid merge work |

`air_llm/airllm/persist/model_persister.py` (MTC-01), `air_llm/airllm/airllm_lora.py` (MTC-06), `air_llm/inference_example.py` (MTC-07) and `air_llm/airllm/_exports.py` (MTC-02) are each changed by one unit only. `air_llm/airllm/bonsai_mlx/__init__.py` is changed by BMX-23 only. No MTC unit changes `air_llm/airllm/utils.py` or a file under `bonsai_mlx/`. MTC meets LMX in one file (`airllm_llama_mlx.py`, MTC-09 after LMX-06) and BMX in the three rows above.

No BMX unit changes `air_llm/airllm/utils.py`, `air_llm/airllm/persist/mlx_model_persister.py`, `air_llm/airllm/airllm_llama_mlx.py`, `air_llm/airllm/airllm_base.py` or `air_llm/airllm/airllm_lora.py`. So the `BMX` and `LMX` modules never meet in a file.

### Critical path to the M4 demo

```
MXP-01 ─┬─ BMX-02 ───────────────┐
        └─ BMX-23 ─┬─ BMX-03 ────┴─ BMX-04 ─┬─ BMX-13 ─────────────┐
                   ├─ BMX-01 ─┬─────────────┘                      │
                   ├─ BMX-05 ─┼─ BMX-08 ─┐                         │
                   │          ├─ BMX-10 ─┴─ BMX-11 ────────────────┼─ BMX-14 ─ BMX-15 ─┐
                   ├─ BMX-07 ─┘ (into BMX-08)        BMX-06 ───────┘                   ├─ BMX-18  ══> M4
                   ├─ BMX-09 ── (into BMX-10)                                          │
                   └─ BMX-12 ───────────────────────────────── (into BMX-15)           │
MXP-05 ──────────────────────────────────────── BMX-16 (also needs BMX-13) ────────────┘
```

The longest chain **to M4** has eight units: MXP-01 → BMX-23 → BMX-05 → BMX-10 → BMX-11 → BMX-14 → BMX-15 → BMX-18. The chain MXP-01 → BMX-23 → BMX-03 → BMX-04 → BMX-13 → BMX-14 → BMX-15 → BMX-18 has the same length. Over all code units the longest chain has ten: the first path, then BMX-22 → MTC-08. **Twenty units** are needed for the demo, the blocker closure of BMX-18 with BMX-18 itself: MXP-01, MXP-05, BMX-23 and BMX-01 … BMX-18 without BMX-17. Compared with the earlier 18: MXP-05 was added as a hard blocker of BMX-16, and BMX-23 as the owner of the package file. BMX-17, BMX-19 … BMX-22, BMX-24, MXP-02 … MXP-04, MXP-06 … MXP-08, all `LMX` units, all `MTC` units and all `DAM` units are off the critical path. MTC-02 and MTC-05 come after BMX-16, MTC-08 after BMX-22 and MTC-09 after LMX-06; no BMX unit waits for an MTC unit.

## Verified facts

`CHECKED` in a unit means the planner read the cited line or ran a probe on the planning host (aarch64 Linux, glibc 2.39, Python 3.12.3, `mlx` 0.32.5 with `mlx-cpu` 0.32.5, NumPy 2.5.5, safetensors 0.8.0, torch 2.15.0+cpu, transformers 5.24.1). `ASSUMED` means it was not run; the list after the table collects those.

| ID | Fact | How it was checked |
|---|---|---|
| V1 | PyPI `mlx` 0.32.5 **has** `manylinux_2_35` wheels for aarch64 and x86_64, for CPython 3.10 to 3.15. `pip install "mlx[cpu]"` installs `mlx` and `mlx-cpu`. `import mlx.core` works; the default device is `cpu`; `mx.metal.is_available()` is False. `mlx-cpu` alone holds only the C++ library and gives no `mlx.core` | PyPI JSON; install in the venv; probe |
| V2 | `mx.hadamard_transform(x, scale=1/sqrt(n))` equals `x @ scipy.linalg.hadamard(n).T / sqrt(n)` (max error 3e-6 for n = 512) and is its own inverse. Sizes 128, 256, 384 and 1536 are accepted | Probe |
| V3 | `mx.quantize`, `mx.dequantize` and `mx.quantized_matmul` run on CPU with `bits=2`, `group_size=128`. Packed layout: each `uint32` holds 16 codes, code `i` is `(w >> 2*i) & 3`; the value is `code * scale + bias` with one scale and one bias per group of 128 inputs. `quantized_matmul` with a float16 `x` returns float16; with a float32 `x` and float16 scales it returns float32 | Probe; probe on the real `gate_proj` |
| V4 | `mx.fast.rms_norm(x, None, eps)` equals `x / sqrt(mean(x^2) + eps)`. A float16 input with a float32 weight gives a float32 output, for `mx.fast.rms_norm` and for `nn.RMSNorm` | Probe |
| V5 | `mx.fast.scaled_dot_product_attention` runs on CPU with `mask="causal"` and with fewer key/value heads than query heads. Query head `h` uses key/value head `h // (Hq / Hkv)` (error 1.5e-7 against that NumPy reference; the tiled mapping is wrong) | Probe |
| V6 | A depthwise `nn.Conv1d(C, C, K, groups=C, bias=False)` has weight shape `(C, K, 1)` and computes `out[t, c] = sum_j in[t + j, c] * w[c, j, 0]` | Probe |
| V7 | `safetensors.safe_open(path, framework="mlx")` returns `uint32`, `float16` and `float32` tensors with their stored dtype. `framework="numpy"` gives the same data. `mx.load` and `mx.save_safetensors` keep the dtypes | Probe |
| V8 | `nn.Module.load_weights(list_of_pairs, strict=True)` raises `ValueError` for a missing name, an extra name and a wrong shape. It does **not** check the dtype | Probe |
| V9 | mlx-vlm `gated_delta.py` imports on Linux; its Metal kernels are `None`. `gated_delta_chunked` equals `gated_delta_ops` to 2.3e-7 for T = 150 in float32. A state carried over single steps equals the one-shot state | Probe that loads the file by path |
| V10 | (Re-run with `mrope_section` `[6, 5, 5]`, the tiny pack's value.) The mlx-vlm reference (`LanguageModel` with the packed modules swapped in) runs on Linux CPU with the tiny config of `modules/bonsai-mlx.md` (4 layers in the probe): prefill of 5 tokens in 1.8 s, then decode. Cache: GDN layers hold `[conv (1, 3, conv_dim) float32, state (1, Hv, Dv, Dk) float32]`; the attention layer holds keys `(1, n_kv, capacity, head_dim)` with offset 8 after 5 + 3 tokens | Probe in the second venv |
| V11 | `AutoConfig.from_pretrained(<pack>)` raises `ValueError` ("does not recognize this architecture"). `AutoTokenizer.from_pretrained(<pack>)` works without `trust_remote_code`; `<|im_end|>` is 248046 and `<|endoftext|>` is 248044 | Probe |
| V12 | A `tokenizers` `WordLevel` vocabulary with sparse ids (`"<|im_end|>": 248046`) saved as `tokenizer.json`, plus a `tokenizer_config.json` with `tokenizer_class: PreTrainedTokenizerFast`, loads with `AutoTokenizer`. `decode` skips ids that are not in the vocabulary | Probe |
| V13 | Baseline test run, see "The Linux venv" | Run |
| V14 | The real pack is usable on the planning host in 3 GB of RAM, one component at a time: the header (2390 keys) opens in 0.06 s; `layers.0.mlp.gate_proj` on 8 tokens takes 0.9 s; `lm_head` on 1 token takes 2.1 s; the peak RSS of the probe is 1.56 GB | Probe |
| V15 | Pack header: metadata `{"format": "mlx"}`; 2390 tensors; 2057 keys under `language_model.` (64 layers of 32 keys, `embed_tokens` 4, `lm_head` 4, `norm` 1) and 333 under `vision_tower.`. Layer 0 is 109,990,784 bytes. Packed `weight` is U32 `[out, in/16]`, `scales` and `biases` are F16 `[out, in/128]`, `signs` is F32 `[in]`. `conv1d.weight` is F32 `[10240, 4, 1]`. Norm weights, `A_log`, `dt_bias`, `in_proj_a.weight` and `in_proj_b.weight` are F32. `config.json` lists 402 packed modules, all with block 1024 and dtype `float16`; one has `embedding: true` (`model.embed_tokens`) | Header read with `struct` and `json` |
| V16 | `nn.RoPE.__init__(self, dims, traditional=False, base=10000, scale=1.0, freqs=None, partial_rotary_factor=None)` in mlx 0.32.5 | `inspect.signature` |
| V17 | With the real `mlx` imported first, `tests/test_mlx_rope_theta.py` passes (3 tests) and `airllm.airllm_llama_mlx` imports on Linux. Without that, the file installs a mock `mlx` in `sys.modules` (lines 22 to 51) | Run; read |

| V18 | The `freqs` argument of `nn.RoPE` is the **wavelength** of each pair, not the inverse frequency. With `freqs = 1 / inv_freq`, `nn.RoPE(16, traditional=False)` equals the NumPy half-split rotation by `pos * inv_freq` (dim `i` pairs with `i + 8`) to 2e-7, and equals plain `nn.RoPE(base=...)`. Passing `inv_freq` itself gives an error of 7.3. `transformers.modeling_rope_utils._compute_llama3_parameters` exists in transformers 5.24.1 | `mlx/nn/layers/positional_encoding.py` lines 29 and 77 to 78; probe |
| V19 | With a `chat_template` of `{% for m in messages %}{{ m['content'] }}{% endfor %}` in the tiny `tokenizer_config.json`, `apply_chat_template([{"role": "user", "content": "a b c"}], add_generation_prompt=True, return_tensors="np", return_dict=False)` returns `[[1 2 3]]` | Probe |

### Assumed, not checked

| ID | Assumption | Unit that depends on it |
|---|---|---|
| A1 | `AirLLMLlamaMlx` runs on Linux when the persister global is patched to `MlxModelPersister` | LMX-01 |
| A2 | Metal gives the same results as the CPU backend for the ops used, within the tolerances of the tests | DAM-01, DAM-02 |
| A3 | A random tiny pack with the fixture's init gives finite logits and eight distinct greedy tokens through the new class. The mlx-vlm reference gave four distinct tokens for the same init (V10) | BMX-02, BMX-14, BMX-18 |
| A4 | `safe_open(...).get_tensor(key)` reads only that tensor from disk, so the peak memory of `load(component)` is close to the component size | BMX-04, DAM-03 |
| A5 | The full real-pack forward for a short prompt finishes in minutes on 6 CPU cores and stays under 3 GB | BMX-21 |
| A6 | The second venv can also import `airllm` after torch is installed in it | BMX-19 |
| A7 | For text-only input, the mRoPE of the reference with three equal position rows equals plain RoPE on the first 64 dims. This follows from `rope_utils.py` lines 1138 to 1141 and 1339 to 1357; it is proved numerically by BMX-19 | BMX-07 |
| A8 | `huggingface_hub.snapshot_download(..., allow_patterns=[...])` downloads only the listed files | BMX-17 |
| A9 | `transformers.modeling_rope_utils._compute_llama3_parameters` exists under that name in the whole range 4.49 to 5.x (CHECKED for 5.24.1 only), and the llama3 formula written in LMX-03 equals it (the test decides) | LMX-03 |
| A12 | `mlx_vlm.load` accepts the pack directory, and its language model gives logits for given token ids, so `reference_run` can be written | BMX-20, DAM-02 |
| A13 | The reference `LanguageModel` accepts exactly the tiny pack's language keys with `load_weights(strict=True)` | BMX-19 |
| A10 | The runner labels `ubuntu-latest` and `macos-14` exist and `macos-14` is arm64 | MXP-06, MXP-07, DAM-08 |
| A11 | `mlx>=0.32.4` is a sufficient floor (it is the floor of mlx-vlm, `requirements.txt` line 1) | MXP-04 |

## Open points

OP1 to OP10 of round 1 are decided, provisionally, in [`plans/DECISIONS.md`](../plans/DECISIONS.md). The units follow that file. Short form:

| ID | Decision | Units |
|---|---|---|
| OP1 | `generate` is greedy by default. `do_sample` is the caller's argument, default False; the pack's `do_sample: true` is not read as a default. With `do_sample=True`: `temperature` 1.0, `top_k` 20, `top_p` 0.95 from the pack | BMX-12, BMX-15, BMX-22 |
| OP2 | The Llama/Mistral changes stay, as module `LMX`, off the critical path, in the waves above. No BMX unit depends on an LMX unit | LMX-01 … LMX-08 |
| OP3 | Only the chunked gated-delta path is ported. No Metal kernel. DAM-04 measures | BMX-09, DAM-04 |
| OP4 | Every component is reloaded for every token. No resident mode | BMX-14 |
| OP5 | The Bonsai class reads `model.safetensors` in place: no split, no change to `MlxModelPersister` or `utils.py` | BMX-03, BMX-04 |
| OP6 | Decided by the owner: F1, F3, F9 and F10 get units. Units created in module `MTC` (MTC-01 … MTC-08) with the deferred checks DAM-09 and DAM-10. This replaces the earlier "not planned" choice; `airllm_base.py` and `airllm_lora.py` are now changed by MTC-03, MTC-04 and MTC-06 | MTC-01 … MTC-08, DAM-09, DAM-10 |
| OP7 | `generate` returns a `str`; `generate_ids` returns ids; neither returns the EOS token | BMX-15 |
| OP8 | `AirLLMBonsaiMlx` is exported from `airllm` on darwin only | BMX-16 |
| OP9 | The tag `ci-remote` exists, for DAM-08 only | DAM-08 |
| OP10 | Batch size 1; one prefill call; `ValueError` for a wrong shape, a second prefill and a position beyond `max_position_embeddings` | BMX-14, BMX-15 |
| S1 | `AutoModel`: a local directory is read first; for a repo id the existing `AutoConfig` path runs first and `config.json` is fetched only when it fails; the original error is re-raised when the fallback fails | BMX-16 |
| S2 | `rope_theta` falls back to 10000 with a warning | LMX-02 |

Still open: nothing. MTC-OP1, MTC-OP2 and MTC-OP3 are decided in `plans/DECISIONS.md` (Navigator decisions, delegated by the owner) and recorded in `modules/mac-torch-compat.md`: one persister per process checked in both directions, no automatic torch fallback, compression rejected.

## Traceability

| Doc ID | Unit | Note |
|---|---|---|
| B1, F11 | BMX-16 | |
| B17, N5 | — | These two IDs do not exist in the doc. The B series is B1 to B16, B18, B19; the N series is N1 to N4, N6 to N10 |
| B2 | BMX-11 | |
| B3, B4, B6 | BMX-08 | B3 config field in BMX-01 |
| B5 | BMX-07, BMX-01 | |
| B7 | — | OPTIONAL. Out of scope: text-only input |
| B8 | BMX-10, BMX-11 | NOT NEEDED becomes a rule: norm weights are used as stored, no `+1` shift |
| B11, B16 | BMX-01, BMX-03 | NOT NEEDED becomes a check: vision and MTP keys are ignored or rejected |
| B9, N8, N10 | BMX-04 | |
| B10, N1 | BMX-05 | |
| N2 | BMX-06 | |
| B12, B13 | — | DONE in the doc |
| B14, B15 | BMX-12, BMX-15 | |
| B18, F12 | BMX-03 | |
| B19, N7 | BMX-10 | Head mapping in BMX-09 |
| N3 | BMX-10, BMX-08, BMX-11 | |
| N4, N6 | BMX-09 | Metal kernel: OP3 |
| N9 | BMX-01 | |
| L1 | LMX-02 | |
| L12 | LMX-03 | |
| L2 | LMX-04 | |
| L3, L4, L11 | LMX-05 | |
| L8, L9, L10, P14 | LMX-06 | |
| L5, F13 | LMX-07 | |
| L6, L7 | LMX-08 | |
| P1, P2, F6 | MXP-04 | |
| P4, F7 | MXP-05 | Intel check: DAM-05 |
| P6 | MXP-02 | |
| P7 | MXP-01 | |
| P8 | MXP-01 (skip condition), MXP-03 (network call, class names) | |
| P9 | LMX-01 | |
| P10 | MXP-07 | First run: DAM-08 |
| P11 | MXP-06 | First run: DAM-08 |
| P3, P5, P12, P13, P15, F8 | MXP-08 | |
| P16 | — | No change needed |
| P17 | — | Already fixed by commit `71d7134` (CHECKED: `README.md` line 192) |
| F1 | MTC-01, MTC-02, MTC-03, MTC-05, MTC-09 | Opt-in torch route on macOS; one backend per process in both directions. Run on MPS: DAM-09 |
| F3 | MTC-04 | Clear error without CUDA. On a Mac: DAM-10 |
| F9 | MTC-02 (export), MTC-06 (default device) | LoRA on MPS: DAM-10 |
| F10 | MTC-07 (script), MTC-02 (the import it used) | On a Mac: DAM-10 |
| F2 | BMX-16 | Lifted for the Bonsai pack only |
| F4 | BMX-04, BMX-05 | For the Bonsai pack only |
| F5 | MXP-08 (documented as unsupported, with P15), DAM-06 (failure point) | |
| Section 10 points | DAM-01 … DAM-07 | |
| Review section 6, "whether the MPS route works after a fix" | DAM-09 | |
