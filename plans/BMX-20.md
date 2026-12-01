---
id: BMX-20
title: "scripts/bonsai_check.py: logits, tokens, times and peak memory, with an mlx-vlm comparison"
unit: units/BMX-20-check-script.md
module: bonsai-mlx
phase: phase:hardening
milestone: M5
based_on: 4358618
status: planned
---

# BMX-20 — Plan: check script

This plan implements `units/BMX-20-check-script.md`. It adds two files, `scripts/bonsai_check.py` and `air_llm/tests/test_bonsai_check_script.py`. It changes no product code and no other file. It is based on HEAD `4358618` with a clean tree. The files of section 2 changed between `e6aa8cd` and `4358618` only in `units/DAM-02-bonsai-output-vs-mlx-vlm.md` (step 3) and `plans/DECISIONS.md` (one line); `git diff --name-only` over `scripts`, `air_llm/airllm/bonsai_mlx`, the test fixtures and the unit files of this plan shows nothing else.

Revised at HEAD `8a01d9d`, which adds only this plan to `4358618`. The revision changed three things: every test run passes `--pack` explicitly, because the default is the real 27B pack present on this host (D19, section 4); the precondition of the EOS test requires `s[0..3]` pairwise distinct (D21); and the optional Linux probe in the second venv (old step 7) is removed, because that venv has no torch and `import airllm` needs torch on Linux (C-17). No unit file was changed.

Eight findings come first. None needs a person; each is settled in section 1 or in section 8.

1. **The unit's note on `runtime/vision_artifact.py` is wrong.** The unit says that loader "has no schema check" (A12). It does check: lines 19 to 27 of `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/runtime/vision_artifact.py` reject any `model_type` other than `prism_hadamard_qwen35`, a config without `components.vision`, and a `base_model_type` other than `qwen3_5`. That loader also builds mlx-vlm's `qwen3_5` model, not the prism class. A12 stays ASSUMED. Nothing in this plan relies on the note.
2. **Exit status 2 has two meanings in the documents.** The unit says 2 means "`mlx_vlm` cannot be imported". DAM-02 says 2 means "mlx-vlm could not load the pack". The plan makes 2 cover every failure inside `reference_run`. Both sentences stay true (D14, O-2).
3. **The unit leaves some behaviour undefined.** The plan decides: `stopped_at_eos`, the `decode_seconds_per_token` value when there is no decode step, the rank-wise `max_top_logit_diff`, how `--prompt-tokens` meets `--raw`, the pack check and exit status 3, and that memory is read before the reference loads (section 1).
4. **Exit status 1 must mean only "mismatch".** Without a pack check, a missing pack reaches `resolve_pack_dir` with a path string, which calls the Hub and fails with a repo-id error. A Python traceback also exits 1. The plan adds exit status 3 for these cases (D15, D14, O-1).
5. **Python exits 2 for a missing script file.** So test 7 (exit 2 without `mlx_vlm`) would pass before the change for the wrong reason. Its red-run check is the text `mlx_vlm` on stderr (D20).
6. **Criterion 9 is a command, not a test.** The plan adds `test_help_names_every_argument`, so every criterion has one test (O-9).
7. **DAM-01 runs the whole suite on Apple silicon.** A literal `device == "cpu"` assertion would fail there under Metal. Test 1 compares `device` with `metal_available` instead (O-8). BMX-18 made the same choice (`plans/BMX-18.md` O2).
8. **`peak_rss_mb` and `mlx_peak_memory_mb` are process-wide peaks.** `mlx_vlm.load` of the real pack loads about 8.6 GB after the Bonsai run. So memory and time are read before `reference_run` is called (D8, O-6).

## 1. Decisions obeyed, and their sources

| # | Decision | Source | Status |
|---|---|---|---|
| D1 | Two new files only. The script puts `<repo>/air_llm` on `sys.path` itself, so it runs from any working directory. `REPO = Path(__file__).resolve().parent.parent`, as in `scripts/apple_silicon_check.py` line 35. | Unit Scope 1; `scripts/apple_silicon_check.py` line 35 | CHECKED (C-5) |
| D2 | `--pack` defaults to `os.environ["BONSAI_PACK_DIR"]` when set, else `REPO/.models/Ternary-Bonsai-2.5-27B-mlx-2bit`. The script keeps its own copy of this rule. It must not import `air_llm/tests/bonsai_fixtures.py`. | Unit Scope 2; `air_llm/tests/bonsai_fixtures.py` lines 208 to 212 | CHECKED (C-8) |
| D3 | Greedy only. The own run is `generate_ids` written out with the class's parts: `make_cache()`, then `forward(prompt, cache)`, then `forward(mx.array([[tok]]), cache)` per token. The choice is `mx.argmax(logits, axis=-1).item()`, the call that `sample_next` makes at temperature 0. The script never calls `generate`, `generate_ids` or `sample_next` for the stream. | Unit Decisions 1 and 2; `model.py` lines 139 to 150; `sampling.py` lines 56 and 57; `plans/DECISIONS.md` OP1 and the Navigator entry "Torch import and default decoding" | CHECKED (C-6) |
| D4 | One stop rule for both sides. One helper, `_greedy(first_logits, feed, max_new_tokens, eos)`, serves the own run and `reference_run`. A token in the EOS set ends the loop and is not returned. There is no forward after the last token. The EOS set is `tuple(model.generation_defaults.eos_token_ids)`. | Unit Decisions "One stop rule for both sides"; BMX-15 Scope 5 to 8 and criterion `test_no_extra_forward`; OP7 | CHECKED (C-14) |
| D5 | `stopped_at_eos` is true when the loop broke on an EOS token. With D4 this equals `len(generated_ids) < max_new_tokens`. | Unit names the key but not its meaning; the BMX-15 loop | Plan choice (O-4) |
| D6 | Prompt ids. Without `--raw`: `apply_chat_template([{"role": "user", "content": TEXT}], add_generation_prompt=True, return_tensors="np", return_dict=False)`. With `--raw`: `model.tokenizer(TEXT, return_tensors="np")["input_ids"]`, the call BMX-18 uses. `--prompt-tokens N` always uses the raw tokenization of `TEXT`, repeated and cut to N, whether or not `--raw` is given. Both sides receive the same list of Python ints. An empty raw tokenization exits with status 3. | Unit Scope 3 and 4; BMX-18 unit criteria 2 and 4; DAM-03 and DAM-04 pass `--raw` with `--prompt-tokens` | Unit text; the `--prompt-tokens` rule is a plan choice (O-5) |
| D7 | `prefill_seconds` is the duration of the first `forward` call, which evaluates its logits (`model.py` line 104). `decode_seconds_per_token` is the mean duration of the `forward(tok)` calls. There are `len(out) - 1` of them, as in `generate_ids`. With no decode step the value is `null`. | Unit Decisions and Report; BMX-15 `test_no_extra_forward` | Unit text; `null` is a plan choice (O-12) |
| D8 | `peak_rss_mb` is `ru_maxrss` divided by 1024 on Linux and by 2**20 on darwin. `mlx_peak_memory_mb` is `mx.get_peak_memory() / 2**20`. Both are read at the end of the own run, before `reference_run`. | Unit Report; probe C-9; plan choice for the timing (O-6) | CHECKED for Linux (C-9). Darwin bytes ASSUMED (A-5) |
| D9 | Report keys: the 13 of the unit's Report without the compare keys (`mlx_version`, `device`, `metal_available`, `pack`, `prompt_token_count`, `first_step_top`, `generated_ids`, `generated_text`, `stopped_at_eos`, `prefill_seconds`, `decode_seconds_per_token`, `peak_rss_mb`, `mlx_peak_memory_mb`). With `--compare-mlx-vlm` add `reference_ids`, `reference_first_step_top`, `ids_match`, `max_top_logit_diff`. `mlx_version` is `importlib.metadata.version("mlx")`. `metal_available` is `mx.metal.is_available()`. `device` is `"cpu"` when `mx.default_device().type == mx.DeviceType.cpu`, else `"gpu"`. Every value is a plain `int`, `float`, `bool`, `str`, list or `None` before `json.dumps`. | Unit Report; probe C-9; BMX-18 plan C5 | CHECKED (C-9, C-13) |
| D10 | `first_step_top` is the `N` largest first-step logits as `[token_id, logit]`. They come from float32 logits converted to NumPy, with a stable sort on the negated values. The first entry is the index that `mx.argmax` picks, unless two logits tie. | Unit Scope 3 (`--show-top`); plan choice | Tie behaviour ASSUMED (A-4) |
| D11 | `reference_run(pack_dir, token_ids, max_new_tokens, show_top, eos_token_ids) -> dict` returns `{"ids": [...], "first_step_top": [...]}`. Its only `mlx_vlm` import is inside it. `main` calls it by its module-global name with keyword arguments, so a test can replace it by assignment. | Unit Scope 3 and "Structure" | Unit text |
| D12 | The reference side: `mlx_vlm.load(str(pack_dir))` returns `(model, processor)`. The language model is `model.language_model`, its cache is `lm.make_cache()`, and the first logits are `lm(mx.array([token_list]), cache=cache).logits[:, -1, :]`, cast to float32. Each later step calls `lm(mx.array([[tok]]), cache=cache)`. Choice by `_greedy`, as on the own side. | Unit Decisions ("The exact mlx-vlm calls are the implementer's choice"); `mlx_vlm/utils.py` line 894; `mlx_vlm/models/prism_hadamard_qwen35/prism_hadamard_qwen35.py` lines 86 to 119; `mlx_vlm/models/qwen3_5/language.py` lines 1477, 1715, 1925 and 2046 | ASSUMED (A-1, A-2) |
| D13 | Verdict. Exit 1 when `own[0][0] != ref[0][0]`, or `ids_match` is false, or `not (max_top_logit_diff <= tol)`. The last form makes a NaN a mismatch. `max_top_logit_diff` is the maximum over ranks `i` of `abs(own[i].logit - ref[i].logit)`. | Unit Scope 3 (exit 1) and Decisions bullet 4; the rank-wise form is a plan choice (O-3) | Plan choice |
| D14 | Exit status. 0: ran, and matched when compared. 1: mismatch (D13). 2: `reference_run` raised anything, ImportError included; the traceback goes to stderr. 3: the pack directory lacks `config.json` or `model.safetensors`; the own run raised anything (traceback on stderr); or the raw tokenization is empty. argparse errors keep argparse's 2. These include `--max-new-tokens` or `--show-top` below 1 and `--prompt-tokens` below 1. | Unit Scope 3 (exit 1 and exit 2); DAM-02 Decisions ("Status 2 means mlx-vlm could not load the pack"); plan choice for the rest (O-1, O-2, O-11) | Plan choice |
| D15 | The pack is checked before the class is built. `is_file()` must hold for `config.json` and `model.safetensors` under the path. A missing directory fails the same way. This keeps `resolve_pack_dir` from receiving a path string, which it would send to the Hub. | BMX-17 D4 and D5; `air_llm/airllm/bonsai_mlx/source.py` lines 7 to 16 | CHECKED (C-7) |
| D16 | Output. A text report: one `key: value` line per key, `first_step_top` and `generated_ids` each on their own lines, and a verdict line when compared. With `--json PATH` the JSON is written after the text and before the verdict is returned, so exit 1 still leaves the report. Nothing is written otherwise, and nothing goes into the pack. | Unit Scope 4 ("writes no file unless `--json` is given") | Unit text; the order is a plan choice |
| D17 | `--logit-tol` is a float, default `DEFAULT_LOGIT_TOL = 0.05`, a module constant. The real-pack bar is applied by DAM-02 on a Mac and is not run here. | Unit Decisions bullet 4; `modules/bonsai-mlx.md` line 312 | Unit text |
| D18 | `mlx_vlm` is imported only inside `reference_run`. `mlx.core`, `numpy`, `json`, `argparse`, `time`, `resource` and `airllm.bonsai_mlx.model` are imported at the top of the script. | Unit "Structure" and Decisions; `modules/bonsai-mlx.md` "Reference" (the new code must not import mlx-vlm) | Unit text |
| D19 | Test environment. Every run of the script in a test, subprocess or in-process `main`, passes `--pack` explicitly with `tiny_pack_dir` or a copy of it; only test 9 (`--help`) omits it. Without `--pack` the script would use `BONSAI_PACK_DIR` or the real 27B pack under `.models/`, which exists on this host (C-12). The subprocess tests run `sys.executable` with `PYTHONDONTWRITEBYTECODE=1`, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The run tests use `cwd=REPO`; test 8 uses an empty temporary directory as `cwd`. In-process tests load the script by path inside the test function and call `pytest.importorskip("mlx.core")` first. | `units/README.md` "Testing principles" (no network, nothing written into the repository); `modules/bonsai-mlx.md` "Testing principles"; `air_llm/tests/test_bonsai_automodel.py` line 70 (the `_run_child` pattern) | Unit text; the environment variables are a plan choice |
| D20 | Test 7 is skipped when `importlib.util.find_spec("mlx_vlm")` is not None. Otherwise it asserts exit status 2 and the text `mlx_vlm` on stderr. | Unit criterion 7 ("in the first venv"); plan choice (O-10) | Plan choice |
| D21 | No test hard-codes a generated token. Expected ids come from `generate_ids` or from another run. The EOS test builds `s` at run time and checks its precondition: `s[0..3]` pairwise distinct and none in the EOS set. Distinctness of `s[3]` from `s[0..2]` is needed: if `s[j] == s[3]` for some `j < 3`, the swap of rows `s[3]` and 248046 makes step `j` pick 248046, and the stop comes before step 3. This is the precondition form of BMX-15 (`plans/BMX-15.md` D20, `len(set(s)) == 8`), which also holds. | BMX-14 criterion (distinct greedy tokens); BMX-15 criterion `test_stops_at_eos_248046` | Plan choice |

## 2. Facts checked and assumed

### 2.1 Checked

- **C-1 The unit.** `blocked_by` is `[BMX-15]`, and BMX-15 is done (the task's list of merged units; `plans/DECISIONS.md`, "BMX-15 review"). `parallel_with` is `[BMX-18, MTC-05]`, the rest of wave 7 (`units/README.md` line 154). `unblocks` is `[BMX-21, DAM-02, DAM-03, DAM-04]`. Each of those lists BMX-20 in its own `blocked_by` (`units/BMX-21-real-pack-cpu-smoke.md` line 8; `units/DAM-02-bonsai-output-vs-mlx-vlm.md`, `units/DAM-03-bonsai-peak-memory.md` and `units/DAM-04-bonsai-speed.md`, each line 8).
- **C-2 Unit history.** `git log -- units/BMX-20-check-script.md`: `e725026`, `26ba761`, `a2a4339`. `a2a4339` removed LMX-08 from `parallel_with` (LMX-08 is in wave 1). The unit has no change note and no `## Result` section.
- **C-3 Module.** `modules/bonsai-mlx.md` line 39 (`BMX-20 check script (needs 15)`); lines 273 to 290 (I8, the class interface); line 312 (the parity bars: 1e-3 on the tiny pack owned by BMX-19, 0.05 on the real pack owned by BMX-20); lines 307 to 314 ("Testing principles"). `modules/deferred-apple-manual.md` line 37 names this script as the tool of the Bonsai checks.
- **C-4 Shared files.** A grep of the `Files` sections of `units/` names `scripts/bonsai_check.py` or `test_bonsai_check_script.py` only in BMX-20. The other units mention the script only in their commands (DAM-02, DAM-03, DAM-04, BMX-21). No other unit's `Files` names a file under `scripts/`. The table "Files that more than one unit changes" (`units/README.md` lines 163 to 181) has no row for either new file.
- **C-5 Existing script.** `scripts/apple_silicon_check.py`: `REPO` at line 35, `--hash-pack` at line 343 (the unit's cite holds), read-only (`units/DAM-01-apple-host-and-suite.md` line 34). No test imports it, and no test covers any script under `scripts/`. No unit changes it.
- **C-6 Code at `4358618`.** `air_llm/airllm/bonsai_mlx/` is unchanged since `e6aa8cd`. `model.py`: constructor lines 31 to 55 (`resolve_pack_dir` at line 51; config, weights, tokenizer and `generation_defaults` at lines 52 to 55); `make_cache` at lines 57 and 58; `forward` at lines 66 to 110 (shape and offset checks at lines 67 to 74; logits evaluated at line 104 as float32); `generate_ids` at lines 112 to 151 (greedy branch at lines 139 and 140; the loop at lines 144 to 150, with no forward after the last token). `sampling.py` lines 56 and 57: at temperature 0 the sampler is `mx.argmax(logits, axis=-1)`. `__init__.py` line 47 exports `AirLLMBonsaiMlx` from `model`.
- **C-7 `source.py` at HEAD.** Lines 7 to 16: a path that is not a directory goes to `snapshot_download` with `allow_patterns`; the two file checks follow (BMX-17 plan C-5 read `loader.py` lines 34 to 41: `open` reads the header only, so the class holds no weight tensor between calls).
- **C-8 Test fixtures.** `air_llm/tests/bonsai_fixtures.py`: `EOS_IDS` line 17; the tiny tokenizer is a `WordLevel` with a `Whitespace` pre-tokenizer and no post-processor (lines 162 to 171), so raw tokenization of `"a b c"` is `[1, 2, 3]` with no special ids (checked by reading; BMX-02 criterion 7 says the same); `swap_lm_head_rows(src, dst, a, b)` at line 180; `real_pack_dir()` at lines 208 to 212.
- **C-9 Probe, first venv.** `$HOME/.venvs/airllm-bonsai/bin/python -I -B`, no weights, no files written: `importlib.metadata.version("mlx")` is `0.32.5`; `mx.default_device()` prints `Device(cpu, 0)`; `mx.metal.is_available()` is False; `hasattr(mx, "get_peak_memory")` is True; `importlib.util.find_spec("mlx_vlm")` is None (so test 7 runs in this venv); `resource.getrusage(RUSAGE_SELF).ru_maxrss` is `21440` for a bare process with mlx imported, a kilobyte count on Linux; `np.array` of an mlx float32 array works; `mx.array(np.array([[1, 2, 3]]))` is int64 with shape `(1, 3)`; `mx.argmax(..., axis=-1).item()` and `.tolist()` work.
- **C-10 Probe, second venv.** `$HOME/.venvs/airllm-bonsai-vlm/bin/python -I -B`: `import mlx_vlm.utils` works; `torch` is absent. `inspect.signature(mlx_vlm.utils.load)` is `(path_or_hf_repo: str, adapter_path, lazy: bool = False, revision, strict: bool = True, sharding_group, progress_callback, **kwargs) -> (Module, ProcessorMixin)`. Source: `mlx_vlm/utils.py` line 894. The prism model is `class Model(Qwen3_5Model)` at `mlx_vlm/models/prism_hadamard_qwen35/prism_hadamard_qwen35.py` line 86, with `self.language_model` at lines 89 and 119. In `mlx_vlm/models/qwen3_5/language.py`: `class LanguageModel` at line 1477, `__call__(inputs, inputs_embeds, mask, cache, **kwargs)` at line 1715, `LanguageModelOutput` returned at line 1925, `make_cache` at line 2046.
- **C-11 Pack files.** `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/quickstart.py` line 59 is `from mlx_vlm import generate` (the unit's cite holds). The pack's generation path loads the model with its own `load_vl_model(PACK)`, not with `mlx_vlm.load`. `runtime/vision_artifact.py` lines 19 to 27 are the schema checks described in finding 1.
- **C-12 Real pack, names and sizes only.** `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/` holds the six pack files, `runtime/`, `mtp/`, `quickstart.py` and the rest. `model.safetensors` is 8,595,477,990 bytes. It was not opened, and no weight was loaded.
- **C-13 BMX-18.** Its unit criteria 2 and 4 use `model.tokenizer(..., return_tensors="np")` and `apply_chat_template(..., return_dict=False)`, the same calls as D6. `plans/BMX-18.md` line 40 (C5) records `mx.default_device().type == mx.DeviceType.cpu` as True in the venv, and its O2 (line 173) is the Metal precedent of O-8. Its line 157 says BMX-20 uses different files.
- **C-14 BMX-15.** Its unit Scope 5 to 8 sets the stop rule that D4 copies. Its criteria include `test_no_extra_forward` (6 calls for 6 tokens), the two swap-based EOS tests, and `generation_defaults.eos_token_ids == (248046, 248044)` on the tiny pack. `plans/BMX-15.md` line 28 (D5) and line 240 say that BMX-20 copies the rule.
- **C-15 Docs.** `docs/apple-silicon-limitations.md` section 10 (lines 279 to 292): the four items in the unit's Why are there (rows at lines 284, 290, 291 and 292). `docs/apple-silicon-review.md` does not describe this script.
- **C-16 Decisions.** Used from `plans/DECISIONS.md`: OP1, OP3, OP4, OP5, OP7 and OP10; the section "2026-12-01: Navigator decisions, delegated by the owner" (entry "Torch import and default decoding"). Two later entries do not touch BMX-20: the BMX-17 and BMX-22 entry and the DAM-02 loosening (commit `91a87ac`, step 3 only).
- **C-17 Second venv and `import airllm` (revision).** `air_llm/airllm/__init__.py` lines 17 to 20: off darwin it imports `airllm_base`, whose line 8 is `import torch`. In `$HOME/.venvs/airllm-bonsai-vlm/bin/python -I -B`, `importlib.util.find_spec("torch")` is None. So on Linux the script cannot run in the second venv; on darwin the package imports the Bonsai class without torch (lines 13 to 16).

### 2.2 Assumed (not run)

- **A-1** `mlx_vlm.load(pack_dir)` accepts the pack and returns mlx-vlm's prism model, with `strict=True` loading of the whole pack including the vision tower and the processor (unit A12; `units/README.md` A12). The pack's own path does not use `mlx_vlm.load` (C-11). The tiny pack has no processor files and no vision tower, and BMX-19 says `load` needs them, so Linux cannot prove A-1 with the tiny pack. DAM-02 proves it on a Mac. No Linux probe is planned: on Linux the script's top-level import of `airllm.bonsai_mlx.model` runs `airllm/__init__.py`, whose non-darwin branch imports `airllm_base` and so torch (lines 17 to 20; `airllm_base.py` line 8 is `import torch`), and the second venv has no torch (C-10). The script therefore cannot reach `reference_run` there (revision, C-17).
- **A-2** `lm(ids, cache=lm.make_cache()).logits` gives logits of shape `(1, L, V)` for the prompt ids, and `[:, -1, :]` is the last position. This is the call BMX-19 makes on its hand-built model (`out.logits`).
- **A-3** The GPU branch of `device` (`mx.DeviceType.gpu`) is not run on Linux. The CPU branch is CHECKED (C-13).
- **A-4** `mx.argmax` returns the lowest index among equal maxima. This matters only for exact ties.
- **A-5** On darwin, `ru_maxrss` and `mx.get_peak_memory()` are in bytes, as the unit says. Not run on a Mac. These are macOS-only checks, and they run on the Mac host in DAM-01, not in this container.
- **A-6** The tiny-pack subprocess tests are quick: each builds the class and runs at most 8 tokens. Not timed. The 600 s timeout is a safety margin.
- **A-7** `model.tokenizer(TEXT)` on the real pack's tokenizer adds no special ids. Not run. Only the length of the prompt on the real pack depends on it.

## 3. Files to change

Exactly two files.

1. `scripts/bonsai_check.py` (new). Step 2 of section 4.
2. `air_llm/tests/test_bonsai_check_script.py` (new). Steps 1 and 3 of section 4; the nine tests of section 5.

Not changed: everything under `air_llm/airllm/bonsai_mlx/` (the script uses only the public interface: `AirLLMBonsaiMlx`, `make_cache`, `forward`, `generation_defaults`, `tokenizer`); `air_llm/tests/conftest.py` and `bonsai_fixtures.py` (read only); `scripts/apple_silicon_check.py`; `units/`, `modules/` and `docs/` (the wording corrections in section 8 are for the orchestrator, when it next revises those files); `plans/DECISIONS.md` (only the orchestrator writes it); `README.md`. This plan file is committed by the orchestrator.

## 4. Procedure

The implementer works in a clean tree with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`. Test runs use the check command of `units/README.md` (`T`), from `air_llm/`, with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` in the environment.

**Step 0. Baseline.** `T tests -rs`. Record passed, failed and skipped on this tree. The counts printed in `units/README.md` are older and are not used.

**Step 1. Tests first.** Write `air_llm/tests/test_bonsai_check_script.py` as in section 5. Red run: `T tests/test_bonsai_check_script.py -rs` before the script exists. Expected: nine failures, test 7 among them because of its stderr assertion (D20).

**Step 2. `scripts/bonsai_check.py` (new).** Layout, with the decisions of section 1:

- Module top: a docstring with the usage and the exit statuses of D14; `REPO`, `AIR_LLM = REPO / "air_llm"`; `sys.path.insert(0, str(AIR_LLM))`; `DEFAULT_PROMPT = "The capital of France is"`; `DEFAULT_LOGIT_TOL = 0.05`; the imports of D18.
- `_top(logits_row, n)`: D10. Returns `[[int, float], ...]`.
- `_greedy(first_logits, feed, max_new_tokens, eos) -> (ids, stopped)`: the loop of D4. `feed(tok)` returns the logits for the next token; `stopped` is True when the loop broke on an EOS token.
- `_prompt_tokens(model, args) -> list[int]`: the three cases of D6. Raises `ValueError` for an empty list.
- `_own_run(model, token_list, max_new_tokens, show_top, eos) -> dict`: the prefill timed around the first `forward` (`mx.array` of `token_list` as int64, as `generate_ids` does with the tokenizer's NumPy output); the decode timed around each `forward(tok)` (D7); then the memory readings (D8), taken before the function returns.
- `reference_run(pack_dir, token_ids, max_new_tokens, show_top, eos_token_ids) -> dict`: the only function with `import mlx_vlm`. It follows D12 and uses `_greedy`.
- `main(argv=None) -> int`: parse (argparse; the three `< 1` checks by `parser.error`); check the pack (D15), exit 3 if it fails; build `AirLLMBonsaiMlx(str(pack))` and run `_own_run` inside a `try` that returns 3 on any exception (traceback to stderr); if `--compare-mlx-vlm`, call `reference_run(pack_dir=..., token_ids=..., max_new_tokens=..., show_top=..., eos_token_ids=...)` inside a `try` that returns 2 on any exception; add the compare keys and the verdict (D13); print the text report (D16); write `--json` if given; return the exit status of D14.
- `if __name__ == "__main__": sys.exit(main())`.

**Step 3. Green run.** `T tests/test_bonsai_check_script.py -rs`: expected 9 passed, 0 skipped in the first venv.

**Step 4. Full suite.** `T tests -rs`: passed equals the step-0 count plus 9; failed and skipped counts are unchanged.

**Step 5. Help.** From the repository root, `"$VENV/bin/python" scripts/bonsai_check.py --help` exits 0 and names all nine arguments (test 9 does the same).

**Step 6. Tree and imports.** `git status --short` shows exactly `?? scripts/bonsai_check.py` and `?? air_llm/tests/test_bonsai_check_script.py`. `grep -n "import mlx_vlm" scripts/bonsai_check.py` shows one line, inside `reference_run`.

There is no step 7. The draft's optional probe in the second venv was removed at revision: that venv has no torch, so on Linux the script fails at `import airllm` before `reference_run` is reached (A-1, C-17), and the probe could prove nothing about the real pack anyway.

**Never the real pack.** The real pack is present on this host (C-12), and it is the script's default `--pack`. Every run in steps 1 to 5 and in every test passes `--pack` with the tiny pack or a copy of it, except `--help`. No command of this plan runs the script without `--pack`.

## 5. One test for each acceptance criterion

All tests are `linux-local` and live in `air_llm/tests/test_bonsai_check_script.py`. The tiny pack is the session fixture `tiny_pack_dir`, which the tests treat as read-only. Subprocess tests use `sys.executable`, the environment of D19, and `cwd=REPO` unless stated otherwise. `EXPECTED_KEYS` is the 13 keys of D9.

| # | Test (criterion) | Runs | Asserts | Red run |
|---|---|---|---|---|
| 1 | `::test_runs_on_tiny_pack` (criterion 1) | Subprocess: `--pack <tiny> --raw --prompt "a b c" --max-new-tokens 4 --json <tmp>/r.json` | Exit 0; `set(report) == EXPECTED_KEYS`; `len(generated_ids) <= 4`; `len(first_step_top) == 10`; `prefill_seconds > 0`; `device == ("gpu" if metal_available else "cpu")`, which is `"cpu"` on Linux (O-8) | Fails: exit 2, no file |
| 2 | `::test_chat_path_on_tiny_pack` (criterion 2) | Two subprocess runs, each with `--pack <tiny>`: raw and chat, `"a b c"`, `--max-new-tokens 4` | Both `prompt_token_count == 3`; `generated_ids` equal | Fails |
| 3 | `::test_reference_uses_the_same_eos_rule` (criterion 3) | Script loaded by path. (a) Tiny pack, `--compare-mlx-vlm`, with `reference_run` replaced by a recorder that returns the ids and top of a prior run without compare. (b) `s` = `generate_ids([[1, 2, 3]], max_new_tokens=8, eos_token_id=[])` on the tiny pack, with the precondition of D21; `swap_lm_head_rows(tiny, tmp/"eos3", s[3], 248046)`; a stub that returns the ids and top of a prior run on that swapped pack | (a) The recorder's `eos_token_ids == (248046, 248044)`. (b) JSON `generated_ids == s[:3]`, `ids_match` true, `stopped_at_eos` true; `main` returns 0 | Fails at `main` (no script) |
| 4 | `::test_ids_equal_generate_ids` (criterion 4) | In-process `main` with `--pack <tiny> --raw --prompt "a b c" --max-new-tokens 4 --json <tmp>/r.json` | JSON `generated_ids == AirLLMBonsaiMlx(tiny).generate_ids([[1, 2, 3]], max_new_tokens=4)` | Fails |
| 5 | `::test_prompt_tokens_option` (criterion 5) | Subprocess: `--pack <tiny> --prompt-tokens 40 --max-new-tokens 1` (default prompt; the tiny tokenizer maps its five words to `<unk>`, id 0, so the 40 ids are 0) | Exit 0; `prompt_token_count == 40`; `decode_seconds_per_token is None` (no decode step, D7) | Fails |
| 6 | `::test_compare_flag_with_stub` (criterion 6) | Script loaded by path. A run without compare gives the ids and top. Then `main(... --compare-mlx-vlm)` with stub A (the same ids and top), stub B (other ids), stub C (the same ids, each top logit + 0.2) | A: returns 0, JSON `ids_match` true, `max_top_logit_diff <= DEFAULT_LOGIT_TOL`. B: returns 1, `ids_match` false. C (added here, covers the tolerance path): returns 1, `max_top_logit_diff` about 0.2. Also `DEFAULT_LOGIT_TOL == 0.05` | Fails |
| 7 | `::test_compare_flag_without_mlx_vlm` (criterion 7) | Skipped when `find_spec("mlx_vlm")` is not None. Else a subprocess: `--pack <tiny> --raw --prompt "a b c" --max-new-tokens 2 --compare-mlx-vlm` | Return code 2 and `"mlx_vlm"` in stderr (D20) | Fails on the stderr assertion; the missing file also gives 2 |
| 8 | `::test_writes_nothing_without_json` (criterion 8) | Subprocess with `cwd` an empty `tmp_path/"work"`: `--pack <tiny> --raw --prompt "a b c" --max-new-tokens 2` | Exit 0; the names, sizes and `st_mtime_ns` of the tiny pack's files are equal before and after; the working directory is still empty | Fails |
| 9 | `::test_help_names_every_argument` (criterion 9, the `--help` command) | Subprocess: `--help`, from `REPO` | Exit 0; stdout contains `--pack`, `--prompt`, `--raw`, `--prompt-tokens`, `--max-new-tokens`, `--show-top`, `--json`, `--compare-mlx-vlm` and `--logit-tol` | Fails |

Test 3 uses `s` only from the same run, never a stored sequence, so a change of the tiny pack's seed does not break it. Test 6's stub C is an addition to the criterion; it is one assertion in the same test.

## 6. Agreement with the downstream units and the shared files

**Shared files.** None. No other unit changes any file this plan changes (C-4). So either merge order gives the same files. The interface this plan fixes (flags, exit statuses, JSON keys) is what BMX-21, DAM-02, DAM-03 and DAM-04 use, and they consume only that interface, not the code. The plan therefore agrees with them in either order.

| Unit | Uses from the script | Agreement with this plan |
|---|---|---|
| BMX-21 | `--pack`, `--raw`, `--prompt`, `--max-new-tokens 4`, `--json`; exit 0; keys `prompt_token_count`, `generated_ids`, `generated_text`, `first_step_top`, `peak_rss_mb` | Yes. `peak_rss_mb` is the process peak in MB (D8); `first_step_top` values are floats (D9) |
| DAM-02 | Step 1: chat path, `--compare-mlx-vlm`, `--json`. Step 2: `--raw`. Exit 0 and 1; `max_top_logit_diff`; the default `--logit-tol` | Yes. D13 and D17. Status 2 covers reference failures, as DAM-02 reads it (D14). Status 3 is new and DAM-02 does not mention it |
| DAM-03 | `--raw --prompt-tokens 16` and `2048`, `--max-new-tokens 8`, `--json`; `peak_rss_mb` and `mlx_peak_memory_mb` | Yes. D6 and D8 |
| DAM-04 | `--raw --prompt-tokens 2048` and `16`, `--max-new-tokens 4` and `16`, `--json`; `prefill_seconds` and `decode_seconds_per_token` | Yes. D6 and D7. The OP4 rule reads the decode time; the mlx-vlm times are measured outside the script, as DAM-04 says |
| BMX-18 | None: its demo is a separate file. Same chat call as D6 | Yes; no shared file (C-13) |
| BMX-19 | None. Its bar (1e-3 on the tiny pack) is separate from this script's 0.05 | Yes; `modules/bonsai-mlx.md` line 312 names both bars |
| BMX-22 | None. Its README does not name the script (grep of `units/`) | Not applicable |
| DAM-01 | Runs the whole suite on the Mac. Tests 1 and 8 then run with Metal; test 7 skips if `mlx_vlm` is installed there | Yes. D20, O-8. `plans/BMX-18.md` O2 is the precedent |
| MTC-05 | None | Not applicable |

## 7. Review parts

One part: the plan is small (two new files, one script and its test file).

- **Part 1.** Steps 0, 1, 2, 3, 4, 5 and 6 of section 4, with tests 1 to 9 of section 5 (criteria 1 to 9).

The reviewer runs the test file and the full suite of step 4, then checks the following: every script run in the tests passes `--pack` with the tiny pack or a copy (only `--help` omits it; D19); only the two files of section 3 changed (`git status --short`); the red run of step 1 gave the failures stated in section 5; `import mlx_vlm` occurs once, inside `reference_run`; `main` calls `reference_run` by its global name with keyword arguments; the own run uses `make_cache` and `forward` and never `generate_ids`; the JSON is written before the verdict is returned; the exit statuses of D14; test 7 asserts `mlx_vlm` on stderr; test 1 compares `device` with `metal_available`; no test writes into the repository.

## 8. Open points

All are decided here by the simplest option that meets the unit. None needs a person.

- **O-1. Exit status 3 is new.** The unit names 0, 1 and 2. Without status 3, a missing pack would reach `resolve_pack_dir` and a Python traceback would exit 1, the mismatch code. Decision: 3 for input and run errors (D14, D15). No unit text depends on it.
- **O-2. Exit status 2 covers every failure inside `reference_run`.** The unit says "cannot be imported" and DAM-02 says "could not load the pack". Both are true under this rule. The orchestrator may align the unit's sentence when it next revises the unit. No code effect.
- **O-3. `max_top_logit_diff` is rank-wise** (D13). The alternative compares the logits of the same token ids, which needs the reference to return its logits for those ids. The unit's signature does not provide that. When the two top-N lists differ in order, the rank-wise number can be large while the logits agree closely. The report prints both lists, so a reader can see this.
- **O-4. `stopped_at_eos` is defined** (D5).
- **O-5. `--prompt-tokens` ignores `--raw` and the chat template** (D6). The unit says "instead of a text prompt". DAM-03 and DAM-04 pass `--raw`, so they get the same ids either way.
- **O-6. Memory and timing are read before the reference run** (D8). So the peaks of a `--compare-mlx-vlm` run are the Bonsai run's; the reference's memory is not reported. DAM-02 does not use the peaks.
- **O-7. Unit wording on `vision_artifact.py` and on A12** (finding 1, C-11). The unit's justification of A12 is wrong on the schema check. Nothing here depends on it. A12 stays ASSUMED until DAM-02. The orchestrator corrects the sentence when it revises the unit. Separately, `mlx_vlm.load` loads the whole pack, including the vision tower and the processor, with `lazy=False`. On a 16 GB Mac this is close to the memory limit, so DAM-02's `## Result` must record the RAM, as it already does.
- **O-8. Test 1 compares `device` with `metal_available`** rather than the literal `"cpu"`. The unit's criterion gives `"cpu"` for the Linux planning host, where both forms agree. The literal form would fail in DAM-01 on Apple silicon (`plans/BMX-18.md` O2).
- **O-9. Criterion 9 is also a test** (test 9), so every criterion has one test. `--logit-tol` is named in the help too, since it is a script argument.
- **O-10. Test 7 is skipped when `mlx_vlm` is importable** (D20). Without the skip it would fail in the second venv, which is not meant for this unit.
- **O-11. argparse errors exit 2** (for example `--max-new-tokens 0`). They print argparse's usage message, so they can be told apart from a reference failure, which prints the `mlx_vlm` traceback. DAM-02's reading of 2 stays correct because its command is valid.
- **O-12. `decode_seconds_per_token` is `null` when there is no decode step** (D7). The unit does not say. The key still exists in the report, so the JSON shape is fixed.
- **O-13. The tolerance stays at 0.05.** No tighter default is proposed here. DAM-02 may propose one later, as its Decisions say.
- **O-14. The reference attribute path and call** (A-1, A-2) are not run on Linux. If DAM-02 finds otherwise, the fix stays inside `reference_run`, which is the only function that changes.
- **O-15. The darwin units of `ru_maxrss` and of `mx.get_peak_memory`** (A-5) are not run here. The Mac host in DAM-01 checks them. A wrong unit would show at once in DAM-03, whose expectations are in gigabytes.

## 9. Summary of checked and assumed

Checked by reading, grep, `git` and read-only probes with `-I -B` that loaded no weights and wrote no files: the unit and its history (C-1, C-2); the module and the shared-file table (C-3, C-4); the existing script (C-5); the code of `bonsai_mlx` at `4358618` (C-6, C-7); the fixtures (C-8); the MLX facts in the first venv (C-9); the mlx-vlm API in the second venv and the pack's own loader (C-10, C-11); the real pack's names and sizes (C-12); the BMX-18, BMX-15 and DAM units and plans (C-13, C-14, C-1); the docs (C-15); and the decision log (C-16). Assumed and not run: that `mlx_vlm.load` accepts the prism pack (A-1); the reference call path (A-2); the GPU branch (A-3); tie behaviour (A-4); the darwin units (A-5); the timing of the tests (A-6); and the real tokenizer's special ids (A-7).
