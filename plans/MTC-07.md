---
id: MTC-07
unit: units/MTC-07-inference-example.md
module: mac-torch-compat
phase: phase:torch-guards
milestone: M7
based_on: de58956
status: planned
---

# MTC-07 — Plan: inference example through AutoModel

This plan implements `units/MTC-07-inference-example.md`. It changes two files: `air_llm/inference_example.py` (a rewrite) and `air_llm/tests/test_inference_example.py` (new). It writes this file, `plans/MTC-07.md`, and no other. It was planned on `de58956`; the tree was clean when the planner checked it (`git status --short` empty). The planner ran no test, installed nothing and committed nothing.

Summary: the script stops importing `AirLLMLlama2` and calls `AutoModel.from_pretrained(model_id)` inside `main(platform, model_id)`. The darwin branch passes numpy ids and returns the text of the MLX class. The other branch keeps today's torch calls. The new test file checks the import, both branches with fake models, and the text of the script. No model is loaded, no network is used and no MLX is needed.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | Fix the script (F10), do not document it as Linux-only. | Unit MTC-07, Decisions, first bullet; `modules/mac-torch-compat.md`, "Chosen behaviour" (F10: "Fix the script"); `plans/DECISIONS.md` OP6, RESOLVED (lines 41 and 87) |
| D2 | `AutoModel.from_pretrained(model_id)` replaces the class `AirLLMLlama2`. No `backend` keyword is passed. | Unit MTC-07, Decisions, second bullet; README lines 474 and 481 ("instead of AirLLMLlama2"; CHECKED, see C-13) |
| D3 | The branch is chosen by the `platform` argument (default `sys.platform`), not by the backend. | Unit MTC-07, Decisions; `modules/mac-torch-compat.md` lines 32 to 33 |
| D4 | `main` loads no model. Module level holds only imports and constants. The guard is `if __name__ == "__main__": print(main())`. | Unit MTC-07, Decisions (last bullet) and Scope (second bullet); `modules/mac-torch-compat.md` line 34. The `def main(...)` line is the Scope's text verbatim, default model id inline |
| D5 | The darwin branch: the tokenizer call with `return_tensors="np"` and the other tokenizer arguments of today; `input_ids = input_tokens['input_ids']`; `text = model.generate(input_ids, max_new_tokens=20)`; `return text`. No `.to()`, no `use_cache`, no `return_dict_in_generate`. | Unit MTC-07, Scope (third bullet) and AC 2 |
| D6 | Other platforms: today's torch calls (`return_tensors="pt"`, `.to(model.device)`, `use_cache=True`, `return_dict_in_generate=True`, decode `sequences[0]`), with `max_new_tokens=20` in place of today's 2. | Unit MTC-07, Scope (fourth bullet); today's value is script line 24. The change is listed as O1 |
| D7 | `main` returns `str` on both branches. | Unit MTC-07, Scope (second bullet) |
| D8 | The commented lines that name `AirLLMLlama2` (script lines 7 and 8) are removed too. | Planner decision. AC 4 is `grep -c "AirLLMLlama2"`, which counts comment lines; the name is on lines 1, 5 and 8 today (CHECKED, C-1) |
| D9 | `input_text` and the `'I like'` comment stay as they are. Only the calls change. | Planner decision (smallest diff) |
| D10 | The test file imports `airllm` by its top-level name and loads the script by path. The script's `from airllm import AutoModel` then binds the class of that same module object, so the patch reaches it. | Planner decision. Precedent: `air_llm/tests/test_default_device.py` line 5 (`import airllm.utils as utils`) and the other `test_bonsai_*` files (C-9). `air_llm/tests/test_automodel.py` uses `..airllm`, which is a second module object and would not be patched |
| D11 | The darwin branch receives numpy ids. `_coerce_to_mlx_array` turns them into an MLX array (see C-6). | Unit MTC-07, Decisions; `air_llm/airllm/airllm_llama_mlx.py` lines 204 to 217 (CHECKED by reading; not run on a Mac, see A-4) |
| D12 | The test file needs neither MLX nor a Mac: no `importorskip`, both branches run on fakes, and the platform is an argument. | Unit MTC-07, AC 1 to 4 (`linux-local`); `modules/mac-torch-compat.md` line 70 (platform-dependent code tested through arguments) |
| D13 | One extra test is added to the four acceptance tests: it compiles the script and asserts on its text (the `from airllm import AutoModel` line, the Scope's `def main(...)` line, the `__main__` guard, no word `backend`). | Brief ("an example script is tested by compiling it and by static assertions on its text"); unit Scope, first and second bullets. It is not one of the unit's criteria |

## 2. Facts checked and assumed

### 2.1 Checked

Checked by reading the files, or by `grep -n`, at `de58956`. No test was run.

- **C-1** `air_llm/inference_example.py` today: line 1 `from airllm import AirLLMLlama2`; line 5 `model = AirLLMLlama2("garage-bAInd/Platypus2-70B-instruct")`; line 8 `#model = AirLLMLlama2("/home/ubuntu/...")` (a comment). Line 15 starts the tokenizer call, whose `return_tensors="pt"` is on line 16; line 22 `generation_output = model.generate(`; line 23 `input_tokens['input_ids'].to(model.device),`; line 24 `max_new_tokens=2,`; lines 25 and 26 `use_cache=True`, `return_dict_in_generate=True`; line 28 `output = model.tokenizer.decode(generation_output.sequences[0])`; line 30 `print(output)`. `grep -n AirLLMLlama2` gives lines 1, 5 and 8. So AC 4 fails on the comment line unless D8 is applied. The unit's line numbers (1, 23, 28) are current.
- **C-2** `units/MTC-07-inference-example.md`: `blocked_by: []`; `parallel_with` is the wave-0 set of `units/README.md` (LMX-07, MTC-01, MTC-06, MXP-01 to MXP-05, MXP-08). Consistent.
- **C-3** `air_llm/airllm/__init__.py`: the `else` branch (Linux) exports `AirLLMBaseModel`, `AutoModel`, `AirLLMLlama2` (in the optional loop) and the LoRA classes. The `if is_on_mac_os:` branch exports `AirLLMLlamaMlx` and `AutoModel` (and `AirLLMBonsaiMlx`). So on darwin `from airllm import AutoModel` works today, and `from airllm import AirLLMLlama2` does not (F10). The script therefore needs nothing from MTC-02.
- **C-4** `air_llm/airllm/auto_model.py` line 95: `def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs)`. No `backend` keyword today. On darwin the gate accepts only `MLX_ARCHITECTURES` (`LlamaForCausalLM`, `MistralForCausalLM`) and otherwise raises `ValueError`.
- **C-5** `air_llm/airllm/airllm_llama_mlx.py`: `AirLLMLlamaMlx.__init__` sets `self.tokenizer` (line 277) through `get_tokenizer` (line 295). The class has no `device` attribute (grep for `self.device` and `def device` finds none in this file), so the darwin branch must not use `model.device`. `generate(self, x, temperature=0, max_new_tokens=None, **kwargs)` (line 302) decodes the tokens it yields and returns the string `s` (lines 313 and 314). `max_new_tokens` must be an int: `if len(tokens) >= max_new_tokens:` (line 309).
- **C-6** `_coerce_to_mlx_array(x)` (lines 204 to 217): returns an `mx.array` unchanged; converts a torch tensor through `.detach().cpu().numpy()`; otherwise `mx.array(x)` (line 217). A numpy array therefore takes the same final route as the torch array of today.
- **C-7** `air_llm/airllm/airllm_base.py` (torch classes): line 161 `running_device = device if device is not None else default_device()`; line 162 `self.device = torch.device(self.running_device)`; line 195 `self.tokenizer = self.get_tokenizer(...)`; lines 935 and 936 `generate(*args, **kwargs)` delegates to `self.model.generate`. The torch branch's `model.device` is therefore set on every platform.
- **C-8** `air_llm/airllm/utils.py` lines 88 to 101: `default_device()` returns `cuda:0` if CUDA is available, then `mps`, else `cpu`. The torch branch on a Linux CPU box gets `cpu`.
- **C-9** `air_llm/tests/`: no `test_inference_example.py` exists. Top-level `airllm` imports in tests are precedented: `test_default_device.py` line 5, and `test_base_requires_safetensors.py` line 3 (module level). The regex in `conftest.py` (line 16) names the same import form.
- **C-10** Test run commands: `units/README.md`, "The Linux venv": `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>` (T). `python -m` puts `air_llm/` on `sys.path`, so the top-level `airllm` resolves. CI: `.github/workflows/tests-linux.yml` line 37 and `tests-macos.yml` line 44 run `cd air_llm && python -m pytest tests`, so the new file is also collected on macOS CI (O5).
- **C-11** Other units and plans that name `inference_example.py` (grep over `plans/`, `units/`, `modules/`, `docs/`, `README.md`): `units/DAM-10-mac-torch-exports-lora-example.md` line 22 (step 3 calls `import inference_example as e; e.main(model_id=...)` from `air_llm/`); `units/README.md` (one-unit rule, line 183; M7 demo, line 27); `plans/MTC-02.md` lines 65 and 86 (MTC-02 does not touch the script; "after MTC-02 `from airllm import AirLLMLlama2` works" is said only to explain F10); `plans/MTC-03.md` line 183 (not touched); `plans/MTC-01.md` line 216 (no shared file); `plans/MXP-02.md` line 48 (parallel list). No other unit or plan changes `inference_example.py` or the new test file.
- **C-12** `units/MTC-08-readme-torch-backend.md` lists MTC-07 in `blocked_by`, but its Scope names no example and the README has no mention of `inference_example.py` (grep). MTC-08 needs nothing from this unit.
- **C-13** `README.md` lines 474 and 481 hold "instead of AirLLMLlama2" (`from airllm import AutoModel`). The unit cites lines 449 and 456, which are stale (O3). The statement itself is correct.
- **C-14** `docs/apple-silicon-limitations.md` line 53: the F10 row (`inference_example.py` line 1). The docs are a requirement source; this unit does not change them (not in its Files list).
- **C-15** Git: `HEAD` is `de58956`; `git status --short` is empty at planning time. Re-checked by the reviser at `46afada`: `git diff --stat de58956 46afada` touches only `airllm_lora.py`, `test_lora_default_device.py` (MTC-06; no `airllm` stub, imports the real package) and `plans/`/`units/` files of MTC-06 and MTC-07; every line cited in C-1 to C-13 is unchanged. `plans/MTC-02.md` and `plans/MTC-06.md` were committed by other units after the first read (commits `f769277`, `db7b818`, `dfa482c`, `de58956`); none of those commits names this unit's two files.
- **C-16** `air_llm/tests/test_kimi_k3_split.py` lines 25 to 28, `test_lora_data.py` lines 12 to 15, `test_qwen3_8_split.py` and `test_qwen38_flash_next_split.py` and `test_streamed_lora.py` install a stub package named `airllm` in `sys.modules` when it is not loaded yet (O4).

- **C-17** Reviser dry run: the two code blocks of section 4 were copied to a temporary directory outside the repository (with a symlink to `air_llm/airllm`) and run with the venv command T: `5 passed`; `grep -c AirLLMLlama2` on the copied script printed `0`. Nothing in the repository was changed by this run.

### 2.2 Read from the docs, not run

- **R-1** The unit and module text, as in section 1.
- **R-2** `plans/DECISIONS.md`, "Torch import and default decoding" (Navigator decisions): greedy by default. It concerns the Bonsai and MLX Llama classes; this script passes no sampling argument on either branch, so nothing changes.

### 2.3 Assumed (not run)

- **A-1** `import airllm` works in the Linux venv (`mlx[cpu]`, torch, transformers, numpy). The existing `test_bonsai_*` and `test_default_device.py` rely on it.
- **A-2** On a Mac, `AutoModel.from_pretrained("garage-bAInd/Platypus2-70B-instruct")` returns the MLX class: its architecture is `LlamaForCausalLM`, which is in `MLX_ARCHITECTURES`. Not checked (no network, and the unit does not say). DAM-10 uses a small Llama checkpoint for the real check (O6).
- **A-3** `AutoTokenizer` called with `return_tensors="np"` returns `input_ids` of shape `(1, L)` for one prompt (HF supports `"np"`; not run).
- **A-4** An int64 numpy array through `mx.array` gives the embedding lookup the same dtype as the torch route of today (C-6). The planner did not run MLX.
- **A-5** pytest's `monkeypatch.setattr` on a classmethod of a class restores the original descriptor on teardown. The tests replace the attribute with a plain function or a lambda.
- **A-6** The MLX `generate` decodes only the tokens it yields, so its output may not contain the prompt, while the torch branch decodes `sequences[0]`, which contains it (O2). Not checked; the test does not pin the text.

## 3. Files to change

- `air_llm/inference_example.py` (rewrite; the content is in section 4, step 1).
- `air_llm/tests/test_inference_example.py` (new; the content is in section 4, step 2).

Nothing else changes. In particular: `air_llm/airllm/*` (the package, including `__init__.py` and `auto_model.py`), `air_llm/tests/conftest.py`, `README.md`, `units/`, `modules/`, `docs/`, `plans/DECISIONS.md` (the orchestrator writes it) and every other `plans/` file, including the uncommitted or other-unit files that may appear in `git status`.

## 4. Procedure

Work from the repository root, and run tests from `air_llm/` with the venv command T of `units/README.md`:

`VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`; `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>`.

**Step 0. Baseline.** Run `T tests/test_automodel.py` and record the count. This is the `AutoModel` path the script now calls; the count must not drop in step 3.

**Step 1. Rewrite `air_llm/inference_example.py`.** The whole file becomes:

```python
import sys

from airllm import AutoModel

MAX_LENGTH = 128

input_text = [
        'What is the capital of United States?',
        #'I like',
    ]


# model_id: a Hugging Face repo id, or the path of a local model directory
def main(platform: str = sys.platform, model_id: str = "garage-bAInd/Platypus2-70B-instruct") -> str:
    model = AutoModel.from_pretrained(model_id)

    if platform == "darwin":
        # The MLX class: numpy ids in, the decoded text out.
        input_tokens = model.tokenizer(input_text,
            return_tensors="np",
            return_attention_mask=False,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=True)
        input_ids = input_tokens['input_ids']
        text = model.generate(input_ids, max_new_tokens=20)
        return text

    # The PyTorch classes.
    input_tokens = model.tokenizer(input_text,
        return_tensors="pt",
        return_attention_mask=False,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True)
    generation_output = model.generate(
        input_tokens['input_ids'].to(model.device),
        max_new_tokens=20,
        use_cache=True,
        return_dict_in_generate=True)
    return model.tokenizer.decode(generation_output.sequences[0])


if __name__ == "__main__":
    print(main())
```

Points the implementer must keep:

- The `def main(...)` line is the signature of the unit's Scope, character for character, with the default model id written inline (no module constant). The extra test checks this line (D13).
- The darwin branch uses the Scope's names: `text = model.generate(input_ids, max_new_tokens=20)`, then `return text`.
- `main` calls `AutoModel.from_pretrained(model_id)` with no other argument (D2). The darwin test checks this.
- Both branches call `model.tokenizer` with the same arguments except `return_tensors` (D5, D6).
- No name `AirLLMLlama2` anywhere in the file, comments included (D8).
- The module has no call that loads a model at import (D4).

**Step 2. Write `air_llm/tests/test_inference_example.py`.** The whole file, with five short helpers and five tests:

```python
"""inference_example.py: no import side effect, both branches of main(), the text of the script."""

import importlib.util
from pathlib import Path

import numpy as np

import airllm  # top-level name: the script binds AutoModel from this same module object (D10)

SCRIPT = Path(__file__).resolve().parent.parent / "inference_example.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("inference_example_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _TorchIds:
    def __init__(self):
        self.moved = object()
        self.to_args = []

    def to(self, device):
        self.to_args.append(device)
        return self.moved


class _Output:
    sequences = [[7]]


class _Tokenizer:
    def __init__(self, input_ids):
        self.input_ids = input_ids
        self.calls = []
        self.decoded = None

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": self.input_ids}

    def decode(self, sequence):
        self.decoded = sequence
        return "decoded"


class _Model:
    def __init__(self, input_ids, generate_result):
        self.device = object()
        self.tokenizer = _Tokenizer(input_ids)
        self.generate_result = generate_result
        self.generate_calls = []

    def generate(self, *args, **kwargs):
        self.generate_calls.append((args, kwargs))
        return self.generate_result


def test_import_has_no_side_effect(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("from_pretrained was called at import")

    monkeypatch.setattr(airllm.AutoModel, "from_pretrained", fail)
    _load_script()


def test_darwin_branch(monkeypatch):
    ids = np.array([[1, 2, 3]])
    fake = _Model(ids, generate_result="ok")
    from_calls = []

    def fake_from_pretrained(*args, **kwargs):
        from_calls.append(kwargs)
        return fake

    monkeypatch.setattr(airllm.AutoModel, "from_pretrained", fake_from_pretrained)
    assert _load_script().main("darwin") == "ok"
    assert fake.tokenizer.calls[0]["return_tensors"] == "np"
    args, kwargs = fake.generate_calls[0]
    assert args[0] is ids
    assert kwargs["max_new_tokens"] == 20
    assert from_calls == [{}]  # no keyword at all, so no backend


def test_torch_branch(monkeypatch):
    ids = _TorchIds()
    fake = _Model(ids, generate_result=_Output())
    monkeypatch.setattr(airllm.AutoModel, "from_pretrained", lambda *a, **k: fake)
    assert _load_script().main("linux") == "decoded"
    assert fake.tokenizer.calls[0]["return_tensors"] == "pt"
    assert ids.to_args == [fake.device]
    args, _ = fake.generate_calls[0]
    assert args[0] is ids.moved
    assert fake.tokenizer.decoded == [7]


def test_no_legacy_class_name():
    assert "AirLLMLlama2" not in SCRIPT.read_text(encoding="utf-8")


def test_script_compiles_and_text():
    text = SCRIPT.read_text(encoding="utf-8")
    compile(text, str(SCRIPT), "exec")
    assert "from airllm import AutoModel\n" in text
    assert (
        'def main(platform: str = sys.platform, '
        'model_id: str = "garage-bAInd/Platypus2-70B-instruct") -> str:'
    ) in text
    assert 'if __name__ == "__main__":\n    print(main())' in text
    assert "backend" not in text
```

Each fake is a plain object, so the file needs no MLX, no torch model and no network. Only the first test is about the import; the second and third are about the branches; the fourth is AC 4 as a text check; the fifth is the compile and text check of D13.

**Step 3. Run.** `T tests/test_inference_example.py` must print `5 passed` with no skip. Then, from the repository root, `grep -c "AirLLMLlama2" air_llm/inference_example.py` must print `0` (AC 4 as written in the unit; the test in step 2 checks the same thing). Then run `T tests` once (optional but recommended): the new file passes in the full run, and the step 0 count of `test_automodel.py` has not dropped (O4 explains why the order is safe).

**Step 4. Check the tree.** `git status --short` must show, from this unit, exactly `air_llm/inference_example.py` (modified) and `air_llm/tests/test_inference_example.py` (new). Other paths in the output belong to other units and are not touched. No commit (the orchestrator commits), no install.

## 5. One test for each acceptance criterion

All in `air_llm/tests/test_inference_example.py`, tag `linux-local`, run with T.

| AC | Test | What it asserts | Dependence |
|---|---|---|---|
| 1 | `test_import_has_no_side_effect` | Loads the script by path with `airllm.AutoModel.from_pretrained` replaced by a function that fails the test; no exception | None |
| 2 | `test_darwin_branch` | `main("darwin")` returns `"ok"`; the tokenizer got `return_tensors="np"`; the first positional argument of `generate` is the same object as the fake's `input_ids` (`is`); `max_new_tokens` is 20; `from_pretrained` got no keyword (so no `backend`) | Platform by argument (D12); no MLX |
| 3 | `test_torch_branch` | `main("linux")` returns `"decoded"`; the tokenizer got `return_tensors="pt"`; `.to` was called with the fake `device`; `generate` got the moved object; decode got `[7]` | None |
| 4 | `test_no_legacy_class_name` | `"AirLLMLlama2"` is not in the text of the file (comments included). Same as the unit's `grep -c` | Static text |
| extra (D13) | `test_script_compiles_and_text` | `compile()` of the file succeeds; the text holds `from airllm import AutoModel`, the Scope's `def main(...)` line, the guard `if __name__ == "__main__":` + `print(main())`, and no `backend` | Static text |

The run criterion of step 3 (the file passes with no skip) is the unit's demo of M7 for the darwin branch with a fake model (`units/README.md` line 27).

## 6. Agreement with downstream and parallel units

**Files.** No other unit changes `air_llm/inference_example.py` or `air_llm/tests/test_inference_example.py` (C-11). `units/README.md` lists the script under the one-unit rule (line 183), and MTC-07 is the only owner. No merge-order question arises for these two files. The table below covers the units that change files this plan depends on or that depend on it.

| Unit | What it changes or needs | Agreement and merge order |
|---|---|---|
| **DAM-10** (downstream, deferred) | Step 3: `import inference_example as e; e.main(model_id=<small Llama>)`, from `air_llm/`; it says not to run the script directly because its default is a 70B model | Agreed. `main(platform=sys.platform, model_id=...)` keeps both names; the guard keeps the script from running at import. DAM-10 is blocked by MTC-07 and reads the file as this plan leaves it |
| **MTC-08** (downstream, README) | Blocked by MTC-07 in `blocked_by`; its Scope names no example | Nothing needed from this plan. Either order is correct: MTC-08 does not mention the script, and this plan does not change the README |
| **MTC-05** (`auto_model.py`, after MTC-02 and MTC-03) | Adds `backend=None` to `AutoModel.from_pretrained` (K3) | Either order is correct. The script passes no `backend`, so MTC-05 changes nothing it does; with `backend=None` the default stays MLX on darwin, which the darwin test assumes (D2, D12). After MTC-05 the darwin test still sees no `backend` keyword |
| **MTC-02** (`airllm/__init__.py`, after MXP-05 and BMX-16) | Rewrites the import branches; exports `AutoModel` on both platforms | Either order is correct. This script needs only `AutoModel` on darwin, which the darwin branch already exports (C-3). MTC-02 needs nothing from this plan; its own plan says the rest of F10 is MTC-07's (`plans/MTC-02.md` line 359 at `de58956`) |
| **MTC-01, MTC-06** (wave 0) | No shared file; neither file refers to the script or to `AutoModel` | No conflict in either order |
| **BMX-16, BMX-22, LMX-***, MXP-*** | No shared file. MXP-07 (macOS CI) runs `python -m pytest tests` (C-10) | The new test file is collected on macOS too. It is expected to pass there (O5); not verified |

## 7. Open points (decided by the planner, recorded here)

- **O1. `max_new_tokens` on the non-darwin branch goes from 2 to 20.** Decided: 20 on both branches, as the unit's Scope says. This is a behaviour change on Linux and CUDA: the generated text is longer. If the owner wants 2 back on those platforms, change the one value in the `else` path; no test pins it, so the change would not break the plan.
- **O2. The two branches may return different text.** The MLX `generate` decodes the tokens it yields (C-5); the torch branch decodes `sequences[0]`, which includes the prompt. Not checked (A-6). Decided: keep each branch as the unit says. The tests check the types and the calls, not the text. DAM-10 records the real output on a Mac.
- **O3. Stale line citations in the unit.** The unit cites README lines 449 and 456; the lines are 474 and 481 (C-13). Its other citations (script lines 1, 23, 28; the F10 row) are current. The planner did not change the unit; the orchestrator may correct it.
- **O4. Test tree and stub packages.** The test uses the top-level `airllm` (D10). Five test modules (C-16) replace `sys.modules["airllm"]` with a stub that has no `AutoModel` when they are the first to import `airllm`. In a full run pytest collects in name order and `test_base_requires_safetensors.py` (line 3) imports the real package before any of them, so the stub is never installed. The file is safe when run alone (step 3), in the full suite, and after any file that imports the real package first. It fails only if one of the five stub modules is collected before it and no real import came earlier (for example `T tests/test_kimi_k3_split.py tests/test_inference_example.py`). Decided: no change to those five files (out of scope). The planner records the risk; the implementer does not run that order.
- **O5. The file also runs on macOS CI.** `tests-macos.yml` line 44 runs the whole `tests` directory with real MLX, so the file is collected there. Its tests use fakes and pass the platform as an argument, so they are expected to pass on darwin. Not verified. On a Mac without MLX, `conftest.py` (`modules_to_ignore`, regex `_TOP_LEVEL_AIRLLM`) ignores the file, because it has a top-level `import airllm`; that is the intended guard, not a failure. If the macOS run fails, the fix is a `skipif` in the test file, not a change to the script. DAM-10 is the real Mac check.
- **O6. Default model architecture.** `garage-bAInd/Platypus2-70B-instruct` is assumed to be `LlamaForCausalLM` (A-2). If it were not, on a Mac `AutoModel` would raise before the darwin branch runs. The unit keeps the default, so the planner keeps it. DAM-10 uses a small Llama checkpoint.
- **O7. Comments and the input list.** The commented `'I like'` entry and the input list stay (D9). The module-level names (`MAX_LENGTH`, `input_text`) are plain constants; the unit does not name them. The default model id is not a module constant: it stays inline in the `def main(...)` line, as the Scope writes it.
- **O8. Comment lines naming the class.** Removed (D8), because AC 4 counts comment lines as written.

## Review parts

The plan is small, so it has one part.

- **Part 1 (all of it).** Steps 0 to 4 of section 4 (baseline, rewrite of `inference_example.py`, the new test file, the run, the tree check) and the five tests of section 5 (`test_import_has_no_side_effect`, `test_darwin_branch`, `test_torch_branch`, `test_no_legacy_class_name`, `test_script_compiles_and_text`).
