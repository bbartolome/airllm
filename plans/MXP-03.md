---
id: MXP-03
title: Make test_automodel offline and assert the class names the code returns
unit: units/MXP-03-automodel-test-offline.md
module: mlx-platform
phase: phase:test-base
milestone: M1
based_on: 2096755
status: planned
---

# MXP-03 — Plan: offline AutoModel test

This plan implements `units/MXP-03-automodel-test-offline.md`. It changes one file and no other file: `air_llm/tests/test_automodel.py`. No code under `air_llm/airllm/` changes. No file is created.

## 1. Decisions obeyed, and their sources

| # | Decision | Source |
|---|---|---|
| D1 | The test pins the current behaviour of `get_module_class`. Llama, Mistral and Mixtral resolve to `AirLLMBaseModel`; the old per-family classes are not restored. | Unit MXP-03, Decisions 1; `air_llm/airllm/auto_model.py` lines 13 to 16 (comment: every standard architecture uses the generic class) and lines 56 to 60 (CHECKED, C-b) |
| D2 | The Hub call is replaced with `unittest.mock`; each repo id maps to a fixed architecture string. The test makes no network call. | Unit MXP-03, Scope; `docs/apple-silicon-limitations.md` row P8 (line 254: "Mock the network call at line 29") |
| D3 | The stale expected names at lines 18, 23 and 24 are replaced with the names the code returns: `AirLLMBaseModel` for `LlamaForCausalLM`, `MistralForCausalLM` and `MixtralForCausalLM`. | Unit MXP-03, Scope; P8 (lines 18, 23, 24); `docs/apple-silicon-review.md` line 47 |
| D4 | The relative import at line 6 (`from ..airllm.auto_model import AutoModel`) stays unchanged. It is the top-level `airllm` import that the MXP-01 ignore rule scans for, so it must stay (see section 8). | Unit MXP-03, Decisions 2; `plans/MXP-01.md` section 8 and D13 (CHECKED, C-f in that plan) |
| D5 | Out of scope: any change to `auto_model.py`. Routing of the Bonsai pack is BMX-16, with its own test file. | Unit MXP-03, Out of scope; `units/BMX-16-automodel-routing.md`, Scope |
| D6 | Every check runs with `T` from `units/README.md` ("The check command"), from `air_llm/`, with `PYTHONDONTWRITEBYTECODE=1` and `-p no:cacheprovider`. Each criterion has the tag `linux-local`. | `units/README.md`, "Test environments" and "The Linux venv" |
| D7 | After every run `git status --short` shows only the unit's file. | `units/README.md`, "The Linux venv" (the rule after every run); `units/README.md`, "Unit file format" (Files is exact) |
| D8 | No new test dependency. The test uses the standard library (`unittest.mock`, `types.SimpleNamespace`) and `transformers`, which the venv already has. | `modules/mlx-platform.md`, "No new test dependency" |
| D9 | The test does not depend on the platform and does not patch `sys.platform`. | `modules/mlx-platform.md`, "Testing principles" |
| D10 | The M1 check is `0 failed` offline. The `test_compression.py` deselect in criterion 3 is kept as the unit writes it (see R-5). | Unit MXP-03, criterion 3; `units/README.md`, Milestones table (row M1); `plans/MXP-02.md` line 135 (asks this plan to decide) |

`plans/DECISIONS.md` has no entry that names MXP-03 (CHECKED, C-k). The entries that touch `auto_model.py` are S1 (the Bonsai fallback runs only after a failed architecture lookup, so the two lookups keep their behaviour) and the Navigator "Hard blocker" entry (MXP-05 before BMX-16). Neither changes the return values that this test checks.

## 2. Facts checked and assumed

### 2.1 Checked

Run on the commit in `based_on` (`2096755`) in a copy of `air_llm/` made with `git archive` into `/tmp` (not in the repository), with the venv `$HOME/.venvs/airllm-bonsai` (transformers 5.24.1, pytest 9.2.0, `mlx` default device `cpu`). `git status --short` was empty before and after all runs. The branch moved to `905c415` while this plan was written; the only file that changed since `2096755` is `plans/QUEUE.md` (`git diff --stat`), so the facts hold there.

- **C-a** The current file at this commit has the stale names on lines 18, 23 and 24, and the call on line 29, as the unit says. Run offline (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`), `T tests/test_automodel.py` gives `1 failed`: `OSError: We couldn't connect to 'https://huggingface.co'`, raised inside `transformers/utils/hub.py` from the first `get_module_class` call. The test needs the network today.
- **C-b** `auto_model.py` at this commit: lines 13 to 16 (comment), 17 to 27 (`ARCH_OVERRIDES`, nine entries), 31 (`MLX_ARCHITECTURES`), 42 to 50 (`get_architecture`; it returns `""` for an empty or missing `architectures`), 52 to 60 (`get_module_class`, which returns `("airllm", "AirLLMBaseModel")` with a print when the architecture is not in the table). The file has not changed since `6c8849e` (`git diff --stat`).
- **C-c** The stale names are still classes in the package: `AirLLMLlama2` (`airllm/airllm.py` line 7), `AirLLMMistral` (`airllm/airllm_mistral.py` line 8), `AirLLMMixtral` (`airllm/airllm_mixtral.py` line 8). `get_module_class` never returns them (grep). So "stale" means "not returned", not "does not exist".
- **C-d** The file of section 4, step 2, in a `/tmp` copy: `3 passed` offline (AC1). The same file passes with `socket.socket.connect` and `socket.create_connection` replaced by a function that raises (probe, not a criterion). The HEAD version of the file fails under the same block, with `1 failed`.
- **C-e** Mutation probe in the `/tmp` copy: `"QWenLMHeadModel": "AirLLMQWen"` changed to `"X"` in `auto_model.py`. Result: `1 failed, 2 passed`. The failure is `test_auto_model_should_return_correct_model` with `AssertionError: 'X' != 'AirLLMQWen'`. `test_override_table_is_used` still passes, because it patches the table itself (R-4).
- **C-f** `T tests/test_automodel.py::TestAutoModel::test_override_table_is_used` with the file of section 4: `1 passed`.
- **C-g** Whole suite, offline, at this commit. Before the change, `T tests` gives `1 failed, 66 passed, 2 skipped`; the failure is in `test_automodel.py`. With the file of section 4: `T tests` gives `69 passed, 2 skipped, 5 subtests passed`, no failure (the two skips are the CUDA lines of `test_compression.py`, from MXP-02). With `--deselect tests/test_compression.py`: `69 passed, 2 deselected, 5 subtests passed`, no failure.
- **C-h** Ownership. `test_automodel.py` is in no unit's `Files` list other than this one, and in no row of "Files that more than one unit changes" (`units/README.md` lines 163 to 180). `auto_model.py` is in the `Files` list of BMX-16 and MTC-05 only (grep of every `units/*.md`).
- **C-i** BMX-16 Scope: "Nothing else changes: `MLX_ARCHITECTURES`, `ARCH_OVERRIDES`, `get_architecture`, `get_module_class`, ... stay as they are." MTC-05 Scope changes `from_pretrained` only (the `backend` keyword, popped first). Read, not run.
- **C-j** Status: MXP-01 is `done` (merged as `bcfd98d`, closed by `58f1ffb`); MXP-02 is `done` (`2096755`). `plans/MXP-03.md` did not exist before this plan. (grep of `status:` and `ls plans`)
- **C-k** `grep -n "MXP-03" plans/DECISIONS.md` gives no line.
- **C-m** Reviser, at `e151301` (only `plans/` changed since `2096755`), in a `/tmp` copy with the file of section 4 extracted from this plan: AC1 `3 passed`; AC2 `1 passed`; AC3 `69 passed, 2 deselected, 5 subtests passed`; full form `69 passed, 2 skipped, 5 subtests passed`; mutation of step 5 `1 failed, 2 passed`, the failure in `test_auto_model_should_return_correct_model`. `git status --short` was empty afterwards.
- **C-l** `air_llm/__init__.py` and `air_llm/tests/__init__.py` both exist, so `from ..airllm.auto_model import ...` in the test resolves under `python -m pytest` from `air_llm/` (the current file runs, C-a).

### 2.2 Read from the docs, not run

- `docs/apple-silicon-limitations.md` row P8 (line 254) and the review row (`docs/apple-silicon-review.md` line 47).
- `modules/mlx-platform.md`: "Testing principles" and "No new test dependency".
- `units/README.md`: the check command T, the Files rule, the parallel-work table (test_automodel.py in no row).

### 2.3 Assumed (not run)

- **A-1** The same test passes on macOS (the MXP-07 CI job). `get_architecture` and `get_module_class` do not read `is_on_mac_os`. On darwin the module import also loads `AirLLMLlamaMlx` (`auto_model.py` lines 10 to 11), which needs `mlx`; MXP-07 installs it. Not run here. The first GitHub run is DAM-08.
- **A-2** MTC-02 and MXP-05 do not change the strings that `get_module_class` returns, nor the import of `airllm.auto_model` on Linux. MTC-02's `Files` list has no `auto_model.py`; MXP-05's guard raises only when `sys_platform == "darwin"` (its Scope). Read, not run.
- **A-3** BMX-16 and MTC-05 are implemented as their Scope says (C-i). If one changes the return value of `get_architecture` or `get_module_class`, this test fails, which is the intended signal.
- **A-4** The test pins the code, not the Hub. Whether the real repositories report the architecture strings used here is not checked and not needed for a test with fixed inputs.

## 3. Files to change

Exactly one file. The implementer changes no other file.

1. `air_llm/tests/test_automodel.py` (changed). The complete new content is in section 4, step 2. Line 6 (the relative import) is unchanged. Two import lines are added after it. The three stale names are replaced. One test method is added (`test_empty_architecture_list_uses_base_model`), and one is added for the override table (`test_override_table_is_used`). The method `test_auto_model_should_return_correct_model` keeps its name.

Not changed: `air_llm/airllm/auto_model.py`, every other test file, `units/`, `modules/`, `plans/` (except this plan, which the orchestrator commits), `docs/`, `README.md`.

## 4. Procedure

The implementer works on the branch `feat/bonsai-mlx` (or the unit branch the orchestrator names), with `VENV="${AIRLLM_VENV:-$HOME/.venvs/airllm-bonsai}"`.

**Step 1. Check the starting state.** `git status --short` must be empty. Run `git rev-parse --short HEAD`. If it is not `2096755`, run `git diff --stat 2096755 HEAD -- air_llm/tests/test_automodel.py air_llm/airllm/auto_model.py`. If either file changed, re-run the checks of section 5 before writing; the expected counts may move, the criteria do not.

**Step 2. Replace the content of `air_llm/tests/test_automodel.py`** (read the file first, then write it in full). The new content is:

```python
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

from transformers import AutoConfig

from ..airllm.auto_model import AutoModel
from ..airllm.auto_model import ARCH_OVERRIDES

#sys.path.insert(0, '../airllm')

# The architecture that each repo id reports in its config.json (config.architectures[0]).
REPO_ARCHITECTURE = {
    'garage-bAInd/Platypus2-7B': 'LlamaForCausalLM',
    'Qwen/Qwen-7B': 'QWenLMHeadModel',
    'internlm/internlm-chat-7b': 'InternLMForCausalLM',
    'THUDM/chatglm3-6b-base': 'ChatGLMModel',
    'baichuan-inc/Baichuan2-7B-Base': 'BaichuanForCausalLM',
    'mistralai/Mistral-7B-Instruct-v0.1': 'MistralForCausalLM',
    'mistralai/Mixtral-8x7B-v0.1': 'MixtralForCausalLM',
}


def _config_for_repo(repo_id, *args, **kwargs):
    # Replaces the Hub call. get_architecture runs unchanged on the config it gets back.
    return SimpleNamespace(architectures=[REPO_ARCHITECTURE[repo_id]])


class TestAutoModel(unittest.TestCase):
    def setUp(self):
        pass
    def tearDown(self):
        pass

    def test_auto_model_should_return_correct_model(self):
        mapping_dict = {
            'garage-bAInd/Platypus2-7B': 'AirLLMBaseModel',
            'Qwen/Qwen-7B': 'AirLLMQWen',
            'internlm/internlm-chat-7b': 'AirLLMInternLM',
            'THUDM/chatglm3-6b-base': 'AirLLMChatGLM',
            'baichuan-inc/Baichuan2-7B-Base': 'AirLLMBaichuan',
            'mistralai/Mistral-7B-Instruct-v0.1': 'AirLLMBaseModel',
            'mistralai/Mixtral-8x7B-v0.1': 'AirLLMBaseModel'
        }

        with mock.patch.object(AutoConfig, "from_pretrained", side_effect=_config_for_repo):
            for k,v in mapping_dict.items():
                module, cls = AutoModel.get_module_class(k)
                self.assertEqual(cls, v, f"expecting {v} for {k}")

    def test_empty_architecture_list_uses_base_model(self):
        with mock.patch.object(AutoConfig, "from_pretrained",
                               return_value=SimpleNamespace(architectures=[])):
            self.assertEqual(AutoModel.get_architecture("org/no-arch"), "")
            self.assertEqual(AutoModel.get_module_class("org/no-arch"), ("airllm", "AirLLMBaseModel"))

    def test_override_table_is_used(self):
        with mock.patch.dict(ARCH_OVERRIDES, {"QWenLMHeadModel": "X"}):
            with mock.patch.object(AutoConfig, "from_pretrained",
                                   return_value=SimpleNamespace(architectures=["QWenLMHeadModel"])):
                self.assertEqual(AutoModel.get_module_class("Qwen/Qwen-7B"), ("airllm", "X"))
```

The `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` variables are set by the run command (criteria 1 and 3), not by the test. The test does not need them, because the Hub call is replaced.

**Step 3. Run criterion 1** (section 5), with the two variables set.

**Step 4. Run criterion 2** (section 5), the named test.

**Step 5. Mutation check, outside the repository.** Make a copy of the tree at `HEAD`, copy the new (not yet committed) test file into it, and change the table there, not in the repository:

```bash
rm -rf /tmp/mxp03-mut && mkdir -p /tmp/mxp03-mut && git archive HEAD air_llm | tar -x -C /tmp/mxp03-mut
cp air_llm/tests/test_automodel.py /tmp/mxp03-mut/air_llm/tests/test_automodel.py
cd /tmp/mxp03-mut/air_llm && sed -i 's/"QWenLMHeadModel": "AirLLMQWen"/"QWenLMHeadModel": "X"/' airllm/auto_model.py
PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider tests/test_automodel.py
```

Expected: `1 failed, 2 passed`, the failure in `test_auto_model_should_return_correct_model` (C-e). Then `cd` back to the repository root and `rm -rf /tmp/mxp03-mut`.

**Step 6. Run criterion 3** (section 5), both forms: the literal form with the deselect, and the full form without it.

**Step 7. Check the tree.** `git status --short` must show exactly ` M air_llm/tests/test_automodel.py`, and `git diff --stat` must show one file. Anything else means the change is wrong; correct it.

**Step 8. Commit by path.** The file is already tracked, so a commit by path needs no `git add`: `git commit -m "feat(MXP-03): mock the Hub call in test_automodel and assert the current class names" -- air_llm/tests/test_automodel.py`. The implementer does not use `git add -A` or `git commit -a`, and does not mark the unit's checkboxes.

## 5. One test for each acceptance criterion

Each criterion has one named test or one command. `T` is `cd air_llm && PYTHONDONTWRITEBYTECODE=1 "$VENV/bin/python" -m pytest -q -p no:cacheprovider <path>`, from `units/README.md`. The counts are those of `2096755` (C-g); the criterion is the result, not the count, and later merges raise the pass count.

| # | Tag | Command | Expected | Test |
|---|---|---|---|---|
| AC1 | `linux-local` | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests/test_automodel.py -rs` | `3 passed`, no `SKIPPED` line. Before the change: `1 failed` (C-a) | `test_auto_model_should_return_correct_model` and the two other methods of section 4, step 2 |
| AC2 | `linux-local` | `T tests/test_automodel.py::TestAutoModel::test_override_table_is_used` | `1 passed` (C-f). Plus the mutation check of step 5: `1 failed, 2 passed` (C-e) | `test_override_table_is_used`; the failure is carried by `test_auto_model_should_return_correct_model` (R-4) |
| AC3 | `linux-local` | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests --deselect tests/test_compression.py -rs` | `69 passed, 2 deselected, 5 subtests passed`, no `failed` (C-g, C-m). Full form, without the deselect, `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 T tests -rs`: `69 passed, 2 skipped, 5 subtests passed`, no `failed` (C-g, C-m). pytest prints no `0 failed`; the absence of a `failed` count is the 0 | the whole suite |

Notes on the table:

- AC1 and AC3 use `-rs`, so a skip prints its reason (the MXP-01 lesson, `plans/MXP-01.md` section 5).
- Optional probe, not a criterion: the file with `socket.socket.connect` and `socket.create_connection` replaced by a function that raises gives `3 passed` (C-d). It shows that no socket is opened in the test. It runs from `/tmp` with `python -I`, not in the repository.

## 6. Decisions taken by the planner

The unit leaves these open. Each is settled here by the simplest option that meets the unit.

- **R-1. Patch target: `AutoConfig.from_pretrained`, not `AutoModel.get_architecture`.** The unit allows either. The chosen one keeps the real `get_architecture` in the path, so its empty-list branch (lines 49 to 50) is tested, and it is the function that BMX-16 and MTC-05 do not change (C-i). The fallback that BMX-16 adds runs only when the architecture lookup raises (S1 in `plans/DECISIONS.md`); the mock returns a config, so the fallback is never reached (A-3).
- **R-2. Imports.** Line 6 stays exactly as it is (D4). `from transformers import AutoConfig`, `ARCH_OVERRIDES` (a second import line from the same module, below line 6), `SimpleNamespace` and `mock` are added. Nothing else at the top changes.
- **R-3. Test names.** `test_auto_model_should_return_correct_model` keeps its name, so existing references to it stay valid. `test_empty_architecture_list_uses_base_model` is the empty-list case of the Scope, which has no criterion of its own. `test_override_table_is_used` is the name in criterion 2.
- **R-4. Criterion 2 as written.** The unit says the named test "fails if `ARCH_OVERRIDES["QWenLMHeadModel"]` is changed". The named test patches the table to `"X"` and asserts `"X"`, so it passes whatever the real table holds (C-e). The criterion is therefore met as follows: the named test passes (proof that the table is consulted), and the mutation check of step 5 fails, through `test_auto_model_should_return_correct_model` (proof that a change to the real value is caught). This plan does not edit the unit file (see OP-a).
- **R-5. Criterion 3, the deselect.** `plans/MXP-02.md` line 135 asks this plan to decide. MXP-02 is already `done` on this branch (C-j), so the full form without the deselect is the one that matters now, and it gives `0 failed` (C-g). The literal form with `--deselect tests/test_compression.py` is kept, because the unit writes it that way and it gives `0 failed` in either state (with or without MXP-02 on the branch). The two forms are both run in step 6.
- **R-6. No environment variables in the test.** The Hub call is replaced, so the test needs no network and no variables. The variables stay in the run command of criteria 1 and 3, as the unit writes them.

## 7. Review parts

The plan is small, so it has one part: steps 1 to 8 of section 4 and the three criteria of section 5. The reviewer checks that the diff changes one file, that line 6 is unchanged, that the expected names match the code (D1, D3), and that the mutation check of step 5 fails as stated. The socket probe of section 5 is evidence for the reviewer, not a criterion.

## 8. Agreement with the other units

**Same-file rule.** No other unit changes `air_llm/tests/test_automodel.py` (C-h). So no order between units is needed for this file, and the file is correct whichever unit merges first.

**Code under test, changed by other units.** The test calls only `AutoModel.get_architecture` and `AutoModel.get_module_class`, with `AutoConfig.from_pretrained` replaced.

- **BMX-16** (`auto_model.py`, `airllm/__init__.py`): adds a top-level import of `read_raw_config` and `is_bonsai_config` from `.bonsai_mlx.config` (no `mlx` import, BMX-01 and BMX-23), a helper `_bonsai_class()`, and the Bonsai routing inside `from_pretrained`, where it wraps the two lookups. The test calls neither `from_pretrained` nor the helper, and the new top-level import works on Linux without extra packages. Its Scope says `get_architecture` and `get_module_class` stay as they are (C-i). The test is correct before and after BMX-16, in either order (A-3). BMX-16 does not list MXP-03 as a blocker, and does not run `test_automodel.py` (its Decisions say so).
- **MTC-05** (`auto_model.py`): adds the `backend` keyword in `from_pretrained`, popped first (C-i). The test is correct before and after MTC-05, in either order. MTC-05's own test file is `test_automodel_backend.py`, a different file.
- **MTC-02** (`airllm/__init__.py`, new `_exports.py`): changes the package import, not `auto_model.py` (C-h). The test imports `airllm.auto_model`, which runs `airllm/__init__.py`. The test is correct in either order if MTC-02 keeps `import airllm` working on Linux (A-2; MTC-02's own test covers it).
- **MXP-05** (`airllm/__init__.py`, new `_platform_guard.py`): the guard raises only on darwin without arm64 (its Scope; A-2). On Linux it has no effect.
- **MXP-01** (done, `bcfd98d`): the conftest's ignore rule matches the top-level `from ..airllm` line of this file on darwin without mlx (D4). Keeping line 6 keeps the list of ten files that `test_ignore_list_matches_repo` checks (a subset test). The conftest is not used on Linux for this file: `collect_ignore` is empty there (C-g: the whole suite runs).
- **MXP-02** (done, `2096755`): the CUDA skips in `test_compression.py`. No shared file. The two forms of criterion 3 (R-5) both give `0 failed` now.
- **MXP-06** (Linux CI, blocked by MXP-01, MXP-02, MXP-03): runs `python -m pytest tests` with the two offline variables. At `2096755` with this file the result is `69 passed, 2 skipped, 0 failed` (C-g). This unit is the last blocker of that check.
- **MXP-07** (macOS CI, blocked by MXP-01 to MXP-04): runs the same command on macOS. The test is expected to pass there (A-1); not run here.
- **MTC-03, MTC-04, MTC-09**: their criteria run `--deselect tests/test_automodel.py`. That deselect still gives their stated results after this unit, and their "the passed count may only grow" rule holds (this unit adds passes). No change is needed in those units.
- **BMX-18** (demo gate): its closure list does not include `test_automodel.py`. No effect.
- **MXP-08 and README**: `README.md` does not mention `test_automodel.py`. No effect. `units/README.md` line 103 says the file "needs the network until MXP-03"; that sentence becomes stale after this unit (OP-b).

## 9. Open points

- **OP-a. Criterion 2 wording in the unit.** "The test fails if `ARCH_OVERRIDES["QWenLMHeadModel"]` is changed" describes the mutation check (step 5), not the named test, which patches the table (C-e, R-4). The unit file is not changed by this plan. The orchestrator may correct the sentence in a docs commit; the plan works either way.
- **OP-b. Stale baseline sentence.** `units/README.md` line 103 (the baseline and "needs the network until MXP-03") is true before this unit and false after it. Only the orchestrator's docs commit may change it. This plan changes no README.
- **OP-c. The test pins three Llama/Mistral/Mixtral rows to `AirLLMBaseModel`.** If a later unit adds an override for one of these architectures, this test must be updated in the same change. No unit does so now (grep of the `Scope` sections of `units/`: none).
- **OP-d. macOS run not done.** A-1 is unverified until MXP-07 runs (DAM-08 is the first real run).
- **OP-e. Stale class names stay in the package.** `AirLLMLlama2`, `AirLLMMistral` and `AirLLMMixtral` are still defined (C-c). Removing them is out of scope; the test does not need them.

## 10. Summary of checked and assumed

Checked by running, on `2096755` in `/tmp` copies (section 2.1): the offline failure of the current file (C-a); the planned file passes offline and with sockets blocked (C-d, C-f, AC1); the mutation fails the mapping test (C-e); the whole suite before and after, with and without the deselect (C-g). Checked by reading and grep: the code (C-b, C-c), the ownership of the file and of `auto_model.py` (C-h), the BMX-16 and MTC-05 scopes (C-i), the statuses of MXP-01 and MXP-02 (C-j), and the absence of an MXP-03 decision (C-k).

Assumed, not run (section 2.3): the macOS run (A-1), the other units' changes to the package import and the guard (A-2), the implementation of BMX-16 and MTC-05 as their Scope says (A-3), and the Hub's real architecture strings (A-4).
