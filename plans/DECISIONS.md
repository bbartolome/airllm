# Decisions

Only the orchestrator writes to this file. Each entry gives the date, the unit or point, the decision, and the reason.
Source: a Navigator consultation at planning time. The user did not ask for it: the Navigator is for the implementation run only. The orchestrator checked each decision against the repository. Treat every entry as provisional. The implementation run may re-open any entry with evidence, through `navigator:pair`.

## 2026-12-01

- **OP2, S2 (LMX module and LMX-02 fallback).** Keep module `LMX` in the plan, off the critical path. LMX units run in the waves of `units/README.md`. An LMX unit moves to a later wave only if it shares a file with a BMX unit in the same wave.
  - Reason: no BMX or MXP unit lists an LMX id in `blocked_by`. The one file shared with an MXP unit is `air_llm/tests/test_mlx_input_types.py` (LMX-05 and MXP-01, in waves 4 and 0). No LMX unit shares a file with a BMX unit.
- **S2 (LMX-02).** Keep the `rope_theta` fallback to 10000 when the top-level field is missing, and log a warning. Do not raise.
  - Reason: `air_llm/tests/test_mlx_rope_theta.py` lines 76 to 79 pin 10000. A warning does not change the asserted value.
- **S1 (BMX-16).** Reject the `config.json` download for every repo id. Call `hf_hub_download` of `config.json` only when `AutoConfig` fails for a repo id. If that download also fails, re-raise the original error.
  - Reason: `get_architecture` calls `AutoConfig` for every repo id before the macOS gate (`air_llm/airllm/auto_model.py` lines 42 to 47; the gate is at line 65). The fallback adds no network call for repo ids that already resolve.
- **OP6 (F1, F3, F9, F10).** No change IDs. `airllm_base.py` and `airllm_lora.py` stay untouched.
  - **Deviation from the original brief. The owner must confirm it.**
  - Reason: the Bonsai route is MLX-only and reads the pack in place, so none of these four failures blocks it (`docs/apple-silicon-limitations.md` rows F1, F3, F9, F10, lines 44, 46, 52, 53). The choice is reversible: units for these can be added later.
- **OP5.** The Bonsai class reads `model.safetensors` in place. There is no split, and no change to `mlx_model_persister.py` or `utils.py`.
  - Reason: BMX-03 and BMX-04 exclude the persister and the split.
- **OP3.** Port only the chunked gated-delta path. The Metal kernels are out of scope. DAM-04 measures speed on the host.
  - Reason: BMX-09 excludes the kernels and asserts that no Metal API is used.
- **OP4.** Reload every component for every token. There is no resident-layer option.
  - Reason: the 3 GB Linux container cannot test a resident mode, and BMX-14 excludes it. A resident option can be added later without breaking the interface.
- **OP10.** Batch size 1 only. The prompt is one prefill call. `generate` raises `ValueError` when the shape is not `(1, L)` with `L >= 1`, when a second prefill is attempted on a filled cache, and when `offset + L` exceeds `max_position_embeddings`.
  - Reason: BMX-14 lists these three cases.
- **OP1.** `generate` is greedy by default. With `do_sample=True`, `temperature`, `top_k`, and `top_p` default to the values in the pack's `generation_config.json` (1.0, 20, 0.95). Caller arguments override them.
  - Reason: the MLX Llama class is greedy (`temperature=0` default, `air_llm/airllm/airllm_llama_mlx.py` line 290), and DAM-02 compares greedy output with mlx-vlm.
  - **Flag for the owner:** the pack's `generation_config.json` sets `do_sample` to `true`. This default departs from the pack's own file.
- **OP7.** `generate` returns the decoded `str`, as the MLX Llama class does (`airllm_llama_mlx.py` line 302). `generate_ids` returns the token ids. Neither returns the EOS token.
- **OP8.** `AirLLMBonsaiMlx` is exported from `airllm` on darwin only. On Linux it is reached through `AutoModel` or `airllm.bonsai_mlx.model`.
  - Reason: the `linux-local` tests need an import path on Linux. BMX-16 must use the S1 fallback.
- **OP9.** Add the `ci-remote` tag, used only by DAM-08. Keep the `linux-local (pack)` and `linux-vlm` refinements.
  - Reason: all five tags are defined in `units/README.md`, and `ci-remote` appears only in DAM-08.

## Unit changes

None yet. The round-2 plan changes will be recorded here when they are committed.

## 2026-12-01 (implementation run, start)

- **Open items carried into the implementation run.**
  - **OP6 (F1, F3, F9, F10): RESOLVED by the owner, supersedes the open entry.** The owner chose to create units for F1, F3, F9 and F10 in module `mac-torch-compat` (prefix MTC, milestone M7), with deferred Apple-host checks DAM-09 and DAM-10. `airllm_base.py` is now changed by MTC-03 and MTC-04. The earlier "stay untouched" choice no longer applies. Unit changes will be recorded in the next planner round.
  - **OP1 (generate sampling default): OPEN.** `generate` is greedy by default. The class must not read `do_sample: true` from the pack's `generation_config.json` as a default; only the caller's argument counts.
  - All round-1 entries above are PROVISIONAL. The implementation Navigator may re-open one with evidence, through `navigator:pair`.

## 2026-12-01: Navigator decisions, delegated by the owner

The owner delegated all open decisions to the Navigator, so that the implementation run and its child sessions are not blocked. The owner approved these choices. Each entry was checked against the source before it was recorded.

- **MTC-OP1 (one persister per process).** One persister per process, checked in both directions. The MLX Llama class requires the MLX persister when it is constructed, and the torch base class requires the safetensors persister, as MTC-03 already does. Mixing is refused with a clear error whichever class comes first.
  - Reason: the current check runs only on the torch side. `air_llm/airllm/airllm_llama_mlx.py` calls `ModelPersister.get_model_persister()` at seven places (lines 275, 320, 347, 367, 416, 437, 453), so one check at construction covers all of them. The change touches the LMX file, so the shared-file order must be updated.
- **MTC-OP2 and MTC-OP3.** No automatic torch fallback on macOS. The MLX gate error names `backend="torch"`. Compression on a Mac is rejected with a clear error, not ported to a quantizer.
  - Reason: a silent fallback would hide a slow path, and a quantizer port is outside the Bonsai goal. Revisit after DAM-09, and only with evidence.
- **Torch import and default decoding.** Torch classes are importable by name on darwin. `AutoModel`'s default backend stays MLX. Generation is greedy unless the caller passes `do_sample=True`; the pack's `do_sample` flag is never read as a default. This closes OP1 for the Navigator's purposes, and the owner approved it.
  - Reason: keeps the Mac default unchanged and the output explicit and reproducible.
- **Shared file `air_llm/airllm/bonsai_mlx/__init__.py`.** One owner. The six BMX units that add to it (BMX-01, 03, 05, 07, 09, 12) must not touch it. An earlier unit creates the file with all exports, using lazy imports or stubs. No parallel pair may share a file, and no same-content exception is stated.
  - Reason: the same-content exception is fragile and hard to check. If the owner unit is too large, serialise the six units instead.
- **Hard blocker and DAM ordering.** `MXP-05` is a hard blocker of `BMX-16`, so the M4 closure becomes 19 units. `DAM-01` is blocked by the terminal unit of every code module. `DAM-03` and `DAM-04` run one at a time (`DAM-04` is blocked by `DAM-03`, already in place).
  - Reason: the orchestrator makes a unit available only from `blocked_by` (`prompt.md` line 60). Waves are not enforced, so the order that matters must be a blocker, not only a wave.
- **Orchestrator policy.** At most 3 implementers at once, and only for units with disjoint files and all blockers done. At most 2 reviewers at once, one per finished unit, never the unit's own implementer. A blocked unit is marked blocked with its reason, and the other ready units continue. On a usage limit, the orchestrator stops launching, commits, and records the state, then resumes from unit status on restart without retrying in a loop. A decision missing from the plan is settled by the Navigator and recorded here. DAM units never run in the container and never block a code unit.
  - Reason: bounds parallel cost and merge conflicts, and lets the run survive a usage limit without a human.

## 2026-12-01 (implementation run)

- **MXP-01 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 57d811829c06bdba726766834a7aa1b6cc4d4129.
- **MXP-02 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 0a0d368f648608e3d2752f934d49b2a7c85196f3.
- **MXP-03 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 61af4cc5c087bb2345b3f7dfa0e6ca4604817d22.
- **LMX-07 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 9c1648a02d17790a9c51c58795e3dc24cc2f32d0.
- **BMX-23 / BMX-24 (unit change, split, commit cd47bf9).** The reviser moved the criterion "`::test_every_export_resolves_when_its_module_exists` loops over `_EXPORTS` ..." unchanged from BMX-23 to the new unit BMX-24 (blocked_by BMX-23, BMX-06; phase hardening, M5). Links updated in BMX-06, BMX-11, BMX-13, LMX-05, DAM-01 and units/README.md.
  - Reason (YAGNI): as worded, the test fails on `feat/bonsai-mlx` between the BMX-05 merge (`hadamard.py` without `HadamardQuantizedEmbedding`) and the BMX-06 merge; no merge order avoids it. At BMX-23's own merge no submodule exists, so the test checks nothing, and nothing needs it there. No criterion text changed.
- **BMX-23 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 8a2a9a0e8bee986bd10560f4ce938a24ac7aad5e.
- **BMX-02 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 1c4b27983f4bcbccb58b4551ad124efba1a2121d.
- **LMX-01 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: aef36133e9ff04300e79e865049800b8f7539408.
- **BMX-03 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: a301fe1a299ffe603f3b4dc360e78fcc0fb64b77.
- **BMX-05 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 1755afd8c677c8473b01741712c5f4df31580434.
- **BMX-04 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: e8dcd680aca99ec6efc2ac565dab17acc6ad48e8.
- **BMX-01 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 2c8d631f05569a2a160c24c7b2c56f06e2e2ae2a.
- **BMX-06 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: b3a84c3002b8b39cc2654433b284ba230f059d32.
- **BMX-06 merge note.** The first merge attempt moved only the docs commits (the cherry-pick of the code commit failed silently in a command chain). `status: done` therefore stood for one commit (623f49d) without the code. The code was applied next (98bf2b5, same patch id b3a84c30...) and `feat/bonsai-mlx` now holds both. No other unit was affected. The orchestrator now checks each cherry-pick result before it merges.
- **BMX-07 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 8bf5b22c2abc033407f74e42d60b7fe0375588ca.
- **BMX-09 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 0a55fb93c14797ca3ebc5c68c424f4465825a496.
- **BMX-08 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: ee1eaeea123c3289fa3698a16bda6a747e6a8bd6.
- **BMX-10 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: d4ba6c38d9e8ac6a5a70ad4f2a90be16ea19952a.
- **BMX-13 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 6e65fe16877283a85e84ced4ee7fa807a57a705f.
- **BMX-11 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 0311621f2c7ebef675b53c02626269a62f1fb672.
- **BMX-12 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 9e3562e2f2adf11ecf034fb17ffe03fdd60eee5f. The implementer changed only the test `test_seed_is_reproducible` (logits are built under seed 0 and evaluated before the two seeded runs); the reviewer judged that this still tests the criterion as worded. OP1 stays open.
- **OP1 (recorded as decided).** OP1 (the `generate` sampling default, listed as OPEN at the top of this file) is settled by the owner-delegated Navigator decision "Torch import and default decoding" in the section "2026-12-01: Navigator decisions, delegated by the owner": `generate` is greedy unless the caller passes `do_sample=True`, and the pack's `do_sample` flag is never read as a default. The earlier "OPEN" lines are superseded. OP6 stays open. Source of this note: parent session, checked against that section.
- **OP6 (recorded as resolved).** OP6 (F1, F3, F9, F10) is resolved by the owner, as line 41 of this file says: the MTC units (MTC-01 to MTC-09, milestone M7) are in scope, with the deferred Apple-host checks DAM-09 and DAM-10. The round-1 wording (no change IDs; `airllm_base.py` and `airllm_lora.py` untouched) is superseded. No owner confirmation is pending. Source of this note: parent session, checked against line 41.
- **MXP-05 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: d1c609ab3c4ca6737e22529808f99f85dee7aa21.
- **BMX-14 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 33f19ce5e40e0fa7836a8da54557f368a70293b1. Note: step 5 of the plan greps for `gc.collect` with no match expected, but criterion AC5 requires the test to call `gc.collect()`; the criterion governs, so the one match in the test file is correct.
- **BMX-14 merge note.** My first merge attempt failed (the code cherry-pick stopped with "local changes would be overwritten"), and I wrongly reported BMX-14 as merged. The parent session caught it. Nothing reached `feat/bonsai-mlx` except the approval record. I repeated the rebase step, re-checked the patch id (33f19ce5...) and the suite (205 passed, 2 skipped), and fast-forwarded. From now on each merge step runs separately, with an explicit check of the result, and I report a merge only after I verify that the code and `status: done` are on `feat/bonsai-mlx`.
- **BMX-16 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: a1d4d668ac7d916ad8c80b1cfe8c24d62e50d492.
- **BMX-15 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 8fe622246ed9d9de388f3546e0c25c17a3a51747.
- **BMX-17 / BMX-22 (unit change, commit 8d4fb2b).** The reviser added BMX-17 to the `blocked_by` of BMX-22 (and BMX-22 to the `unblocks` of BMX-17). Reason: BMX-22's README says the user can pass a repo id to `AutoModel.from_pretrained`; that is false until BMX-17 merges (`source.py` rejects a repo id with "not a local pack directory"), and the owner policy says any order that matters must be a blocker. BMX-22 was not in the pipeline. Left stale (module files and DAM-01 text are not changed by a reviser): `modules/bonsai-mlx.md` line 41 ("BMX-22 needs 18, MXP-08") and DAM-01 step 0 calling BMX-17 a "terminal" unit.
- **BMX-17 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: c4680005c5a838ea5a6d965f5d1389f8b44d3590.
- **BMX-24 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 41bc4e4e18f16f08b704a32464f59d3d1bdd3bfd.
- **BMX-18 / DAM-02 (unit change, loosen, commit 91a87ac).** In DAM-02 step 3 the demo script now uses `200` in place of each `6` (the `max_new_tokens=6` argument and the `len(out) < 6` stop-line test). Old text: "...and `max_new_tokens=200`. It prints...". Reason (YAGNI): BMX-18's AC7 runs the Demo script of BMX-18 unchanged, and the script keeps its two literal `6`s; for DAM-02 only the token limit has to change, and both `6`s must change together, otherwise the stop line prints "ran to max_new_tokens" for any answer of 6 or more tokens that stops at EOS. DAM-02 is deferred and not in the pipeline.
- **BMX-18 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: e780fcdc91a99a7025432db3ca1a3ea2309f21bf.
- **BMX-20 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 4a20bd945a4a71a5f4bf7aaed35853adc5497847.
- **BMX-19 BLOCKED.** Step 0 of the plan (complete the second venv `$HOME/.venvs/airllm-bonsai-vlm` with the install command documented in `units/README.md`: torch, accelerate, psutil and others) was refused by the permission classifier ("Destructive or Unwanted Actions"). That is a permission decision: it was not retried, and no other route is used (no PYTHONPATH linking, no copying from the first venv). Criteria AC1 to AC5 (`linux-vlm`) need torch, accelerate and psutil in the second venv, so the unit cannot be completed here. The test file the implementer wrote (untracked, never run) was discarded with its worktree and branch `unit/BMX-19`. The owner decides the venv question; after that the unit can be reset to `planned` and implemented from the plan. BMX-19 blocks only deferred DAM-01.
- **MXP-08 / MXP-04 (unit change, commit 6d1f1c4).** The reviser added MXP-04 to the `blocked_by` of MXP-08 (and MXP-08 to the `unblocks` of MXP-04): the README install sentence needs the mlx marker of MXP-04 in `setup.py`; the owner policy says any order that matters must be a blocker.
- **Usage limit (2026-12-01, about 17:50 UTC).** The 5-hour usage limit stopped the MXP-08 reviser and the BMX-21 planner mid-work (resets at 20:00 UTC). State in git: 27 units are done (see `plans/*.md` with `status: done`); BMX-19 is blocked (second-venv install refused); `plans/MXP-08.md` is `draft` (revision unfinished; start a new Opus reviser); `plans/BMX-21.md` has no plan yet (planner stopped before it wrote the file); no `unit/*` branch or worktree remains. Next steps after the limit: finish MXP-08, plan BMX-21, BMX-22, MXP-04, MXP-06, MXP-07, LMX-02..06, LMX-08, MTC-01..09.
- **BMX-19 UNBLOCKED.** The owner approved the second-venv install and the parent session ran it: `$HOME/.venvs/airllm-bonsai-vlm` now has torch 2.15.0+cpu, accelerate 1.16.0, psutil 7.2.2, mlx 0.32.5 and mlx_vlm 0.8.1 (import check repeated by the orchestrator: passes; the repo and the mlx-vlm checkout are clean). Step 0 of the BMX-19 plan (the install) is therefore already done and must not be repeated; the implementer only verifies the imports. Plan status goes back from `blocked` to `planned`. The `## Blocked` section in the plan stays as history.
- **MXP-04 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: d83c17e51393f4f52c7cc83f476701f97d6e4a62.
- **BMX-19 review.** Code APPROVED by the Sonnet reviewer (one part), who also ran sensitivity mutations: a head-mapping error, a query/gate split error, a decay error and a beta error each make a test fail (the last two only through the cache comparison); a 2% RoPE-theta error is not detected by the 5-token tiny prompt (noted, not required by the plan). Patch id: 388a6c8e13298eba61a2934d4a13c1631890a796.
- **BMX-21 (Navigator decision, 2026-12-01).** Option (b). The unit closes as "not feasible on this host" for criterion 1. The implementation: only the module-level skip test (criterion 2) and the opt-in `test_real_pack_cpu_smoke` (it also skips when the pack is missing or the available RAM is too low); no component tests; no full forward pass here. `## Result` of the unit file records the honest reason (Linux aarch64, about 3.9 GB RAM in total, about 1.0 to 1.4 GB available and shared, swap in use; no run attempted; the memory and time estimates are unmeasured; a full 27B forward pass is forbidden in this container). Criterion 2 is ticked after it passes. Criterion 3 ("holds the report of one run, or the recorded reason") is ticked once `## Result` holds the reason and the orchestrator has read it (the Navigator first said "unticked", then accepted the challenge: its recorded-reason branch is satisfied). Criterion 1 stays unticked; the Navigator decided the unit is complete without it. A run on a larger host can fill `## Result` later without a contract change.
  - Reason: the unit's A5 clause provides the route; prompt.md forbids the full forward here; component tests are not required by any criterion and load real tensors on a host with little free memory.
- **MXP-08 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 5393d5f639166684d01634bd5bebecadf91df52d.
- **BMX-21 review (REWORK).** Patch id of the first review: dbbc6ce8e6c227e827c82b3dd821f3d56622d071. REWORK list: (1) `## Result` in `units/BMX-21-real-pack-cpu-smoke.md` has a factual slip in the sentence "Both are above the test's RAM guard (2800 MiB ...) and exceed the free RAM here": the estimated peak (1.6 to 2.0 GB) is below 2800 MiB, and the time estimate is not a memory figure. Correction: say that the estimated peak (1.6 to 2.0 GB) exceeds the free RAM here (about 1.8 GB, shared with other agents), and that the measured `MemAvailable` is below the guard's 2800 MiB, so the test would skip on this host; do not say the estimates are above the guard. Change only this sentence, and keep `## Result` the only change to the unit file. Everything else checked out.
- **MXP-06 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 681affc10acb246e54e3a164b3fc1088509078d7.
- **BMX-21 review (second).** Code APPROVED by the Sonnet reviewer after the REWORK (one part). Patch id (code): dbbc6ce8e6c227e827c82b3dd821f3d56622d071. The unit closes by the Navigator decision (option (b)): criteria 2 and 3 ticked, criterion 1 not ticked and the unit complete without it.
- **MXP-07 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: f432c649136c71c9c778c412f97fa3f590bd6636.
- **BMX-22 BLOCKED.** The implementer finished the README part (commit `ed2568a` on branch `unit/BMX-22`: README.md only, plan text exactly, checks AC1, AC2, AC4, AC5 and the guards passed, AC3 passed as an equivalent run on a tiny pack in a temp directory), but the Write of the new test file `air_llm/tests/test_bonsai_readme_example.py` (a Files entry of the unit, plan step 3) was refused by the permission classifier ("Destructive or Unwanted Actions"). That is a permission decision: it was not retried and the file is not written by another route. Criterion AC3 (and the other test-file criteria) need that file, so the unit cannot close here. The branch `unit/BMX-22` with the README commit is kept (a later implementer continues from it). The owner decides whether the classifier may allow that file; after that the status can go back to `planned`. BMX-22 blocks only DAM-01, MTC-08 is not blocked by it (checked: MTC-08 is blocked by BMX-16 and MXP-05 only, both done).
- **Correction to the BMX-22 BLOCKED entry.** The last sentence there was wrong. MTC-08 IS blocked by BMX-22 (`units/MTC-08-*.md`: `blocked_by` includes BMX-22, MTC-04, MTC-05, MTC-06, MTC-07, MTC-09), so MTC-08 cannot start while BMX-22 is blocked. BMX-22 therefore blocks MTC-08 (and DAM-01).
- **MTC-01 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: 79571041d0c169842d3205657f506819dc58641b.
- **LMX-02 review.** Code APPROVED by the Sonnet reviewer (one part). Patch id: edb108e575f598e6300d0b9e28f3c4b83eba9933.
