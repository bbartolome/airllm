## Deferred Apple manual

This module holds every check that cannot run on the Linux planning host: the real pack against mlx-vlm on Metal, peak memory, speed, the install failure on an Intel Mac, the open points of section 10 of `docs/apple-silicon-limitations.md`, a 70B split, the PyTorch MPS route and the Mac side of the torch-class fixes (DAM-09, DAM-10), and the first CI runs. Every unit here has `deferred: true`.

**Rule.** No code unit is blocked by a unit of this module. Inside the module there is an order: DAM-02, DAM-03, DAM-06, DAM-07, DAM-09 and DAM-10 wait for DAM-01, and DAM-04 waits for DAM-03. DAM-01 waits for every code unit, so that its test run covers all of them. In this module `blocked_by` lists bare unit ids, because the blockers come from every module. A unit here may be blocked by code units, because it checks their result. When a check fails, the finding becomes a new code unit in the module that owns the code; the deferred unit itself changes no repository code.

### Ordering

DAM-01 prepares the Mac host and runs the test suite on Metal; the other Mac checks wait for it. DAM-05 needs an Intel Mac or a Rosetta Python and nothing else. DAM-08 needs a push to GitHub.

### Dependency graph

```
DAM-01 host check, install, test suite on Apple silicon   (needs the terminal units of every code module:
                                                            BMX-17, 19, 21, 22; MXP-06, 07; LMX-06, 08; MTC-08)
 ├─ DAM-02 Bonsai output against mlx-vlm: first logits, first 20 tokens   (needs BMX-20)
 ├─ DAM-03 Bonsai peak memory                                              (needs BMX-20)
 │    └─ DAM-04 Bonsai prefill and decode speed; Metal kernel decision     (needs BMX-20, DAM-03: never measured together)
 ├─ DAM-06 Llama points of section 10                                      (needs LMX-06)
 ├─ DAM-07 70B split: peak memory and time                                 (needs LMX-08)
 ├─ DAM-09 PyTorch MPS route through AutoModel(backend="torch")            (needs MTC-05, MTC-09)
 └─ DAM-10 macOS: torch exports, compression error, example, LoRA          (needs MTC-02, MTC-04, MTC-06, MTC-07)
DAM-05 Intel Mac or Rosetta: install and import error                      (needs MXP-04, MXP-05)
DAM-08 first CI runs on GitHub                                             (needs MXP-06, MXP-07)
```

### Parallelism

After DAM-01: DAM-02, DAM-03, DAM-06, DAM-07, DAM-09 and DAM-10 in any order; DAM-04 after DAM-03. They share the machine, so run them one at a time when memory or speed is measured. DAM-05 and DAM-08 at any time after their blockers.

### Cross-cutting decisions

- **Host requirements** are those of `docs/apple-silicon-review.md` section 7: macOS 14.0 or later, Apple silicon, native arm64 CPython 3.11 or later in a virtual environment, no Rosetta, 32 GB of RAM advised, about 9 GB of disk for the pack.
- **The venv on the Mac** also lives outside the worktree: `$HOME/.venvs/airllm-bonsai`. It is built with the install procedure of `units/README.md`, plus mlx-vlm from the local checkout. `pip install -e air_llm` is not used on the Mac either; the tests run from `air_llm/`. The declared dependencies (P1) are proven by a non-editable install into a throwaway venv (DAM-01).
- **The pack** is at `.models/Ternary-Bonsai-2.5-27B-mlx-2bit/` and is never committed. `scripts/apple_silicon_check.py --hash-pack` proves that it is complete.
- **Evidence.** Each unit records its result in its own unit file, under a new `## Result` section: the date, the machine (chip, RAM, macOS, mlx version), the commands, and the numbers. No other file changes.
- **Tools.** Bonsai checks use `scripts/bonsai_check.py` (BMX-20). No deferred unit needs code that a code unit has not delivered.

### Out of scope

- Fixing what a check finds.
- Vision input of the Bonsai pack, the MTP head.
- Fixing an MPS failure of the torch route: DAM-09 only records it.
