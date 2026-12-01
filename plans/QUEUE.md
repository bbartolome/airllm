# Queue of candidate units

Written by the scout. Done so far: MXP-01, MXP-02, MXP-03 (each `plans/MXP-0N.md` is `status: done`). Units with a plan file are left out. DAM units (`deferred: true`) are left out.

First milestone not complete: **M2** (M1 demo gate is met: all three M1 units are done). M2 demo: a tiny synthetic pack loads one component at a time with the stored dtypes, and a packed linear matches a NumPy reference. Demo-path units first: BMX-23, BMX-02, BMX-03, BMX-05, BMX-04.

Order: M2 first, then M3 to M5 and M7 by the shortest dependency path to each demo (M3 gate BMX-11, M4 demo BMX-18). M6 (LMX, independent) is interleaved at its README wave positions. MXP-05 is an M5 unit, placed before BMX-16 because it is a hard blocker of BMX-16 on the M4 path. Remaining M5 units follow M4. M7 (MTC) comes last, per `modules/mac-torch-compat.md` ("Ordering").

"Available now" means every `blocked_by` unit is `done`. Available now: BMX-23, BMX-02, LMX-07, LMX-01, LMX-02, MXP-04, MXP-05, MXP-06, MXP-08, MTC-01, MTC-06, MTC-07.

| # | Unit | Milestone | Available now | Reason |
|---|---|---|---|---|
| 1 | BMX-23 | M2 | yes | Blocked by MXP-01 (done). Owns the package file; blocker of BMX-03 and BMX-05 |
| 2 | BMX-02 | M2 | yes | Blocked by MXP-01 (done). Tiny pack fixture; blocker of BMX-04 |
| 3 | LMX-07 | M6 | yes | No blockers. Wave 0, interleaved (no BMX dependency) |
| 4 | LMX-01 | M6 | yes | Blocked by MXP-01 (done). Wave 1 |
| 5 | LMX-02 | M6 | yes | Blocked by MXP-01 (done). Wave 1 |
| 6 | BMX-03 | M2 | no | Blocked by BMX-23. Key map; blocker of BMX-04 |
| 7 | BMX-05 | M2 | no | Blocked by BMX-23. Hadamard and packed linear; M2 demo (packed linear) |
| 8 | BMX-04 | M2 | no | Blocked by BMX-02, BMX-03. M2 demo (component loader) |
| 9 | BMX-01 | M2 | no | Blocked by BMX-23. Config reader; needed by BMX-08, BMX-10, BMX-13 |
| 10 | BMX-06 | M2 | no | Blocked by BMX-05. Packed embedding; M2 milestone unit, off the demo path |
| 11 | LMX-08 | M6 | no | Blocked by LMX-07. Wave 1 |
| 12 | LMX-03 | M6 | no | Blocked by LMX-01, LMX-02. Wave 2 |
| 13 | BMX-07 | M3 | no | Blocked by BMX-23. Partial RoPE; on the path to BMX-11 via BMX-08 |
| 14 | BMX-09 | M3 | no | Blocked by BMX-23. Gated delta recurrence; on the path to BMX-11 via BMX-10 |
| 15 | BMX-08 | M3 | no | Blocked by BMX-01, BMX-05, BMX-07. Full-attention layer; needed by BMX-11 |
| 16 | BMX-10 | M3 | no | Blocked by BMX-01, BMX-05, BMX-09. GDN layer; needed by BMX-11 |
| 17 | LMX-04 | M6 | no | Blocked by LMX-03. Wave 3 |
| 18 | BMX-11 | M3 | no | Blocked by BMX-04, BMX-08, BMX-10. M3 demo gate (layers) |
| 19 | LMX-05 | M6 | no | Blocked by LMX-04. Wave 4 |
| 20 | BMX-13 | M4 | no | Blocked by BMX-01, BMX-04. Constructor; critical path to BMX-18 |
| 21 | BMX-14 | M4 | no | Blocked by BMX-06, BMX-11, BMX-13. Streaming forward; critical path to BMX-18 |
| 22 | LMX-06 | M6 | no | Blocked by LMX-05. Wave 5. Needed by MTC-09 |
| 23 | MXP-05 | M5 | yes | No blockers. Hard blocker of BMX-16 on the M4 path, so placed here |
| 24 | BMX-12 | M4 | no | Blocked by BMX-23. Sampler and EOS defaults; needed by BMX-15 |
| 25 | BMX-15 | M4 | no | Blocked by BMX-12, BMX-14. Generate with EOS stop; critical path to BMX-18 |
| 26 | BMX-16 | M4 | no | Blocked by BMX-13, MXP-05. AutoModel routing; needed by BMX-18 |
| 27 | BMX-18 | M4 | no | Blocked by BMX-15, BMX-16. **M4 demo gate** |
| 28 | BMX-17 | M4 | no | Blocked by BMX-13. Hub source; phase generation only, not a blocker of BMX-18 |
| 29 | BMX-19 | M5 | no | Blocked by BMX-14. Parity on the tiny pack |
| 30 | BMX-20 | M5 | no | Blocked by BMX-15. Check script; needed by BMX-21 |
| 31 | BMX-21 | M5 | no | Blocked by BMX-20. Opt-in CPU smoke |
| 32 | MXP-04 | M5 | yes | No blockers. Packaging; needed by MXP-07 |
| 33 | MXP-06 | M5 | yes | Blocked by MXP-01, MXP-02, MXP-03 (all done). Linux CI workflow |
| 34 | MXP-08 | M5 | yes | No blockers. README Mac path; needed by BMX-22 |
| 35 | MXP-07 | M5 | no | Blocked by MXP-04 (not done). macOS CI workflow |
| 36 | BMX-22 | M5 | no | Blocked by BMX-18, MXP-08. README Bonsai section; needed by MTC-08 |
| 37 | MTC-01 | M7 | yes | No blockers. Persister kind; needed by MTC-03, MTC-09 |
| 38 | MTC-06 | M7 | yes | No blockers. LoRA default device |
| 39 | MTC-07 | M7 | yes | No blockers. Inference example |
| 40 | MTC-03 | M7 | no | Blocked by MTC-01. Base class asks for safetensors; chain on `airllm_base.py` with MTC-04 |
| 41 | MTC-04 | M7 | no | Blocked by MTC-03. Compression guard |
| 42 | MTC-02 | M7 | no | Blocked by BMX-16, MXP-05. Same file as BMX-16 (`airllm/__init__.py`) |
| 43 | MTC-09 | M7 | no | Blocked by LMX-06, MTC-01. Same file as LMX-06 (`airllm_llama_mlx.py`) |
| 44 | MTC-05 | M7 | no | Blocked by BMX-16, MTC-02, MTC-03. Same file as BMX-16 (`auto_model.py`) |
| 45 | MTC-08 | M7 | no | Blocked by BMX-22, MTC-04, MTC-05, MTC-06, MTC-07, MTC-09. Same file as BMX-22 (`README.md`) |
