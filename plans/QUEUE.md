# Queue of candidate units

Written by the scout. Done so far: MXP-01, MXP-02, MXP-03, LMX-07, BMX-23 (each `plans/<id>.md` is `status: done`). Units with a plan file are left out (BMX-02 has a draft plan, so it is left out too). DAM units (`deferred: true`) are left out.

First milestone not complete: **M2** (M1 demo gate is met: MXP-01, MXP-02, MXP-03 are done). M2 demo: a tiny synthetic pack loads one component at a time with the stored dtypes, and a packed linear matches a NumPy reference. Demo-path units first: BMX-03, BMX-05, BMX-04 (BMX-04 also needs BMX-02, which has a draft plan and is not done).

Order: M2 first, then M3 (gate BMX-11), M4 (demo BMX-18), M5, M7, by the shortest dependency path to each demo. M6 (LMX, independent) is interleaved at its README wave positions. MXP-05 is an M5 unit, placed before BMX-16 because it is a hard blocker of BMX-16 on the M4 path. M7 (MTC) comes last, per `modules/mac-torch-compat.md` ("Ordering"); within M7 the closure of MTC-05 comes first.

"Available now" means every `blocked_by` unit is `done`. Available now: BMX-03, BMX-05, BMX-01, BMX-07, BMX-09, BMX-12, LMX-01, LMX-02, LMX-08, MXP-04, MXP-05, MXP-06, MXP-08, MTC-01, MTC-06, MTC-07.

| # | Unit | Milestone | Available now | Reason |
|---|---|---|---|---|
| 1 | BMX-03 | M2 | yes | Blocked by BMX-23, MXP-01 (both done). Key map; blocker of BMX-04 |
| 2 | BMX-05 | M2 | yes | Blocked by BMX-23, MXP-01 (both done). Hadamard and packed linear; M2 demo (packed linear) |
| 3 | BMX-04 | M2 | no | Blocked by BMX-02 (draft plan, not done), BMX-03. M2 demo (component loader) |
| 4 | BMX-01 | M2 | yes | Blocked by BMX-23, MXP-01 (both done). Config reader; needed by BMX-08, BMX-10, BMX-13 |
| 5 | BMX-06 | M2 | no | Blocked by BMX-05. Packed embedding; M2 phase gate, off the demo path |
| 6 | LMX-01 | M6 | yes | Blocked by MXP-01 (done). Wave 1 |
| 7 | LMX-02 | M6 | yes | Blocked by MXP-01 (done). Wave 1 |
| 8 | LMX-08 | M6 | yes | Blocked by LMX-07 (done). Wave 1 |
| 9 | BMX-07 | M3 | yes | Blocked by BMX-23, MXP-01 (both done). Partial RoPE; on the path to BMX-11 via BMX-08 |
| 10 | BMX-09 | M3 | yes | Blocked by BMX-23, MXP-01 (both done). Gated delta recurrence; on the path to BMX-11 via BMX-10 |
| 11 | BMX-08 | M3 | no | Blocked by BMX-01, BMX-05, BMX-07. Full-attention layer; needed by BMX-11 |
| 12 | BMX-10 | M3 | no | Blocked by BMX-01, BMX-05, BMX-09. GDN layer; needed by BMX-11 |
| 13 | BMX-11 | M3 | no | Blocked by BMX-04, BMX-08, BMX-10. M3 demo gate (layers) |
| 14 | LMX-03 | M6 | no | Blocked by LMX-01, LMX-02. Wave 2 |
| 15 | LMX-04 | M6 | no | Blocked by LMX-03. Wave 3 |
| 16 | BMX-12 | M4 | yes | Blocked by BMX-23, MXP-01 (both done). Sampler and EOS defaults; needed by BMX-15 |
| 17 | MXP-05 | M5 | yes | No blockers. Hard blocker of BMX-16 on the M4 path, so placed here |
| 18 | BMX-13 | M4 | no | Blocked by BMX-01, BMX-04. Constructor; critical path to BMX-18 |
| 19 | BMX-14 | M4 | no | Blocked by BMX-06, BMX-11, BMX-13. Streaming forward; critical path to BMX-18 |
| 20 | BMX-15 | M4 | no | Blocked by BMX-12, BMX-14. Generate with EOS stop; critical path to BMX-18 |
| 21 | BMX-16 | M4 | no | Blocked by BMX-13, MXP-05. AutoModel routing; needed by BMX-18 |
| 22 | BMX-18 | M4 | no | Blocked by BMX-15, BMX-16. **M4 demo gate** |
| 23 | BMX-17 | M4 | no | Blocked by BMX-13. Hub source; phase generation only, not a blocker of BMX-18 |
| 24 | LMX-05 | M6 | no | Blocked by LMX-04. Wave 4 |
| 25 | LMX-06 | M6 | no | Blocked by LMX-05. Wave 5. Needed by MTC-09 |
| 26 | BMX-19 | M5 | no | Blocked by BMX-14. Parity on the tiny pack |
| 27 | BMX-20 | M5 | no | Blocked by BMX-15. Check script; needed by BMX-21 |
| 28 | BMX-21 | M5 | no | Blocked by BMX-20. Opt-in CPU smoke |
| 29 | BMX-24 | M5 | no | Blocked by BMX-06 (not done), BMX-23 (done). Lazy-export resolve check |
| 30 | MXP-04 | M5 | yes | No blockers. Packaging; needed by MXP-07 |
| 31 | MXP-06 | M5 | yes | Blocked by MXP-01, MXP-02, MXP-03 (all done). Linux CI workflow |
| 32 | MXP-08 | M5 | yes | No blockers. README Mac path; needed by BMX-22 |
| 33 | MXP-07 | M5 | no | Blocked by MXP-04 (not done). macOS CI workflow |
| 34 | BMX-22 | M5 | no | Blocked by BMX-18, MXP-08. README Bonsai section; needed by MTC-08 |
| 35 | MTC-01 | M7 | yes | No blockers. Persister kind; on the MTC-05 path |
| 36 | MTC-03 | M7 | no | Blocked by MTC-01. Base class asks for safetensors; on the MTC-05 path |
| 37 | MTC-02 | M7 | no | Blocked by BMX-16, MXP-05. Same file as BMX-16 (`airllm/__init__.py`); on the MTC-05 path |
| 38 | MTC-05 | M7 | no | Blocked by BMX-16, MTC-02, MTC-03. Same file as BMX-16 (`auto_model.py`). **M7 torch-route gate** |
| 39 | MTC-04 | M7 | no | Blocked by MTC-03. Compression guard (F3) |
| 40 | MTC-06 | M7 | yes | No blockers. LoRA default device (F9) |
| 41 | MTC-07 | M7 | yes | No blockers. Inference example (F10) |
| 42 | MTC-09 | M7 | no | Blocked by LMX-06, MTC-01. Same file as LMX-06 (`airllm_llama_mlx.py`) |
| 43 | MTC-08 | M7 | no | Blocked by BMX-22, MTC-04, MTC-05, MTC-06, MTC-07, MTC-09. Same file as BMX-22 (`README.md`). **M7 torch-guards gate** |
