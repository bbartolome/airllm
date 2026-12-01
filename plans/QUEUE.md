# Queue of candidate units

Written by the scout. Nothing is merged yet, and no unit has a plan, so the list holds every code unit (`deferred: false`) in order. Units with `deferred: true` (DAM) are left out.

Order: milestone M1 first, then M2, M3 and M4 by the shortest dependency path to each milestone's demo. M5 and M6 follow, in the wave order of `units/README.md`, so that the LMX module interleaves. A unit is available now only when its `blocked_by` is empty, because nothing is merged.

| Unit | Milestone | Available now | Reason |
|---|---|---|---|
| MXP-01 | M1 | yes | No blockers. Critical path to the demo, and it unblocks every BMX and LMX unit |
| MXP-02 | M1 | yes | No blockers. M1 demo needs it (CUDA skips) |
| MXP-03 | M1 | yes | No blockers. M1 demo needs it (offline test_automodel) |
| BMX-02 | M2 | no | Blocked by MXP-01 |
| BMX-03 | M2 | no | Blocked by MXP-01 |
| BMX-05 | M2 | no | Blocked by MXP-01 |
| BMX-01 | M2 | no | Blocked by MXP-01 |
| BMX-04 | M2 | no | Blocked by BMX-02, BMX-03 |
| BMX-06 | M2 | no | Blocked by BMX-05. Gate of phase packed-modules |
| BMX-07 | M3 | no | Blocked by MXP-01 |
| BMX-09 | M3 | no | Blocked by MXP-01 |
| BMX-08 | M3 | no | Blocked by BMX-01, BMX-05, BMX-07 |
| BMX-10 | M3 | no | Blocked by BMX-01, BMX-05, BMX-09 |
| BMX-11 | M3 | no | Blocked by BMX-04, BMX-08, BMX-10. Gate of phase layers |
| BMX-12 | M4 | no | Blocked by MXP-01. Needed by BMX-15 |
| BMX-13 | M4 | no | Blocked by BMX-01, BMX-04. Critical path |
| BMX-14 | M4 | no | Blocked by BMX-06, BMX-11, BMX-13. Critical path |
| BMX-15 | M4 | no | Blocked by BMX-12, BMX-14. Critical path |
| BMX-16 | M4 | no | Blocked by BMX-13. Needed by BMX-18 |
| BMX-18 | M4 | no | Blocked by BMX-15, BMX-16. M4 demo gate |
| BMX-17 | M4 | no | Blocked by BMX-13. Phase generation only, not a blocker of BMX-18 |
| MXP-04 | M5 | yes | No blockers. Wave 0, packaging |
| MXP-05 | M5 | yes | No blockers. Wave 0, packaging |
| MXP-08 | M5 | yes | No blockers. Wave 0, docs. Needed by BMX-22 |
| MXP-06 | M5 | no | Blocked by MXP-01, MXP-02, MXP-03 |
| MXP-07 | M5 | no | Blocked by MXP-01, MXP-02, MXP-03, MXP-04 |
| BMX-19 | M5 | no | Blocked by BMX-14 |
| BMX-20 | M5 | no | Blocked by BMX-15 |
| BMX-21 | M5 | no | Blocked by BMX-20 |
| BMX-22 | M5 | no | Blocked by BMX-18, MXP-08 |
| LMX-07 | M6 | yes | No blockers. Wave 0, interleaved (independent of BMX) |
| LMX-01 | M6 | no | Blocked by MXP-01. Wave 1 |
| LMX-02 | M6 | no | Blocked by MXP-01. Wave 1 |
| LMX-03 | M6 | no | Blocked by LMX-01, LMX-02. Wave 2 |
| LMX-04 | M6 | no | Blocked by LMX-03. Wave 3 |
| LMX-05 | M6 | no | Blocked by LMX-04. Wave 4 |
| LMX-06 | M6 | no | Blocked by LMX-05. Wave 5 |
| LMX-08 | M6 | no | Blocked by LMX-07. Wave 6 |
