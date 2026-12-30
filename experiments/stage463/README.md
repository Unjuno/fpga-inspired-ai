# Stage 463 — Rotate held-out placements for scheduling

Run `python transfer463.py` then `python report.py` with the Stage 462 setup. Independently fit on each route and on each sum of two route weight vectors. Evaluate the latter only on the omitted placement. The fit column lists calibration placement IDs. The code, training positions and evaluation streams are unchanged.

| Training weights | Target 1 | Target 2 | Target 3 |
|---|---:|---:|---:|
| Sink counts |3837339105|3798286385|3835766359|
| Placement 1 |3837880600|3800012343|3836539349|
| Placement 2 |3837037876|3798583223|3835688491|
| Placement 3 |3837851179|3799365323|3835786059|
| Other two pooled |3837999131|3799476403|3836195389|

Entries are wire-weighted transitions summed over three heads and four blocks. Pooled routing loses to fanout on all targets. Placement 2 beats fanout on both other targets but loses on itself. Across targets it beats fanout by only 82,259 out of 11,471,391,849 weighted changes. Picking that route after seeing the results would bias the comparison. Three placements do not support a general ranking.
