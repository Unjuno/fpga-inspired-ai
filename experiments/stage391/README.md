# Stage 391 — Prefill microbatch size and peak RSS

Repeat Stage 390's Linux fork protocol with top-eight sizing. Write each
microbatch into the same compact prefix buffer and reuse one layer of key
scratch. Decode all 64 requests together on eight lanes. Run
`source ../stage34/env.sh` then `python chunk391.py` here.

| Prefill width | Median peak KiB | Median peak minus starting RSS KiB | Peak reached by end of prefill |
|---:|---:|---:|---:|
| 64 | 205690 | 37562 | 20/20 |
| 32 | 195936 | 27780 | 20/20 |
| 16 | 191068 | 22912 | 20/20 |
| 8 | 189438 | 21284 | 0/20 |
| 4 | 187788 | 19636 | 0/20 |

All 100 outputs matched the width-64 control. Width 16 reduced median
process peak by 14,622 KiB within this run. At smaller widths the high-water
mark increased after prefill. Compare within this stage because parent RSS
can change between launches. Stage 392 measures warm timings separately.
