# Stage 395 — Cap ordering across double-buffer boundaries

Run `source ../stage34/env.sh` then `python order395.py` here. Use Stage 364
blocks 0–2 and head 117. Compare pingpong widths 8, 16 and 32 in original
order and stable descending declared cap order. Restore original output
order before comparing with bulk. Timing includes permutation and inverse
permutation. One warmup and six rotations give 18 pairs per cell.

Cells show aggregate decode ticks across blocks once and median total time
relative to FIFO width 16. All 324 runs matched padded IDs.

| Width and order | Long | One | Uniform |
|---|---:|---:|---:|
| 8 FIFO | 744 / 1.005 | 156 / 1.074 | 681 / 1.049 |
| 8 sorted | 744 / 1.014 | 156 / 1.080 | 437 / 1.002 |
| 16 FIFO | 744 / 1 | 150 / 1 | 543 / 1 |
| 16 sorted | 744 / 0.988 | 147 / 0.990 | 412 / 0.950 |
| 32 FIFO | 744 / 1.021 | 138 / 0.988 | 463 / 1.110 |
| 32 sorted | 744 / 1.016 | 129 / 0.966 | 405 / 1.014 |

Sorted width 32 minimized uniform ticks but sorted width 16 minimized
median uniform wall time. Sorting provides no tick benefit on equal caps.
These tests know caps in advance and use no early stops.
