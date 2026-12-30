# Stage 385 — Separating pool size from the progress reserve

Run Stage 384. Seeds 117 and 118, three Stage 364 blocks each, one warmup
and five rotations give 30 paired full-time ratios per cell. Timings on
one Xeon Platinum 8573C thread include prefill, allocation, conversion,
decode and wrapper checks. All 600 outputs matched dense IDs. See Stage
384 for the numerical differences hidden by those matches.

| Cap | Pack / dense | Direct / dense | Sized / dense | Guard / dense |
|---|---:|---:|---:|---:|
| 4 | 0.964 | 1.403 | 1.414 | 1.454 |
| 16 | 0.947 | 1.223 | 1.225 | 1.257 |
| 32 | 1.054 | 1.252 | 1.121 | 1.112 |
| 32 with stop ID 32 | 0.987 | 1.418 | 1.427 | 1.418 |

At cap four, reducing the pool to 64 slots while keeping the old reserve
increased ticks from 24 to 39. Adjusting the reserve restored 24. At cap
16 it reduced 127 ticks to 120 without changing the 128-slot pool. At cap
32 increasing capacity to 256 slots cut 439 ticks to 248 on fixed lengths.
Guard had no blocked lane ticks, but the direct prefill path was still
slower overall. Sized and guard are equivalent in reservation size at 32.
Timing variation between them is a useful noise control.

After Stage 386 run `python report.py` here to summarize both stages.
