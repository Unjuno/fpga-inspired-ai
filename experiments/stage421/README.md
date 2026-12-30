# Stage 421 — Routing a shared input and six single-entry banks

Run `python hybrid421.py` here using Stage 415 simulation and Stage 417
routing dependencies. Expose the bank replacement-ready vector from
Stage 415. Select the first admissible shared descriptor, shift the suffix
and permit simultaneous push. The output stage keeps the RR arbiter.
Both configurations matched Stage 420 on every checked cycle of 64 traces,
including input readiness and the issue descriptor.

| Total slots | Shared slots | Cells | Median MHz | Seeds meeting 50 MHz |
|---|---:|---:|---:|---:|
| 12 | 6 | 393 | 58.13 | 3/3 |
| 24 | 18 | 844 | 39.94 | 0/3 |

At 12 slots, 273 phase cycles at the median clock project to 4.70 µs.
Both standalone alternatives were near 3.71 µs in Stage 419. At 24 slots,
198 cycles project to 4.96 µs despite reduced stalls. This implementation
combines bank replacement checks and shared queue movement in one cycle.
It misses the timing target at depth 18. The HX8K routes used automatic
pins and allow timing failures. No board throughput was measured.
