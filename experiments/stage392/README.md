# Stage 392 — Warm timing and numerical checks for prefill widths

Run `source ../stage34/env.sh`, `python timing392.py` and `python report.py`
here. The report also reads Stages 388–391. Use one Xeon Platinum 8573C
thread, heads 116 and 118, two Stage 352 blocks, and the one and uniform
profiles. Trace each width once before five timed rotations. The warmup
comparison counts are repeated on timed rows. All compact prefixes, final
prefill states and incremental normalized hidden traces matched width 64
bitwise. All 200 timed outputs matched the same reference.

| Width | Median prefill ratio | Median total ratio | Total faster pairs |
|---:|---:|---:|---:|
| 64 | 1 | 1 | — |
| 32 | 0.899 | 0.920 | 35/40 |
| 16 | 0.887 | 0.915 | 36/40 |
| 8 | 0.920 | 0.943 | 34/40 |
| 4 | 1.037 | 1.030 | 16/40 |

Ratios pair each run with the same head, block, profile and rotation at
width 64. Total includes prefill, suffix allocation and native decoding
through the wrapper. Width 16 had the lowest median here. Width 4 had the
smallest cold peak in Stage 391 but incurred extra latency. Repeated prompts
and shared CPU noise limit the ranking. Hardware cache misses were not
measured, and these are CPU results only.
