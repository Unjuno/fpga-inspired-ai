# Stage 435 — Lane compaction inside parallel inference

Run `python pipeline435.py` here with Stage 433 dependencies. Build
Stage 378 twice in separate temporary directories. The original library
uses the standard eight-lane kernel. The other enables compaction and
disables histogram writes for this experiment. The compact wrapper has
one extra Python call. Time Stage 393's pipeline including prefill and
parallel scheduling, excluding build and persistent executor startup.

Use Stage 364 blocks 0–2 and head 118. Each variant gets one traced
warmup and four timing rotations. Hidden mismatches from warmup repeat
on timed rows. All 480 timed IDs and all hidden comparisons matched.
Median total ratios versus original across 12 pairs per cell follow.

| Profile | Queue 2 exact | Queue 2 tile | Stripe 4 exact | Stripe 4 tile |
|---|---:|---:|---:|---:|
| Short | 1.035 | 1.005 | 1.077 | 1.043 |
| Long | 0.992 | 0.993 | 1.104 | 1.054 |
| One | 0.919 | 1.129 | 0.943 | 0.950 |
| Uniform | 0.908 | 0.865 | 0.991 | 0.920 |
| Stop ID 32 | 0.844 | 0.810 | 0.940 | 0.996 |

Queue 2 uses eight-request groups and Stripe 4 uses sixteen. Both
worker count and schedule change. Full waves expose overhead and noise.
The fast native stop result from Stage 434 attenuates when prefill is
included. These stages also use different head seeds.
