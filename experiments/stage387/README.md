# Stage 387 — Combining layer scratch with cap-sized pools

Run `source ../stage34/env.sh` and `python combine387.py` here. Repeat
Stage 385 inputs with one warmup and three rotations of unrestricted dense,
Stage 383 packed SIMD with 128 suffix slots, and Stage 386 scratch SIMD
with cap-based sizing and reserve. The candidate uses only declared limits.
The table reports median paired full CPU time ratios and faster-pair counts.
All 216 runs matched unrestricted IDs. The combined path matched dense tick
counts without blocked lane ticks.

| Cap | Suffix slots | Combined / dense | Faster | Combined / pack | Faster |
|---|---:|---:|---:|---:|---:|
| 4 | 64 | 0.935 | 18/18 | 0.951 | 16/18 |
| 16 | 128 | 0.892 | 18/18 | 0.958 | 18/18 |
| 32 | 256 | 0.893 | 18/18 | 0.840 | 18/18 |
| 32 with stop ID 32 | 256 | 0.938 | 15/18 | 0.919 | 16/18 |

At fixed 32 the candidate doubles the suffix capacity relative to pack.
It also avoids staging a full dense KV cache during prefill. The combined
timings cannot separate these effects. Both paged variants still store
all 64 prefixes. Dense uses a different Python validation wrapper. The
short repeated workload on a shared CPU limits generalization. Actual
allocator high-water memory and mixed per-request caps remain open.
