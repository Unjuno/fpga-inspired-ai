# Stage 371 — Refill under known output budgets

Four consecutive blocks of 64 Stage 352 prompts, seed 116, one CPU thread.
Each width and profile gets one warmup per policy and four rotations of
policy order. The timer surrounds the native call including initial heads,
scheduling, sorting where used, and incremental decoding. It excludes prefill,
Python output allocation and validation. Prefix banks are reused. Each
generated KV entry is overwritten before use. These are CPU measurements,
with repeated inputs and possible system noise.

Each cell gives useful incremental steps divided by available lane ticks
and median paired speedup over fixed across 16 block/rotation pairs.
All padded outputs matched truncated full-length width-four fixed decoding.

| Caps | Lanes | Fixed | Refill | Sorted | Longest |
|---|---:|---:|---:|---:|---:|
| 16 | 4 | 100% / 1 | 100% / 1.017 | 100% / 1.003 | 100% / 1.017 |
| 16 | 8 | 100% / 1 | 100% / 0.991 | 100% / 1.019 | 100% / 1.005 |
| 4 or 28 equally | 4 | 58.0% / 1 | 94.7% / 1.267 | 100% / 1.287 | 100% / 1.272 |
| 4 or 28 equally | 8 | 57.1% / 1 | 87.9% / 1.163 | 100% / 1.240 | 100% / 1.229 |
| 2–32 cyclic | 4 | 63.4% / 1 | 97.5% / 1.151 | 96.8% / 1.174 | 99.9% / 1.236 |
| 2–32 cyclic | 8 | 56.4% / 1 | 92.0% / 1.169 | 91.5% / 1.209 | 99.5% / 1.276 |

Caps are shuffled within each block. Equal lengths leave no idle lanes to
recover. Sorting alone filled every lane on the balanced two-length mix.
The wider spread favored longest-first refill on both widths.

From here regenerate both Stages 371 and 372 and print their tables.

```sh
source ../stage34/env.sh
python bench371.py
python report.py
```
