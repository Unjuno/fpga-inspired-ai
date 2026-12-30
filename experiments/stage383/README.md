# Stage 383 — Full pipeline crossover on a second prompt set

Run in this directory using the Stage 381 environment.

```sh
source ../stage34/env.sh
python pipeline383.py
python ../stage382/report.py
```

Use seeds 117 and 118 on the first three 64-request blocks of Stage 364
prompts. Compare unconstrained dense refill, indexed paging and position
SIMD paging. Both paged paths use lane rotation, eight-slot pages and a
128-slot budget. Repeat six rotations after warmup. All 432 outputs matched
the dense reference. Paged tick counts matched Stage 374 replay.

Each cell gives the median elapsed time ratio across 36 matched pairs.
Full includes CPU prefill, buffer creation, conversion, decode and wrapper
checks. It excludes model setup, input loading and cross-variant comparison.
The wrappers differ in validation work. All paths materialize dense prefill
first, so peak process memory savings cannot be inferred.

| Generation | SIMD decode / dense | Indexed full / dense | SIMD full / dense | SIMD full / indexed | SIMD full wins vs dense |
|---|---:|---:|---:|---:|---:|
| 4 | 0.851 | 1.022 | 1.013 | 0.983 | 12/36 |
| 16 | 0.838 | 1.062 | 0.954 | 0.888 | 30/36 |
| 32 | 1.066 | 1.238 | 1.052 | 0.853 | 2/36 |
| 32 with stop ID 32 | 0.890 | 1.059 | 1.023 | 0.968 | 9/36 |

Only fixed length 16 improved median full time over unlimited dense.
Short generations leave little decode time to amortize conversion. At
length 32 the eight live lanes can collectively demand 256 slots, twice
the test budget. Increasing capacity is a separate experiment. These are
shared CPU results with repeated prompts and no FPGA timing claims.
