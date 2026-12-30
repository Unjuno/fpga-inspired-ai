# Stage 442 — Certifying a winner after skipping small inputs

Run `source ../stage34/env.sh` then `python certificate442.py` here.
Use the same Stage 364 states as Stage 441. For each omitted quantized
input, multiply by both extrema of its sixteen weights. Sum the smaller
and larger endpoints separately within each group. With positive group
multiplier m and integer accumulator residual d, the change in the rounded
table entry lies between floor(md/512) and ceil(md/512). This follows by
subtracting the two floor divisions with the same rounding offset 256.
Sum group bounds to obtain lower L and upper U for any token.

Rank by key 2048 × score − token ID. If the approximate best key exceeds
the second by more than 2048 × (U − L), accept it. The winner variant
replaces L with that token's actual residual, tightening the check. This
Python study reads the exact table for that residual. Stage 443 computes
only the relevant entries before deciding whether to fall back.

| Dropped magnitude | Approximate ID errors | Range accepts | Winner accepts |
|---|---:|---:|---:|
| ≤1 | 28 | 5839 | 6005 |
| ≤4 | 186 | 3990 | 4879 |

Each row covers 6,144 decisions. Both methods produced zero false accepts.
The bounds apply to the tested integer projection and unchanged vocabulary
scoring. They do not compare with an unquantized model.
