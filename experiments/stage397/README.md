# Stage 397 — Calibrating a four-entry dispatch table

Run here using the Stage 393 AVX-512 environment. This regenerates Stages
397 and 398. A new timing run can select different actions. Regenerate
Stages 399 and 400 afterwards to update derived results.

```sh
source ../stage34/env.sh
python control397.py
```

Use the first three Stage 352 blocks, head 116 and all six Stage 393
profiles. Warm each action with hidden capture, then rotate five orders.
Stage 393 now supports four independent buffer owners. Bulk uses one
thread with width 16 prefill and one 64-request decode. q2 and q4 share
a FIFO of 8-request groups. s2 and s4 stripe 16-request groups by index.
The suffix gives the worker count including the caller. Each worker uses
one Torch thread. The shared host allowed four CPU equivalents.

Choose the smallest median paired elapsed ratio versus bulk per bucket.
Only the declared caps and presence of a stop ID enter the decision.
Apply the following rows from top to bottom.

| Condition | Bucket | Selected |
|---|---|---|
| Stop ID enabled | stop | s4 |
| Sum of 64 caps at most 512 | light | s2 |
| Maximum minus minimum at least 12 | wide | s2 |
| Remaining cases | heavy | s4 |

Pooling all 90 calibration groups selected s4. Neither queue action won
a bucket. All 450 timed ID comparisons matched bulk. Warmup incremental
hidden words also matched. Warmup mismatch counts repeat on timed rows.
This small grid couples group size to scheduling discipline.
