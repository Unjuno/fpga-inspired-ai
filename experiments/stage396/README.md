# Stage 396 — Removing barriers between independent decoders

Run `source ../stage34/env.sh` then `python sync396.py` here. Use Stage 364
blocks 0–2, head 117, one, uniform, long and stop profiles. Dual waits for
both groups in each pair. Stripe assigns even groups to the caller and odd
groups to one worker, joining at the end. Queue lets either take the next
FIFO group. Each worker owns its buffers for the batch. Outputs are written
to original request indices. The first metric tracks completion of group
zero, even when a later group finishes earlier.

Trace each policy once before three timed rotations. All hidden comparisons
matched bulk bitwise. Counts repeat across timing rows. All 216 timed runs
matched IDs. Each ratio is a median of 36 pairs relative to dual.

| Width | Policy | Total | Faster total | First group |
|---|---|---:|---:|---:|
| 8 | Stripe | 0.952 | 30/36 | 1.009 |
| 8 | Queue | 0.908 | 34/36 | 1.044 |
| 16 | Stripe | 0.961 | 25/36 | 0.993 |
| 16 | Queue | 0.989 | 18/36 | 0.988 |

Queue improved total time most at width eight with a first-group penalty.
At width 16 it won only half the pairs. Both alternatives also reduce
executor submissions to one per batch, so timing cannot isolate the cost
of barriers. These shared CPU measurements do not test hardware queues.
