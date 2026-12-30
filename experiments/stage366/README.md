# Stage 366 — Descriptor credits and upstream wait

Run `python credit366.py` and `python report.py`. Reconstruct admission times from the Stage 365 trace. A descriptor is released at dispatch. With C slots, request i enters at the later of its original arrival and dispatch of i−C, using zero before the first request. Preserve order and original timestamps with zero refill delay. All capacities cover the maximum launch width. This accounting experiment fixes the recorded dispatch decisions. It does not measure a new runtime or simulate transport overhead.

Ready8 backlog, median across five trials

Slots | Delayed requests | External p95 ms | Internal p95 ms | Total p95 ms
--- | --- | --- | --- | ---
8 | 59 | 43.13 | 27.56 | 65.53
16 | 51 | 35.76 | 35.42 | 65.53
32 | 35 | 20.72 | 50.69 | 65.53
64 | 3 | 0.00 | 65.53 | 65.53

Internal p95 alone hides upstream queueing. Percentiles do not add even though the per-request times do. Peak excess is the original peak descriptor demand above capacity. No requests are discarded.
