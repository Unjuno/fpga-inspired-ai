# Stage 357 — Batch fill versus queue delay

Run `python queue357.py` then `python report.py`. Replay 160 requests in Stage 355 order on one nonpreemptive server. The first arrives at zero, then exponential gaps use seeds 35700–35731. Each request needs 32 predictions. Service times are the recorded elapsed times for that exact contiguous group and selected tile. Fixed policies wait for 1, 2, 4 or 8 requests. Ready immediately launches the largest available power-of-two group aligned to its own size so the recorded timing exists. Every request finishes at its group's completion. No dropping, padding or overlap.

Greedy median across 32 trials of the within-trial nearest-rank p95 response time in ms

Requests/s | 1 | 2 | 4 | 8 | Ready
--- | --- | --- | --- | --- | ---
100 | 4.32 | 25.57 | 54.54 | 103.40 | 4.37
300 | 10.02 | 13.01 | 22.40 | 42.31 | 8.52
500 | 52.06 | 26.76 | 17.82 | 30.27 | 15.84
600 | 98.11 | 48.55 | 22.94 | 29.44 | 23.30

Fixed batches can spend most of their time filling at low arrivals. Ready leads at 300 and 500 here. These are finite-trace simulations with reused service samples and a fixed document order. They do not establish steady-state latency or service capacity.
