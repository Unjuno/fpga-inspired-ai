# Stage 358 — Repeat the noisy two-stream control

Repeat Stage 356 with two streams and 12 repetitions per group, giving 72 pairs per tile per clock. Use separate sweeps for wall time and calling-thread CPU time. The latter excludes time descheduled and cannot represent user-visible latency. The process uses one Torch thread. All output IDs agree.

Median separate/shared decode time with first and third quartiles

Tile | Wall time | Thread CPU time
--- | --- | ---
16 | 1.221 [1.107, 2.032] | 1.170 [1.067, 1.302]
32 | 1.058 [0.582, 1.538] | 1.081 [1.017, 1.117]
48 | 1.101 [0.924, 1.215] | 1.081 [1.029, 1.124]
96 | 1.051 [0.962, 1.155] | 1.061 [1.013, 1.095]

The earlier 1.860× wall-time estimate at width 16 does not repeat. Thread CPU ratios are less variable here. Relative speedup against the same-width control is distinct from the absolute fastest tile.

```bash
source ../stage34/env.sh
python repeat358.py
python report.py
```
