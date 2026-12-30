# Stage 363 — One versus two logical CPUs

Pin only the two temporary worker threads using Linux affinity. Keep the producer on one allowed logical CPU and assign the consumer either the same CPU or the next allowed CPU, rotating across the five available IDs. The caller submits work without affinity restrictions. IDs are guest logical CPUs. Physical topology and exclusive capacity are unknown.

Use Stage 362 native greedy feedback, 16 four-stream groups and 12 rotated repetitions. Warm both workers for two groups before each trial. Compare with serial handoff at the same affinity in the same repetition. First completion is a whole group. Stage CPU time excludes submission and waits outside stage bodies.

Worker CPUs | Path | Paired speedup | Wins vs serial | Median wall ms | First ms | Stage CPU ms
--- | --- | --- | --- | --- | --- | ---
1 | Serial | 1 | — | 108.26 | 6.76 | 104.51
1 | Pingpong | 1.002 | 7/12 | 107.70 | 7.14 | 105.39
1 | Dual | 1.042 | 9/12 | 103.20 | 13.57 | 102.26
2 | Serial | 1 | — | 107.94 | 6.65 | 103.73
2 | Pingpong | 1.466 | 12/12 | 84.72 | 8.47 | 120.40
2 | Dual | 1.538 | 10/12 | 78.46 | 8.88 | 131.65

The paired ratio is the median of individual speedups. Wall-time columns are marginal medians. Double buffering gains little on one logical CPU. On two it finishes the backlog sooner while spending more CPU time and delaying first completion.

```bash
source ../stage34/env.sh
python affinity363.py
python report.py
```
