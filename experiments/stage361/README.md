# Stage 361 — Pipeline transfer across feedback modes

Repeat Stage 359 with four streams per group and 16 groups, alternating two blocks covering Stage 352 windows 320 through 447. These inputs are disjoint from the Stage 359 sweep. All paths use eight repetitions and identical inputs within each repetition.

Median paired speedup against direct

Mode | Serial | Pingpong | Dual
--- | --- | --- | ---
Teacher forcing | 1.283 | 1.312 | 1.260
Greedy | 1.274 | 1.340 | 1.277
Generated trigram blocking | 0.862 | 1.057 | 1.057

Even serial handoff varies substantially against the caller. Worker placement and shared-host load can affect these measurements. See Stage 363 for pinned workers. Equal outputs were checked for every group.

```bash
source ../stage34/env.sh
python modes361.py
python ../stage359/report.py 361
```
