# Stage 334 — Critical paths in nearest-tag arbitration

Use Stage 332 pressure 40 and Stage 297 pairs. The original critical path runs from an accumulated distance to the age output through a two-level minimum tree. Base reproduces Stage 332. Narrow reduces the accumulator from seven to six bits because a 32-bit tag has distance at most 32. Parallel computes all six pairwise comparisons with sentinel 63 for empty slots. Valid uses occupancy directly. Compact changes the final one-hot distance selection to multiplexers.

Valid improves latency at a cost of 53 extra cells. Narrow saves 11 cells. The raw table records critical register endpoints, total delay and routing contribution in ns from the synchronous path report.

Stage 292 Icarus checks cover 2048 beats and 403 queries per design. Median estimated MHz over three HX8K CT256 routes. Latency uses cycles divided by frequency. Peak rate uses an initiation interval of the latency in clocks. These are internal synchronous timing estimates with unconstrained IO. No board measurement, upstream normalization or end-to-end inference timing.

Mode | Cells | Cycles | MHz | ns | Million transactions/s
--- | --- | --- | --- | --- | ---
base | 310 | 5 | 110.79 | 45.13 | 22.16
narrow | 299 | 5 | 115.82 | 43.17 | 23.16
parallel | 359 | 5 | 115.49 | 43.3 | 23.1
valid | 363 | 5 | 128.24 | 38.99 | 25.65
compact | 357 | 5 | 123.69 | 40.43 | 24.74

Use Stage 200 tools and run here.

```bash
source ../stage34/env.sh
for m in base narrow parallel valid compact
do
    python rank334.py "$m"
done
python rank334.py
python ../stage334/report.py 334
```
