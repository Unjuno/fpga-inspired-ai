# Stage 336 — Age-free comparisons and speculative selection

Use six-bit distances for Stage 334 pressure 40. Within each pair select the older entry only on strict improvement. Sentinel masks absent entries with 63. Late uses occupancy gates on the older candidate and the final pair selection. Split selects the whole result with one conditional expression. Cross predicts the winning pair in parallel with the two local minima. A valid entry on the right must strictly beat both left entries. Occupancy is a nonempty prefix on queries. Onehot combines selection flags before masking and ORing the distances.

Cross reduces estimated latency from the original 45.13 ns to 33.53 ns at two extra cells. Onehot saves 21 cells and reaches 37.38 ns. See Stage 339 for the rank proof.

Stage 292 Icarus checks cover 2048 beats and 403 queries per design. Median estimated MHz over three HX8K CT256 routes. Latency uses cycles divided by frequency. Peak rate uses an initiation interval of the latency in clocks. These are internal synchronous timing estimates with unconstrained IO. No board measurement, upstream normalization or end-to-end inference timing.

Mode | Cells | Cycles | MHz | ns | Million transactions/s
--- | --- | --- | --- | --- | ---
sentinel | 301 | 5 | 133.26 | 37.52 | 26.65
late | 290 | 5 | 130.94 | 38.19 | 26.19
split | 290 | 5 | 130.94 | 38.19 | 26.19
cross | 312 | 5 | 149.12 | 33.53 | 29.82
onehot | 289 | 5 | 133.76 | 37.38 | 26.75

Use Stage 200 tools and run here.

```bash
source ../stage34/env.sh
for m in sentinel late split cross onehot
do
    python tree336.py "$m"
done
python tree336.py
python ../stage334/report.py 336
```
