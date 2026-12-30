# Stage 338 — Timing transfer across placements

Repeat Stage 334 base and Stage 336 cross and onehot using Stage 332 pressure IDs 40, 43 and 47 with new nextpnr seeds 4–6. The same compiler, board target and selector protocol are used. Compare the median within each pressure ID.

Cross leads frequency in all three comparisons at two to four extra cells. Onehot saves 20–21 cells against base while improving estimated frequency. Three routes per design are a small placement sample.

Stage 292 Icarus checks cover 2048 beats and 403 queries per design. Median estimated MHz over three HX8K CT256 routes. Latency uses cycles divided by frequency. Peak rate uses an initiation interval of the latency in clocks. These are internal synchronous timing estimates with unconstrained IO. No board measurement, upstream normalization or end-to-end inference timing.

Mode | Cells | Cycles | MHz | ns | Million transactions/s
--- | --- | --- | --- | --- | ---
40_base | 310 | 5 | 109.43 | 45.69 | 21.89
40_cross | 312 | 5 | 142.71 | 35.03 | 28.54
40_onehot | 289 | 5 | 133.76 | 37.38 | 26.75
43_base | 309 | 5 | 110.79 | 45.13 | 22.16
43_cross | 313 | 5 | 147.89 | 33.81 | 29.58
43_onehot | 289 | 5 | 133.76 | 37.38 | 26.75
47_base | 314 | 5 | 109.43 | 45.69 | 21.89
47_cross | 316 | 5 | 135.28 | 36.96 | 27.06
47_onehot | 294 | 5 | 133.76 | 37.38 | 26.75

Use Stage 200 tools and run here.

```bash
source ../stage34/env.sh
for m in 40_base 40_cross 40_onehot 43_base 43_cross 43_onehot 47_base 47_cross 47_onehot
do
    python transfer338.py "$m"
done
python transfer338.py
python ../stage334/report.py 338
```
