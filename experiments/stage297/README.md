# Stage 297 — LUT4 threshold factoring

All variants preserve exact Stage 291 medians. Mux4 is the Stage 294 exact baseline. Mux2 drops unused beat address bits. Constant evaluates four comparisons then selects. Serial biases the byte by flipping its sign bit and folds from low to high, starting with equality true. Each LUT4 sees two beat bits, one data bit and the lower comparison. Pairs combines greater and equal tables on two-bit chunks. Both chains are combinational.

Serial saves 18 cells. Replicating comparisons costs 174 extra cells.

Stage 292 Icarus checks cover the signed byte sweep and random inputs, 2048 beats and 403 queries. Four beats plus one result cycle. Cells and median estimated MHz across three HX8K CT256 routes exclude normalization, byte gathering and upstream permutations. No board timing. Use the Stage 200 tools.

Mode | Cells | Median MHz
--- | --- | ---
mux4 | 378 | 106.26
mux2 | 366 | 107.05
constant | 552 | 110.79
serial | 360 | 110.79
pairs | 363 | 108.77

Run here with Bash.

```bash
source ../stage34/env.sh
for m in mux4 mux2 constant serial pairs
do
    python factor.py "$m"
done
python factor.py
python ../stage293/summary.py 297
```
