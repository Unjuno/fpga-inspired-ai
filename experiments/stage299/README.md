# Stage 299 — Factoring rounded thresholds

Combine Stage 297 factoring with two Stage 293 boundaries. Supply full bytes and let synthesis simplify trailing zero threshold bits. Compare with Stage 294 explicit slicing at 305 cells for near2 and 345 for floor4. All implementations of a given boundary have the same software policy.

Pairs reduces floor4 to 319 cells. Constant replication increases it to 401. All four near2 designs converge to 300 cells.
Stage 292 Icarus checks cover the signed byte sweep and random inputs, 2048 beats and 403 queries. Four beats plus one result cycle. Cells and median estimated MHz across three HX8K CT256 routes exclude normalization, byte gathering and upstream permutations. No board timing. Use the Stage 200 tools.

Mode | Cells | Median MHz
--- | --- | ---
near2_mux2 | 300 | 107.14
near2_serial | 300 | 109.43
near2_pairs | 300 | 110.79
near2_constant | 300 | 109.43
floor4_mux2 | 332 | 108.19
floor4_serial | 322 | 107.05
floor4_pairs | 319 | 108.1
floor4_constant | 401 | 108.19

Run here with Bash.

```bash
source ../stage34/env.sh
for m in near2_mux2 near2_serial near2_pairs near2_constant floor4_mux2 floor4_serial floor4_pairs floor4_constant
do
    python compose.py "$m"
done
python compose.py
python ../stage293/summary.py 299
```
