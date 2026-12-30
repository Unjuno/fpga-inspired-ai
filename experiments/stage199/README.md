# Stage 199 — Order residual terms by their possible score range

Run `source ../stage34/env.sh && python ordering.py && python report_order.py`.
Take the first 64 positions from each of 24 Stage 124 documents, negate
the same vectors for stress testing, and include an all-zero full tie.
For each input multiply the absolute projected value by the difference
between the largest and smallest coefficient in each column. Evaluate
the 12 columns by decreasing range (wide), increasing range (narrow)
or in stored order. Use Stage 198 integer screening with the best
unchanged ID as incumbent. A bank ID can win before correction on
arbitrary inputs, so using the overall uncorrected winner could be unsafe.

| Input | Check interval | Stored MACs | Wide MACs | Narrow MACs |
|---|---:|---:|---:|---:|
|Text|1|37.58%|25.33%|82.74%|
|Text|3|46.37%|34.12%|90.46%|
|Negated|1|63.88%|52.39%|90.67%|
|Negated|3|70.11%|58.18%|93.07%|
|Full tie|1 or 3|100%|100%|100%|

Percentages pool both bank designs and three seeds relative to the
5,208 residual output MACs per position. Every maximum and winning ID
matched exhaustive integer scoring. The tie deliberately defeats strict
pruning. Ordering is simulated. Sorting, permuting accesses and testing
bounds may outweigh skipped operations, especially on stress inputs.
