# Stage 296 — Cost of fixed input order

Unprefixed designs assume the Stage 295 byte order is available at no cost. Fixed variants undo the permutation on the threshold vector so bytes arrive in original order. These give identical Hamming distances. Sorted8 saves 29 cells only with upstream reordering. Sorted4 retains a 14-cell saving in original order.

Stage 292 Icarus checks cover the signed byte sweep and random inputs, 2048 beats and 403 queries. Four beats plus one result cycle. Cells and median estimated MHz across three HX8K CT256 routes exclude normalization, byte gathering and upstream permutations. No board timing. Use the Stage 200 tools.

Mode | Cells | Median MHz
--- | --- | ---
identity | 378 | 106.26
ordered | 376 | 110.53
native8 | 351 | 110.4
within8 | 354 | 109.02
sorted8 | 349 | 108.19
sorted4 | 343 | 108.19
sorted2 | 359 | 110.79
sorted1 | 345 | 108.11
fixed_ordered | 378 | 106.26
fixed_within8 | 371 | 110.79
fixed_sorted8 | 378 | 103.55
fixed_sorted4 | 364 | 109.67
fixed_sorted2 | 372 | 110.11

Run here with Bash.

```bash
source ../stage34/env.sh
for m in identity ordered native8 within8 sorted8 sorted4 sorted2 sorted1 fixed_ordered fixed_within8 fixed_sorted8 fixed_sorted4 fixed_sorted2
do
    python lanes.py "$m"
done
python lanes.py
python ../stage293/summary.py 296
```
