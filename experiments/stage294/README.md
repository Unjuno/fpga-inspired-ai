# Stage 294 — Narrow signed comparators

Stage 293 boundaries allow explicit removal of low input bits from each comparison. Zero uses only the sign bit. Floor4 saves 33 cells over exact. Near2 saves 73 while giving up 0.68 percentage points of reference reuse on the newer split.

Stage 292 Icarus checks cover the signed byte sweep and random inputs, 2048 beats and 403 queries. Four beats plus one result cycle. Cells and median estimated MHz across three HX8K CT256 routes exclude normalization, byte gathering and upstream permutations. No board timing. Use the Stage 200 tools.

Mode | Cells | Median MHz
--- | --- | ---
zero | 291 | 106.81
exact | 378 | 106.26
floor2 | 303 | 108.19
floor3 | 334 | 107.54
floor4 | 345 | 104.01
floor5 | 354 | 110.79
near2 | 305 | 110.11
near3 | 335 | 108.77
near4 | 346 | 108.19
near5 | 347 | 103.34

Run here with Bash.

```bash
source ../stage34/env.sh
for m in zero exact floor2 floor3 floor4 floor5 near2 near3 near4 near5
do
    python narrow.py "$m"
done
python narrow.py
python ../stage293/summary.py 294
```
