# Stage 308 — Routed cost of search winners

Use Stage 297 pairwise LUT factoring and fixed original byte order for the Stage 307 policies. Stage 292 Icarus checks cover 2048 beats and 403 queries per policy, with a signed byte sweep and random vectors. Five cycles per query. Report cells and median estimated MHz over three HX8K CT256 routes. No board measurements, normalization or upstream gathering.

Policy | Cells | Median MHz
--- | --- | ---
start | 312 | 109.52
swap | 313 | 110.79
lane | 310 | 110.79
random | 315 | 110.79
reference | 314 | 110.79
greedy | 315 | 110.79
full3 | 313 | 110.79
floor3 | 309 | 102.97
floor4 | 319 | 108.10
blind | 316 | 110.79

Lane costs one extra cell over floor3 and saves nine compared with floor4. Search optimized skip counts only. Random and greedy instantiate the same mask.

Run here with Stage 200 tools.

```bash
source ../stage34/env.sh
for m in start swap lane random reference greedy full3 floor3 floor4 blind
do
    python synth308.py "$m"
done
python synth308.py
python ../stage293/summary.py 308
```
