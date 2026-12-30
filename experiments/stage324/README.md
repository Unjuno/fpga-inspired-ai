# Stage 324 — Routed cost of multilevel finalists

Use Stage 297 pairwise LUT comparisons with original byte order. Groups guide offline allocation only. Stage 292 Icarus checks 2048 beats and 403 queries per mode, five cycles per query. Report cells and median estimated MHz over three HX8K CT256 routes. No board measurements or upstream gathering and normalization.

Policy | Cells | Median MHz
--- | --- | ---
shuffle | 316 | 110.79
adjacent | 317 | 108.19
similar | 316 | 108.19
distant | 316 | 110.79
hill | 316 | 107.46
lane | 310 | 110.79
floor3 | 309 | 102.97
floor4 | 319 | 108.10
start | 312 | 109.52

None of the multilevel finalists reduces the cell count against hill. Use Stage 200 tools.

```bash
source ../stage34/env.sh
for m in shuffle adjacent similar distant hill lane floor3 floor4 start
do
    python synth324.py "$m"
done
python synth324.py
python ../stage293/summary.py 324
```
