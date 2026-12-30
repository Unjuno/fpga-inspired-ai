# Stage 319 — Routed pass winners

Apply Stage 297 pairwise LUT comparison in original byte order to Stage 318 policies. Icarus checks 2048 beats and 403 queries per mode with Stage 292 vectors. Each query takes five cycles. Cells and median estimated MHz use three HX8K CT256 routes per policy. Upstream gathering and normalization are excluded. No board measurements.

Policy | Cells | Median MHz
--- | --- | ---
walk | 315 | 110.79
lock | 316 | 108.19
rollback | 316 | 104.54
both | 316 | 110.79
hill | 316 | 107.46
lane | 310 | 110.79
floor3 | 309 | 102.97
floor4 | 319 | 108.10
start | 312 | 109.52

The five new masks span only one cell. Hill saves three cells against floor4 and costs six more than lane. Use the Stage 200 tools.

```bash
source ../stage34/env.sh
for m in walk lock rollback both hill lane floor3 floor4 start
do
    python synth319.py "$m"
done
python synth319.py
python ../stage293/summary.py 319
```
