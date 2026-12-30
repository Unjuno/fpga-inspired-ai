# Stage 314 — Physical cost of placement finalists

Use Stage 297 pairs with original byte order. Stage 292 checks 2048 beats and 403 queries per mode in Icarus. All take five cycles. Report cells and median estimated MHz across three HX8K CT256 routes. This excludes normalization and gathering. No board measurements.

Policy | Cells | Median MHz
--- | --- | ---
random | 318 | 110.79
greedy | 317 | 110.79
anneal | 311 | 110.69
reheat | 313 | 108.19
lane | 310 | 110.79
floor3 | 309 | 102.97
floor4 | 319 | 108.10
start | 312 | 109.52

Anneal saves six cells versus greedy while giving up ten skips on Stage 313. Search optimized only calibration skips. Use Stage 200 tools.

```bash
source ../stage34/env.sh
for m in random greedy anneal reheat lane floor3 floor4 start
do
    python synth314.py "$m"
done
python synth314.py
python ../stage293/summary.py 314
```
