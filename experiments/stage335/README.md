# Stage 335 — Register cuts and query latency

Start from Stage 334 narrow. Rank registers both pair winners before the final comparison. Diff registers XOR values before population count. Pop registers population counts before accumulation. Combined variants add both cuts. The testbench checks for early and missing done pulses.

Rank moves the critical path into the tag-to-accumulator logic. Rank_diff reaches the highest median MHz but rank alone has the lowest single-query latency among these cuts. Adding diff or pop alone increases latency.

Stage 292 Icarus checks cover 2048 beats and 403 queries per design. Median estimated MHz over three HX8K CT256 routes. Latency uses cycles divided by frequency. Peak rate uses an initiation interval of the latency in clocks. These are internal synchronous timing estimates with unconstrained IO. No board measurement, upstream normalization or end-to-end inference timing.

Mode | Cells | Cycles | MHz | ns | Million transactions/s
--- | --- | --- | --- | --- | ---
rank | 305 | 6 | 150.69 | 39.82 | 25.12
diff | 301 | 6 | 121.02 | 49.58 | 20.17
pop | 305 | 6 | 119.5 | 50.21 | 19.92
rank_diff | 307 | 7 | 167.39 | 41.82 | 23.91
rank_pop | 311 | 7 | 163.27 | 42.88 | 23.32

Use Stage 200 tools and run here.

```bash
source ../stage34/env.sh
for m in rank diff pop rank_diff rank_pop
do
    python pipeline335.py "$m"
done
python pipeline335.py
python ../stage334/report.py 335
```
