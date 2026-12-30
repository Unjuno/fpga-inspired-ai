# Stage 354 — Tune stream and tile widths

Six groups per stream count start at multiples of 80 from zero through 400 in Stage 352. Rotate the six Stage 353 paths over six repetitions after warmup. One CPU thread, greedy feedback, head 116. Select by lowest median decode time within each stream count. Decode includes the first head call, 31 cached steps, feedback and Python dispatch. Prefill includes allocating zeroed KV banks. Model packing, compilation and input preparation are outside both timers.

Streams | Selected tile | Median decode ms | Predictions/s excluding prefill | Median paired speedup vs −1
--- | --- | --- | --- | ---
1 | 48 | 1.133 | 28240 | 1.060
2 | 32 | 1.972 | 32462 | 1.111
4 | 96 | 4.234 | 30232 | 1.162
8 | 32 | 7.570 | 33816 | 1.148

Group latency rises as more requests share weights. One stream cannot reuse across requests, so that result captures the SIMD implementation change. Stage 356 isolates the loop order. Run here using Stage 353 prerequisites.

```bash
source ../stage34/env.sh
python bench354.py
python report.py
```
