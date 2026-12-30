# Stage 337 — Overlapped tag transactions

Accept a new four-beat transaction while the previous result retires. At accumulator reset, keep the first population count of a simultaneous new query, using delayed valid for the registered input variants. This changes the datapath relative to Stages 334–336. Narrow, cross and onehot use five cycles. Rank registers the pair results. Rank_diff and rank_pop add a register before or after population count.

Icarus checks done every cycle and the distance and age on 720 queries among 1024 transactions. The first 512 transactions are contiguous. The rest have zero to two idle cycles before each beat. Seed 337 mixes extreme and random bytes with fresh FIFO starts every 64 transactions. The first run of cross and onehot accidentally selected narrow logic. Both were rerun with explicit tree selection and only corrected measurements are included.

Rank_pop has the highest modeled sustained rate. Cross has the shortest latency. The four-cycle initiation interval assumes independent ready inputs. A dependent decoder may have to wait for the preceding decision.

Median estimated MHz over three HX8K CT256 routes. Latency uses cycles divided by frequency. Peak rate uses an initiation interval of four clocks. These are internal synchronous timing estimates with unconstrained IO. No board measurement, upstream normalization or end-to-end inference timing.

Mode | Cells | Cycles | MHz | ns | Million transactions/s
--- | --- | --- | --- | --- | ---
narrow | 316 | 5 | 117.34 | 42.61 | 29.34
rank | 322 | 6 | 137.23 | 43.72 | 34.31
rank_diff | 323 | 7 | 154.94 | 45.18 | 38.74
rank_pop | 327 | 7 | 163.27 | 42.88 | 40.82
cross | 330 | 5 | 137.23 | 36.44 | 34.31
onehot | 306 | 5 | 125.42 | 39.87 | 31.36

Use Stage 200 tools and run here.

```bash
source ../stage34/env.sh
for m in narrow rank rank_diff rank_pop cross onehot
do
    python stream337.py "$m"
done
python stream337.py
python ../stage334/report.py 337
```
