# 288 — Calibrate sign placement with a locality constraint

Fit one channel order per width and policy using 319 earlier reference
windows only. For hidden positions 67–94 (zero-based), compare the
current activation with its four preceding vectors. Center these four
distances within each query. The target is summed signed-byte L1
distance, rescaled to the norm of the full mean sign contrast. At
selection step j minimize the squared error between the sum of j
selected sign contrasts and j times the target. The Gram matrix and
target cross-products give each candidate's incremental cost.
Break ties by lower channel index.

Free can use any unselected channel. Local selects at most one per
contiguous group of 96/width channels. These are fixed tap sets at
inference. Adjacent reference vectors approximate the candidate pool.
Actual FIFO entries are previous full scans and can be much older.

|Selection|Reference skips|Greedy skips|Full3 skips|
|---|---:|---:|---:|
|Free 8|50.02%|81.30%|33.94%|
|Local 8|47.44%|81.70%|34.23%|
|Free 16|51.21%|81.71%|35.56%|
|Local 16|51.00%|81.64%|35.50%|
|Free 32|52.13%|83.48%|36.65%|
|Local 32|51.73%|83.93%|36.73%|

These rates include calibration windows. Relative to Stage 287 stride
8, free 8 improves reference skips by 2.46 percentage points but loses
1.83 on greedy and 1.83 on Full3. Stage 290 separates newer text.

```sh
source ../stage34/env.sh
python placement.py fit
for s in 116 117 118; do python placement.py "$s"; done
python placement.py
python ../stage283/summary.py 288
```
