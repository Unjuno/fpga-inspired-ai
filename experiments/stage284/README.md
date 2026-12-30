# 284 — Select one anchor by signature

Keep four FIFO entries as in Stage 283. Select one before reading the
projection table, then compute only its bound. Last uses the newest
entry. Token prefers a matching last input ID. Suffix maximizes the
matching suffix length up to three IDs. Sign minimizes Hamming distance
between 96 final hidden-state signs (zero is nonnegative). Byte minimizes
L1 distance on the 96 Stage 262 quantized bytes. Break ties by most
recent full scan. Every skip still requires the exact Stage 281 test.

|Policy|Reference skips|Greedy skips|Full3 skips|
|---|---:|---:|---:|
|Last|35.98%|38.13%|13.91%|
|Token|41.16%|79.78%|28.11%|
|Suffix|41.35%|80.42%|28.18%|
|Sign|52.85%|84.11%|36.90%|
|Byte|53.34%|84.61%|37.13%|
|Best4 (283)|53.69%|84.71%|37.17%|

Byte trails Best4 by 62 greedy skips in 61,728 positions while
evaluating one bound per attempt. Policies can refresh at different
positions. The small greedy gap is an aggregate observation.
See Stage 285 for the selectors and Stage 286 for overhead.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python tags.py "$s"; done
python tags.py
python ../stage283/summary.py 284
```
