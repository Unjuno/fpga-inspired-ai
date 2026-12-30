# 271 — Place competing IDs in separate banks

For each head fit a static balanced placement using the 30,305 earlier
positions only. Count co-occurrences among the top 16 dense IDs. Visit
IDs by descending exposure count, then ID. Greedily minimize summed
edge weight to residents, breaking ties by occupancy then bank number.
Weighted edges contribute 17 minus the worse one-based rank. Stripe
deals the exposure order round-robin. Random uses NumPy seed 271.
Keep one winner per bank and freeze the map for both snapshots.

|32 banks|Earlier skips|Newer skips|Newer word savings|
|---|---:|---:|---:|
|Low (269)|30.54%|27.22%|18.62%|
|Random|23.19%|19.97%|11.37%|
|Stripe|31.28%|28.21%|19.60%|
|Graph|34.59%|31.78%|23.17%|
|Weighted|34.57%|31.76%|23.16%|
|Global top 32 (269)|38.95%|36.29%|27.68%|

Graph placement recovers 4.56 percentage points over low on newer
text. Rank weighting gives no further gain here. Earlier scores include
calibration inputs. Both snapshots share code patterns.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python coloring.py "$s"; done
python coloring.py
python ../stage269/summary.py 271
python transfer.py  # after Stage 273
```
