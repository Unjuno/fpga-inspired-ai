# 276 — Combine placement and local depth

Keep 32 IDs in 32/W banks. Within each bank retain W candidates and
use Stage 270's largest rejected score as the cutoff. Low uses the low
ID bits. Stripe distributes IDs by top-16 exposure and graph uses the
Stage 271 balanced co-occurrence heuristic. Fit per head using only
the earlier snapshot, then freeze. Every accepted winner and tie order
matches dense integer scoring.

|W|Earlier low|Earlier graph|Newer low|Newer stripe|Newer graph|
|---|---:|---:|---:|---:|---:|
|1|30.54%|34.59%|27.22%|28.21%|31.78%|
|2|35.13%|34.15%|32.18%|30.45%|31.19%|
|4|36.47%|36.88%|33.65%|32.57%|34.03%|
|8|37.47%|36.99%|34.78%|33.31%|34.29%|

Entries are skipped full scans over 90,915 earlier and 92,340 newer
teacher-forced positions. Graph placement gains 4.56 percentage points
at W=1 on newer text but loses 0.99 at W=2. A pairwise conflict penalty
also penalizes pairs that can coexist once banks hold multiple IDs.
The datasets share repository conventions and windows repeat across
the three head seeds.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python combine.py "$s"; done
python combine.py
python summary.py
```
