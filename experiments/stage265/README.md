# 265 — Conservative anchor compression

Keep the Stage 264 independent certificate and exact K+1 cutoff.
Store arithmetic right-shifted anchor entries. Restore with a left
shift so each stored reference rounds toward negative infinity, even
for negative values. Subtracting this lower bound can only increase
the upper bound on omitted scores for a fixed anchor. Later anchors
can differ as rejected certificates trigger fresh scans.

|Stored bits|K=4 skips|K=16 skips|
|---|---:|---:|
|16|18.88%|30.28%|
|14|18.73%|30.16%|
|12|18.13%|29.69%|
|10|15.68%|27.37%|
|8|11.81%|13.95%|

Every accepted winner was checked against dense integer scoring.
Dropping four bits loses under one percentage point of skips for both
K values. Dropping eight loses 16.33 points at K=16.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python precision.py "$s"; done
python precision.py
python ../stage264/summary.py
```
