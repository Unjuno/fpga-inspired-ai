# 270 — Trade bank count for local depth

For K total candidates keep W winners in each of K/W low-bit banks.
The largest local rank W+1 score supplies the Stage 269 exclusion
cutoff. This uses one cutoff and the same exact acceptance test.

|W|K=16 skips|K=32 skips|K=64 skips|K=32 word savings|
|---|---:|---:|---:|---:|
|1|21.84%|28.87%|29.05%|20.26%|
|2|25.56%|33.64%|37.99%|25.04%|
|4|27.49%|35.05%|39.74%|26.44%|
|8|29.09%|36.11%|41.20%|27.51%|

More local winners improve acceptance at every tested capacity. At
K=32 the absent count rises from 36,630 to 36,833 between four and
eight ways even as more scans are skipped. Each policy refreshes at
different positions. Stage 275 measures hardware costs.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python local_depth.py "$s"; done
python local_depth.py
python ../stage269/summary.py 270
```
