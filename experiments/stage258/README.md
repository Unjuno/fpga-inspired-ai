# 258 — Compare emitted IDs and scoring paths

Replay four Stage 257 arms and verify every stored window metric.
Compare the greedy outputs directly at each step. Count full scans
(miss or two counts of one), pair scans and singleton returns. Apply
Stage 238's 3,336 and 408 clocks per full and pair scan respectively.

|Depth / spacing|Full|Pair|Single|Projected scoring clocks|
|---|---:|---:|---:|---:|
|6 / 1|36202|11347|14179|125399448|
|6 / context|34596|13049|14083|120736248|
|32 / 1|43224|3153|15351|145481688|
|32 / context|35946|11199|14583|124485048|

Of 61,728 tokens per comparison, 1,934 and 8,110 change path at depths
6 and 32. No token changes on these inputs. This reduces projected
scoring clocks by 3.72% and 14.43% respectively. This excludes lookup
cost, features, transfer and integration. The neural head runs on every
step for diagnostics. Stage 261 tests the limits of the observed equality.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python audit.py "$s"; done
python audit.py
python summary.py
```
