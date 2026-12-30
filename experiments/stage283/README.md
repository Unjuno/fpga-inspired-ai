# 283 — Multiple full-scan anchors

Store one, two or four Stage 281 anchors in FIFO order. Each holds the
384 projections, 32 candidate IDs and four cutoffs. Compute each valid
anchor's upper bound on eligible scores outside its 32 IDs. Best visits
the smallest final bound (lower physical slot breaks ties). Retry visits
others in ascending order after a failure. Insert only on a full scan.
Use Stage 282 full3 masking after building unmasked anchor metadata.
All accepted scores and IDs are checked against the eligible dense winner.

|History|Recent skip|Best2 skip|Best4 skip|Best4 savings|Retry4 savings|
|---|---:|---:|---:|---:|---:|
|Reference|35.98%|45.28%|53.69%|47.42%|37.03%|
|Greedy|38.13%|78.68%|84.71%|81.26%|79.27%|
|Full3|13.91%|28.74%|37.17%|30.08%|15.05%|

**No retry rescued a query.** Let M be the current best eligible score
and U the smallest final upper bound. If any anchor certifies a winner,
M must exceed that anchor's bound, hence M > U. Every eligible winner
must then occur in the minimum-bound shortlist, which passes its final
strict check. This argument requires comparing all final bounds and
using the exact best eligible score within a tested shortlist.

Savings count scoring only. Computing all bounds can be expensive.
See Stage 286 for serialized overhead. Each history uses the same
61,728 positions as Stage 281.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python anchors.py "$s"; done
python anchors.py
python summary.py
```
