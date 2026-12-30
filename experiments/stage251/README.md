# 251 — Require repeated endpoints for long matches

Stage 250 greedy rollouts on 319 earlier and 324 newer prompts, three
heads each, 32 positions per suffix. Count matching prompt endpoints
(including overlaps) before reading successors. Select the longest
qualifying length above two. Always permit length two as fallback.
The threshold counts occurrences even when their successors differ.

|Depth / minimum|Earlier / 30624|Newer / 31104|Total prefix|Uses|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|32 / 1|4816|4421|2751|35296|12.78|
|32 / 2|5929|5381|2998|18504|19.29|
|32 / 3|5931|5354|2998|27703|19.30|
|32 / 4|5904|5371|2958|27864|19.33|
|32 / 8|5908|5334|2907|28011|19.32|
|3 / 2|5932|5386|2998|26386|19.33|
|6 / 2|5932|5401|2998|25526|19.31|
|8 / 3|5931|5354|2998|27421|19.30|

At depth 32 the two-hit gate recovers 2,073 position matches at a cost
of 6.51 more repeated four-grams per suffix. The best pooled result,
6 / 2, gains only 91 matches over depth two alone (Stage 250). The
snapshots have related sources and seeds reuse windows. This sweep
does not establish an optimal depth.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python quorum.py "$s"; done
python quorum.py
python summary.py  # after Stage 252
```
