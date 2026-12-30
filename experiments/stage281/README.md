# 281 — Progressive certificates on generated suffixes

Reuse the 643 Stage 244 prompts and seeds 116–118. Begin at 64 tokens
with a full scan. For each of 31 subsequent predictions feed either the
previous reference or greedy winner. Apply the Stage 280 global plan
at ranks 3, 11, 19 and 32 with 60 cutoff bits. Verify accepted scores
and IDs against the full integer head at every step. Refresh only on
failure. Each arm covers 61,728 positions. Rank columns count the first
successful checkpoint. Failed excludes the mandatory initial scans.

|History|Rank 3|11|19|32|Failed|Full scans skipped|Scoring savings|
|---|---:|---:|---:|---:|---:|---:|---:|
|Reference|8303|6084|4025|3798|37589|35.98%|28.86%|
|Greedy|15441|3506|2325|2263|36264|38.13%|31.63%|

Greedy has 10,875
reference matches versus 17,711 with teacher forcing. These are different
prediction tasks. Rank-three successes account for much of the shift.
Savings follow Stage 279 (2,944 per full scan, eight per candidate and
five per check). The software computes all scores for verification.
This excludes feature extraction, anchor storage, projection loading
and bound generation.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python greedy.py "$s"; done
python greedy.py
python summary.py
```
