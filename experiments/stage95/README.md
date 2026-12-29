# Stage 95 — zero weights versus skippable value groups

Run `source ../stage34/env.sh && python sparsity.py` under Stage 93
conditions. Count nearest-rounded integer weights after the maximum
and all scores are available. Baseline counts contiguous lane groups
intersecting each causal prefix. Grouped skips fully zero groups.
Compact assumes ideal repacking of nonzeros per query and head.
Shared groups are skipped only when both query heads sharing one value
head have no work for that group. Use the corresponding paired baseline.

| Fraction bits | Zero weights | Grouped skip | Ideal compact skip | Shared skip |
|---:|---:|---:|---:|---:|
|6|49.70%|20.60%|45.89%|10.52%|
|8|35.52%|11.84%|32.91%|5.31%|
|10|26.29%|6.65%|24.40%|2.73%|
|12|19.94%|3.87%|18.52%|1.38%|

Eight lanes, ratios of sums across three domains and all layers.
At ten fractional bits, increasing group size from 4 to 32 reduces
shared skip from 5.31% to 0.45%. These are trace counts, excluding
metadata, compaction and scheduling logic. No reduction in query-key
score computation or measured wall time is claimed.
