# Stage 321 — Multilevel precision placement

Start with the same twelve balanced masks as Stage 316. Restrict initial grouping to channels with the same starting width. At each level exchange one promoted and one unpromoted group. Evaluate four distinct random pairs per round and take the first best if it matches or improves the current calibration score. Use eight rounds each of quartets, pairs and singletons. Each split preserves the current assignment. Hill uses only singleton exchanges and reproduces all 1164 Stage 316 hill records.

To define similarity, mark each position where moving a channel from floor2 to floor4 changes its threshold bit. Compare these binary vectors by Hamming distance over the 6144 Stage 306 calibration positions. Greedily match disjoint pairs in ascending distance for similar and descending for distant. Repeat on pairs using sums of cross-cluster distances. Ties follow tuple order. Adjacent pairs consecutive indices in each starting width class. Shuffle first permutes those indices with a separate generator seeded 32100 plus start ID. groups.csv stores the two levels as bit masks. The width column counts group members.

Method | Mean best skips | Best
--- | --- | ---
hill | 3514.67 | 3519
shuffle | 3514.00 | 3518
adjacent | 3514.17 | 3518
similar | 3514.33 | 3517
distant | 3515.92 | 3519

Distant leads by just 1.25 skips on average over hill. These are calibration values. Proposal counts include repeated evaluations across rounds and exclude grouping work.

```bash
source ../stage34/env.sh
python coarsen321.py
```
