# Stage 73 — place correlated overflow events in the same replay tile

Run `source ../stage34/env.sh && python cluster.py` in Stage 72's environment.
Use its first two training batches to fit a fixed output permutation per
layer, width and precision. Frequency places busy lanes first. Overlap
starts each tile with the busiest remaining lane, then maximizes flagged
tokens already covered by that tile. Break ties by frequency and then
lowest index. Compare native order and three random permutations.
Check invertibility and coverage of every flagged output.

| Bits | Lanes | Native replayed | Frequency | Overlap |
|---:|---:|---:|---:|---:|
|14|8|8759544|6699632|5637024|
|15|4|1441772|789640|670272|
|15|8|2309080|1005104|903952|
|15|16|3558816|1304640|1324560|
|15|32|4484544|1932064|1932064|
|16|8|67064|20592|20592|

Totals across three evaluation domains, excluding calibration. At 15 bits
and eight lanes overlap reduces replay by 60.9% versus native, but loses
to frequency at 16 lanes. At 16 bits both fitted methods have identical
aggregate counts for all widths. These are simulated masks. Output routing
to restore residual-stream order, storage and timing costs are excluded.
