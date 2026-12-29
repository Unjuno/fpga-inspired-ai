# Stage 117 — Precision versus bank capacity

Run `source ../stage34/env.sh && python precision.py` here. Rebuild Stage 116
trained heads and keep each head's six-bit refit layout fixed across
precisions. Depth zero means global selection. Conflicts count positions
with more reference rows in one bank than available slots. Missing counts
positions lacking at least one required row before FP32 refinement.
Errors compare the final unordered set with dense FP32. Pool three heads
on the same texts (263,520 head-position pairs).

| Bits | Global missing / errors | Depth 1 | Depth 2 | Depth 3 |
|---|---:|---:|---:|---:|
|6|1009 / 1010|1085 / 1086|1009 / 1010|1009 / 1010|
|8|18 / 20|73 / 75|18 / 20|18 / 20|
|32|0 / 1|46 / 46|0 / 1|0 / 0|

Depth one has 46 unavoidable conflicts. Depths two and three have none.
Even global FP32 screening followed by a gathered batched dot product
changed one set despite retaining every required row. The data do not
distinguish rounding from tie handling. No hardware speed estimate.
