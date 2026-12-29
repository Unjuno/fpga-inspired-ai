# Stage 139 — Partition the bit-plane inputs for cheaper tables

Run `python partition.py` with Stage 137 tools. Use independent static
wiring permutations per row. Compact moves zero coefficients to the end.
The lut strategy partitions the 16 indices into four groups of four
by dynamic programming. For each remaining set, place its lowest index
in a group with every possible triple and cache the minimum remaining
cost. Minimize the sum of distinct nonconstant, non-wire subset-sum
output functions within each table. Six signed bits cover four weights
in [-7,7]. The proxy ignores adders, packing and inter-table sharing.
See cost.csv for permutations. Rewire each input with its coefficient,
then test against the unpermuted dots on 277 vectors per circuit.

| Rows | Direct LC / MHz | Compact LC / MHz | Min functions LC / MHz |
|---|---:|---:|---:|
|4|628 / 165.2|624 / 165.2|608 / 165.2|
|8|1113 / 158.4|1092 / 161.6|1059 / 157.0|

Direct is Stage 137. MHz is median estimated frequency over three
seeds. At eight rows the cost search saves 54 cells (4.9%) vs direct.
These are fixed weights and transformations have no runtime switch.
