# Stage 447 — Exhaustive within-group term ordering

Run `python order447.py` with Stage 445 setup. For each head and group try all 24 orders shared by its 16 codes. Minimize dense weight transitions alone or the sum over operands, products and accumulators using 64 positions of Stage 352 block 4. Exclude the first beat of each 16-beat group from fitting and break ties lexicographically. Freeze orders.csv before scoring Stage 445 traces including boundaries. Model held registers by carrying forward the last active value per lane.

| Order | Dense transitions | Either-zero transitions |
|---|---:|---:|
| Original |11364656|10931470|
| Weight |11187160|10786250|
| Joint |10950977|10565733|

Weight-only ordering increases accumulator activity from 3,305,483 to 3,322,843. Joint ordering lowers it to 3,144,763. This search optimizes each group independently and excludes feeder cost.
