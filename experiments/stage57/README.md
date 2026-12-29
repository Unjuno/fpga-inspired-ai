# Stage 57 — explicitly narrowed products and intermediate sums

Run `source ../stage34/env.sh && python sized.py` in the Stage 56 environment.
Reuse all 24 weight vectors and orderings from its CSV. Assign each product
and pairwise sum the smallest signed width covering its exact interval,
keeping a signed 16-bit output. Same Yosys and ABC flow and mapped
simulation as Stage 56 (1027 vectors per circuit).

| Order | Fixed LUTs | Sized LUTs | Sized mean depth | Sized worst depth |
|---|---:|---:|---:|---:|
|Original|4509|4179|13.83|16|
|Magnitude|4507|4109|14.17|16|

22 of 24 designs use fewer generic 4-LUTs after explicit sizing.
Magnitude order with sizing uses 8.9% fewer LUTs than fixed original.
Ordering alone is much weaker. Worst depth increases from 14 to 16.
Only two rows per matrix and a 16-term prefix. No exhaustive equivalence,
device mapping, placement, routing or measured clock rate.
