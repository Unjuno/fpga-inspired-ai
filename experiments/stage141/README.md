# Stage 141 — Select wiring from isolated mapping feedback

Run `python feedback.py` with Stage 137 tools and Stage 140 raw.csv.
For each output select the permutation with fewest mapped LUTs, then
fewest carries, then lowest Stage 139 objective, preserving CSV order
on remaining ties. Use the same 277-vector RTL test and three HX8K
seeds as Stage 137. The 8-row choice uses seven optimized partitions
and one compact row. The 16-row choice uses twelve and four.

| Rows | Original LC / median MHz | Selected LC / median MHz |
|---|---:|---:|
|8|1113 / 158.4|1060 / 160.9|
|16|2051 / 153.1|1961 / 156.1|

Eight rows use one more cell than Stage 139's uniform min-functions
strategy (1059), despite locally selecting the least LUTs. At sixteen
rows, the selected design saves 90 cells vs original. Its three timing
estimates span 147.0–162.3 MHz, so the median difference alone is weak
evidence of a frequency improvement. No board performance measured.
