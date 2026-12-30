# Stage 209 — Replay latency across both evaluation sets

Use `source ../stage34/env.sh`, then
`python latency.py svd && python latency.py direct && python summary.py`.
Use seed 117, the exact Stage 207 bank and the Stage 189 integer base.
The software model charges 3,336 base clocks, three clocks per bank
row for launch and fill, and a clock per attempted term including a
failed comparison. Check that no eliminated candidate can tie or win
and compare the selected ID to exhaustive integer scoring. All passed.
The CSV stores 100-cycle bins, inclusive lower edge and exact sums.

| Bank | Dataset | Mean clocks | P95 bin | Base correct | Combined correct | Exception hits |
|---|---|---:|---:|---:|---:|---:|
|SVD|124|6805.95|8300–8399|9074|8889|19|
|SVD|112|6791.98|8300–8399|24174|23593|58|
|Direct|124|7489.11|9000–9099|9074|9070|4|
|Direct|112|7486.21|9000–9099|24174|24167|18|

On 30,305 and 86,925 positions respectively, the SVD bank saves
30.9% and 31.0% of the fixed 9,846 clocks of exhaustive correction.
Direct saves 23.9% and 24.0%. Both cost more than the 3,336 clocks
of bypass. Direct loses only 4 and 7 net correct predictions, while
SVD loses 185 and 581. Correction remains a coverage tradeoff with
no aggregate accuracy gain. These are dataset-scale schedule estimates.
Only Stage 207's 51 vectors per bank ran through the integrated RTL.
