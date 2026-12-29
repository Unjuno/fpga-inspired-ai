# Stage 110 — Place vocabulary rows by co-occurrence

Run `source ../stage34/env.sh && python place.py` here. Use Stage 108
positions for calibration only in this experiment. Count co-occurrence
of each pair in the dense top five. Visit rows by decreasing weighted
degree, choosing the available bank with least total edge weight to
already placed rows, then smallest occupancy and lowest ID. All 16 banks
hold 128 rows. Compare ID striping and three seeded random permutations.

On Stage 109 inputs use six bits and eight shortlisted rows. Entries
show unavoidable capacity conflicts / final set errors per 109,056
positions. A conflict means too many reference rows share a bank.

| Layout | Depth 1 | Depth 2 | Depth 3 |
|---|---:|---:|---:|
|Stripe|19566 / 19621|66 / 79|0 / 0|
|Random 0|72793 / 72880|0 / 0|0 / 0|
|Random 1|73616 / 73660|30899 / 31374|0 / 0|
|Random 2|7791 / 8255|5 / 9|0 / 0|
|Graph|5 / 152|0 / 0|0 / 0|

Graph placement reduces observed error at depth one. At depth two one
random seed also reaches zero. Counts depend strongly on placement and
shared text patterns. A physical design would need ID translation for
the tied embedding and output rows. No timing measured.
