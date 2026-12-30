# Stage 208 — Exhaustive correction on the combined datapath

Use Stage 207 tools and `source ../stage34/env.sh`, then
`python exhaustive.py svd && python exhaustive.py direct` and
`python ../stage206/results.py 208`. Substitute Stage 202 full
scoring for Stage 205 screening. The input schedule, outside peak,
backpressure, projection, bank coefficients and winner reduction stay
the same. The projection-only buffer replaces packed threshold storage.
The reference performs all 12 terms per exception, always taking
3,336 + 434 × 15 = 9,846 clocks. Its outputs pass the same 51-vector
test per design as Stage 207. This controls for the cost of evaluating
a correction bank even when no term can be skipped.

| Bank | LC | RAM | Median MHz | Exhaustive µs | Stage 207 text µs |
|---|---:|---:|---:|---:|---:|
|SVD|4461|32|61.19|160.91|117.85|
|Direct|4374|32|61.11|161.11|132.86|

On the 24 text inputs, estimated time drops 26.8% and 17.5%
respectively when screening is enabled. Screening adds 375 or 360
logic cells. On ties it saves no cycles. Register frequency differences
may reflect placement variation across just three seeds per design.
These are unconstrained route estimates under Stage 207 assumptions.
