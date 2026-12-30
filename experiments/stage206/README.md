# Stage 206 — Share the input stream with the projection

Use Stage 200 tools and `source ../stage34/env.sh`. Run
`python projection.py svd && python projection.py direct`, then
`python results.py 206`.
Both banks use training seed 117 from Stage 198.

Match the Stage 184 interface. Pulse start on the first cycle and
hold each four-byte word for 16 clocks, low byte first. During four
clocks per byte, a 24-bit ROM word selects three signed weights for
one of four groups of outputs. Accumulate in 22 bits. After draining
the products, multiply each sum by its alignment constant and emit
the 12 signed 33-bit values in reverse order. The last valid value
appears after 399 clocks. The test includes one idle clock.

| Bank | Multiplier | LC | RAM | Median MHz |
|---|---:|---:|---:|---:|
|SVD|1651|1649|3|83.20|
|Direct|186|1546|3|87.27|

Check every valid pulse, index and output on 24 Stage 124 vectors,
their negations, zero and constant ±127 inputs. All 612 values per
bank matched. The maximum absolute projection is bounded by
96 × 127² × multiplier, below 2³². Frequencies are register estimates
from three unconstrained HX8K CT256 placements, excluding external
activation generation and I/O.
