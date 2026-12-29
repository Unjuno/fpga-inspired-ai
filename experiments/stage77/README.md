# Stage 77 — registered feedback and sticky state

Run `source ../stage34/env.sh && python feedback.py` in the Stage 76
environment. Feed one signed 17-bit partial sum each clock into an input
register. On the first term of each dot product, clear the previous sum
and sticky flag before adding. Subsequent cycles feed back the registered
result. Verify every step of two back-to-back twelve-term products in
2048 independent streams per design. Three streams include repeated
extreme or zero terms followed by zeros. Terms are bounded by 62992,
the product of 16 lanes, activation magnitude 31 and weight magnitude 127.
The simulator checks mapped LUT, carry and flip-flop behavior before routing.

| Width | Wrap cells / MHz | Flag cells / MHz | Sat cells / MHz |
|---:|---:|---:|---:|
|15|47 / 209.16|55 / 163.08|69 / 142.15|
|16|50 / 203.79|55 / 163.08|70 / 156.47|
|17|53 / 191.24|57 / 159.62|72 / 153.61|
|20|59 / 179.24|—|—|
|21|61 / 175.28|—|—|

The flagged 16-bit feedback design again saves four logic cells compared
with 20-bit wrap and loses 9.0% median estimated Fmax. Plain 17-bit wrap
is faster and smaller than flagged 16, but can silently overflow beyond
the Stage 71 observations. Twenty-bit wrap is sufficient for the specific
weight bounds. Test vectors intentionally also include cases outside
those bounds. No replay engine, retained terms or device measurements.
