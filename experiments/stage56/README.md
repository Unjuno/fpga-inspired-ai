# Stage 56 — test ordering alone in synthesized dot products

Run `source ../stage34/env.sh && python dot.py` with Stage 43's Yosys
and Stage 53's model. Take the first 16 input columns of rows zero and one
from each of six FFN projections at width 32 and four weight bits. Generate
signed byte inputs, signed 16-bit products and 16-bit intermediate sums.
Reorder leaves with their corresponding inputs. Synthesize generic 4-LUTs
as in Stage 43. Check each mapped graph on 1024 deterministic random vectors,
both extremizers and zero against exact integer dot products.

| Order | Total 4-LUTs | Mean levels | Worst levels |
|---|---:|---:|---:|
|Original|4509|13.17|14|
|Magnitude|4507|13.25|14|

Sorting saves only two LUTs in aggregate, with six reductions, four
regressions and two ties. These sampled 16-term rows and fixed-width RTL
isolate ordering. Stage 55 used full rows and assumed local widths.
ABC and synthesis may restructure the tree. No FPGA timing measurement.
