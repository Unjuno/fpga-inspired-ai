# Stage 217 — Route both heads with the successor cache

Use Stage 207 tools with `source ../stage34/env.sh`, then
`python hybrid.py base && python hybrid.py direct` and
`python results_hybrid.py`. Run Stage 216 in parallel with the seed-117
Stage 188 weight-four integer head or its Stage 211 direct LUT4 variant.
Pass first at each window start and the preceding observed target
otherwise. Clear during the first head evaluation. Select the cache
suggestion on a tag match when the model signals done. The full head
still executes, so a cache hit does not reduce the cycle count.

Replay all 95 positions of the first Stage 124 window. Check completion
cycle and both original and overridden IDs for each position. Both
designs saw 15 matches and went from 17 to 26 correct answers in this
single window. Use Stage 218 for broader accuracy comparisons.

| Model with cache | LC | RAM | Median MHz | Mean µs per position |
|---|---:|---:|---:|---:|
|Base|1830|17|66.38|50.25|
|Direct LUT4|4832|29|66.06|112.85|

The base needs 3,336 clocks per position. The direct schedule varies
with the input, totaling 708,200 clocks on this window. The estimated
times use three unconstrained HX8K CT256 routes. They exclude feature
generation, activation quantization, pin timing and board measurements.
