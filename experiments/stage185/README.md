# Stage 185 — Limit the prefix dictionary during training

Run here with `source ../stage34/env.sh`, then
`for s in 116 117 118; do python budget.py "$s"; done` and
`python collect.py`. Each binary uses the expanded Stage 177 format
for interchange. The hardware program length is 2048 + 7 × distinct
prefixes in 12-bit words. File size does not estimate RAM usage.

Repeat Stage 177's ten epochs with B learnable 21-group routes and the
same ID tail. Share routing logits within each bucket from initialization,
using the first B balanced columns. Rank IDs by training target frequency
(ties by ascending ID). Hot gives the first B−1 IDs separate buckets
and shares one among all remaining IDs. Split gives B/2 separate buckets
and distributes remaining ranks modulo B/2 across the other half. Modulo
uses vocabulary ID modulo B throughout. Some routes converge to the same
prefix, particularly modulo at B=512 (415–425 distinct).

Pooled FP32 accuracy / mean NLL in nats, 90,915 Stage 124 and 260,775
Stage 112 targets across three seeds. Each seed repeats the same data.

| B | Policy | Stage 124 | Stage 112 |
|---:|---|---:|---:|
|128|hot|29.73% / 3.263|27.73% / 3.323|
|128|split|29.98% / 3.316|27.90% / 3.386|
|128|modulo|29.68% / 3.525|27.56% / 3.594|
|256|hot|29.39% / 3.231|27.47% / 3.301|
|256|split|29.97% / 3.270|27.90% / 3.338|
|256|modulo|29.25% / 3.405|27.32% / 3.467|
|512|hot|29.69% / 3.267|27.68% / 3.327|
|512|split|29.73% / 3.276|27.66% / 3.339|
|512|modulo|30.09% / 3.359|27.86% / 3.424|

Hot at 256 has the lowest NLL on both sets, below the Stage 177
unconstrained 3.324 / 3.384. Its accuracy trails split at the same
budget. Small accuracy differences are descriptive. These evaluation
sets have been used repeatedly in architecture exploration.
