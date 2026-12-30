# Stage 203 — Time-share bound generation and candidate scoring

Use Stage 202 tools with `source ../stage34/env.sh`. Run
`python reuse.py svd && python reuse.py direct && python collect_shared.py`.
Route projection and extreme coefficient into the existing Stage 201
input registers during setup. Tap the registered product for the
reverse bound accumulator. Both paths use the multiplier at different
times so setup still needs 12 loads and two drain clocks.

| Bank | LC | RAM | Median MHz | Text µs | Negated µs |
|---|---:|---:|---:|---:|---:|
|SVD|1491|17|75.31|55.31|73.74|
|Direct|1485|17|76.60|63.81|71.46|

Stage 202 simulation checks passed. Cycle counts and rejections match
the dedicated bound path. Sharing saves 608 and 607 logic cells
respectively. Small timing differences between three-route medians
may reflect placement variation. The same external inputs and timing
limitations apply as in Stage 202.
