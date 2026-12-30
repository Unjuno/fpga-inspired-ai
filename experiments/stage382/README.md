# Stage 382 — Measuring the cost of transposing prefix keys

Regenerate with Stage 381. Compare five variants in one binary, with a
warmup and five rotations per case on a single Xeon Platinum 8573C thread.
Use seed 116, four Stage 352 blocks per profile, eight-slot pages and
128/256 suffix slots. Each cell is the median of 40 matched time ratios
relative to indexed lane rotation. Lower is faster. All 600 runs matched
the unconstrained output IDs.

| Profile | Dense | Split | Paired | SIMD | SIMD including pack |
|---|---:|---:|---:|---:|---:|
| Equal | 0.920 | 0.987 | 0.954 | 0.752 | 0.763 |
| Spread | 0.905 | 0.967 | 0.959 | 0.751 | 0.763 |
| Stop ID 32 | 0.965 | 1.009 | 0.972 | 0.799 | 0.846 |

Dense observes the same capacity stalls as paged variants. The first four
columns time native decoding only. The last adds key transpose and value
copy to SIMD and ordinary prefix compaction to indexed. Input prefill,
pool initialization and validation are excluded. Including packing, SIMD
was faster in 40, 40 and 36 pairs respectively. Split alone was slower
in the median for ID 32. This comparison bundles the transposed layout
with vectorization. It does not isolate their individual effects.

After Stage 383 run `python report.py` here for ratios and paired win counts.
