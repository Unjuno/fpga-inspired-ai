# 238 — Pair scan on the integrated integer head

Probe for four clocks. A singleton returns immediately, a miss runs the
3,336-clock full head. A pair takes 408 extra clocks for 384 product
loads, three drain clocks, two seven-word prefix programs with one injected
suffix each, and five drain clocks. Decode the shared prefix and 127
singletons from the existing ROM. Equal pair scores favor recency, while
the full scan favors lower ID.

Icarus checked emitted scores, count, winner and completion against seed
117 on four real windows plus a zero-feature tie test including a larger
recent ID. The 475 queries include 339 misses and 28 pairs (1,144,228
clocks). Three HX8K CT256 routes use 3,127 cells and 22 RAM blocks,
median 65.25 MHz. Stage 222 used 2,473 cells and 20 blocks.

Applying that schedule to Stage 235's 117,230 queries per seed projects
288,917,912 clocks versus 391,079,280 for full scans. This excludes feature
extraction, quantization and I/O. Clock savings alone do not establish
wall-time savings. No board measurement.

Use Stage 200 tools and run `source ../stage34/env.sh && python pair_scan.py`.
