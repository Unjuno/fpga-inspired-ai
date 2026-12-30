# 237 — Saturating successor counters in RTL

Extend Stage 221's parallel history tables to 43/54-bit rows with paired
IDs and counts. Read two ways sequentially, prefer the longer history,
then higher count, then newest. Icarus matched Stage 235 frequent on
117,230 decisions including all 8,545 and 22,904 accepted IDs.

Three HX8K CT256 routes give median 82.33 MHz, 1,044 logic cells and
7 RAM blocks (Stage 221 used 818 and 5). Rows repeat the same hardware
for each dataset. These are place-and-route estimates.

Use Stage 200 tools and run `source ../stage34/env.sh && python check_dual.py`.
