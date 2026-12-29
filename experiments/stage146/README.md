# Stage 146 — Control for shared input registers

Run `python registers.py` with Stage 137 tools. Starting from Stage 139,
move the bit-plane and first flag registers before the row wiring
permutations. Keep the individual row modules and all timing unchanged.
Check 277 vectors per design before three HX8K routes.

| Rows | Mode | Original LC | Central LC | Central median MHz |
|---|---|---:|---:|---:|
|4|compact|624|624|161.6|
|4|lut|608|608|163.8|
|8|compact|1092|1091|157.0|
|8|lut|1059|1059|157.0|

Moving only these registers fails to explain Stage 143's area reduction.
The one-cell difference could be packing variation. See Stage 148 for
mapped counts before placement.
