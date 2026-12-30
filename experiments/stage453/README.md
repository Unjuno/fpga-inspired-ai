# Stage 453 — Physical cost of self-inverse link codes

Run `python link453.py` after Stage 452 using the Stage 451 toolchain. Same registered link, head 116 block 0, exhaustive field checks, Icarus replay and three placements. Identical logic functions are instantiated separately at each endpoint. All 24,576 words per design passed. Run `python report.py` to summarize Stages 450–453.

| Map | Cells | Minimum estimated MHz | Median estimated MHz |
|---|---:|---:|---:|
| Star2 |98|387.00|626.57|
| Star3 |98|405.84|626.57|
| Star4 |98|385.06|427.72|

No cell saving versus XOR2. On these traces XOR2 has fewer transitions and the same cell count. The wide spread in isolated timing estimates warrants integrated testing before choosing a clock.
