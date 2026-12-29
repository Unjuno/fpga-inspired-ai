# Stage 76 — cost of detecting accumulator overflow

Run `source ../stage34/env.sh && python datapath.py` in the Stage 59
environment. Use the same HX8K CT256 flow, unconstrained pins, 50 MHz
target, seeds 1–3. Register a signed accumulator value and a signed
17-bit term, then register their sum one cycle later. Wrap discards high
bits, flag additionally ORs an incoming sticky bit with overflow detected
by signed extension comparison, and sat clips the exact sum. Check each
mapped circuit against 8192 random vectors and 126 boundary combinations.
Outputs are the low bits plus the sticky bit where applicable.

| Width | Wrap cells / MHz | Flag cells / MHz | Sat cells / MHz |
|---:|---:|---:|---:|
|15|47 / 262.12|54 / 193.57|68 / 164.77|
|16|50 / 253.74|55 / 192.27|69 / 184.33|
|17|53 / 234.58|57 / 188.71|71 / 184.33|
|20|59 / 215.47|—|—|
|21|61 / 209.78|—|—|

At width 16, flag saves four packed cells versus 20-bit wrap but loses
10.8% median estimated Fmax. Saturation uses more cells than either wide
baseline. Twenty bits covers Stage 69's weight-dependent bounds. Twenty-one
covers any twelve signed 17-bit terms summed from zero. These are isolated
updates with different input register widths. Recovery logic, feedback,
queueing, clock constraints on IO and physical measurements are excluded.
