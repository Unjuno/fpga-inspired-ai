# Stage 149 — Inline row bodies before synthesis

Run `python boundary.py` with Stage 137 tools. Start from Stage 139's
eight-row designs and replace each row instance with a named generate
block containing its original body. Connect the same permuted plane
directly to each local input register. Retain separate source-level
registers, partial sums, pipeline and output queue. Check the same 277
vectors and use the same synth_ice40 script and three HX8K seeds.

| Mode | Stage 139 LC / median MHz | Inlined LC / median MHz |
|---|---:|---:|
|Compact|1092 / 161.6|932 / 182.0|
|Lut|1059 / 157.0|898 / 139.5|

Source organization alone has a large effect in this flow. The lut
version saves 161 cells but has a lower estimated clock. Compact saves
160 cells and improves median frequency. No new shared table is required.
This test cannot identify the responsible synthesis pass or predict
other device families. Timing is estimated, with unconstrained pins.
