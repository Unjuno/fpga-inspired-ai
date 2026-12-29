# Stage 87 — logic-only SiLU placement and routing

Run `source ../stage34/env.sh && python map_silu.py` with Stage 59 tools.
Use Stage 86 numerical formats. Generate registered single-lane Verilog
and synthesize with synth_ice40 -nobram, no DSP mapping. Linear uses
two constant tables for the starting value and signed difference, plus
a multiplier and a shift. The folded design hardwires the last correction
to zero. Check mapped cells on every 12-bit input before routing on HX8K
CT256 with three seeds, 50 MHz target and automatic IO assignment.

| Mode | Intervals | Logic cells | Median MHz |
|---|---:|---:|---:|
|ReLU|—|25|411.18|
|Nearest|32|108|78.06|
|Nearest|128|203|68.91|
|Linear|16|255|53.05|
|Linear|32|259|54.97|
|Linear|64|270|51.85|
|Linear|128|317|54.03|
|Folded|—|665|55.15|

At 32 intervals, linear uses 2.40 times as many packed cells as nearest
despite equal logical knot count. Moving to 64 intervals adds only 11
cells in this flow. Fmax estimates are for one arithmetic stage, not a
full network or board. The initial simulator stopped on SB_DFFSR. Added
synchronous reset and set support to Stage 76's checker and reran all
eight mappings successfully. ReLU uses synchronous reset for sign gating.
