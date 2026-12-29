# Stage 89 — map the dyadic decoder and interpolator

Run `source ../stage34/env.sh && python map_tree.py` with Stage 87 tools.
Decode the aligned interval by magnitude prefix. Select a signed
difference, starting value and fractional index shifted to a common
binary point. Use one multiplier. Check all 4096 mapped input codes
against Stage 88 before routing, with input and output registers.
No DSP or block RAM mapping. Same nextpnr settings as Stage 87.

| Intervals | Plan | Cells | Median estimated MHz |
|---:|---|---:|---:|
|16|Equal|300|49.74|
|16|Uniform|407|41.82|
|16|Train|432|43.33|
|32|Equal|310|45.66|
|32|Uniform|404|40.68|
|32|Train|451|41.78|

17 of 18 placements missed the 50 MHz target, including some equal
interval controls. At 32 intervals uniform optimization uses 30.3%
more packed cells than equal. Stage 87 covers a different input range
and uses a different decoder. Timing estimates exclude IO constraints.
