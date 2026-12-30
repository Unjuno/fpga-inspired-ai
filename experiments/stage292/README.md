# 292 — Signed byte thresholds before the rotating selector

Feed eight already selected signed bytes and their beat address per
clock. Compare each byte against zero or a constant from Stage 291's
stride medians. Pack the eight results into Stage 289's rotating FIFO.
The testbench checks every threshold bit and all query ages, distances
and completion cycles. It sweeps all 256 signed byte values on every
lane then uses 256 random vectors (seed 292), resetting every 64
transactions. Each design performs 403 queries and 109 insertions.

|Width|Threshold|Clocks|Cells|Median MHz|
|---|---|---:|---:|---:|
|16|Zero|3|227|110.79|
|16|Median|3|301|106.81|
|32|Zero|5|291|110.79|
|32|Median|5|378|106.26|
|96|Zero|13|547|109.35|
|96|Median|13|680|107.54|

All designs use zero block RAM. At 32 bits median centering costs
87 additional logic cells with no extra beats. Three unconstrained
HX8K CT256 routes per design. These standalone estimates exclude
normalization, channel selection, transport, scoring and board tests.

```sh
source ../stage34/env.sh  # Stage 200 tools
for m in 16_zero 16_median 32_zero 32_median 96_zero 96_median; do python thresholds.py "$m"; done
python thresholds.py
```
