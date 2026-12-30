# Stage 515 — Move the same slow reads between producers

Run `python skew515.py` using the Stage 510 environment. Fix 16 of 256 reads at 64 cycles and the rest at three. Sample 16 distinct within-flow offsets for each seed 51–58, then place all delays on flow zero, all on flow one or eight on each. Preserve the Stage 497 tail refusal draws for each seed. Verify all 96 RTL traces on head 116 with 16 tickets. Record the final delivery per flow and its longest interval between consecutive results, excluding initial fill and drain.

| Delay placement | Global FIFO cycles | First | Rotate | Sticky |
|---|---:|---:|---:|---:|
| Even |1104|1195.5|1091.5|1093|
| Flow 0 |1109|1098.5|1060.5|1063|
| Flow 1 |1100.5|1091.5|1075.5|1073.5|

Medians over eight seeds. With even placement, rotate lowers total cycles yet increases the median longest gap from 42.5 to 88.5 cycles on flow zero and from 37 to 84.5 on flow one. Improving batch completion can harm delivery regularity. These cycle counts exclude frequency differences and any downstream restoration of global order.
