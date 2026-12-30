# 272 — Stream winners and the rejected-score cutoff

A frame contains all 2,048 IDs once. Order signed scores using the
flipped sign bit and complemented ID. Forward consecutive writes to the
same bank. Track the maximum score of every rejected or displaced ID.
Each discarded ID contributes once, so the result equals the highest
bank runner-up. Clear validity on the first entry. Drain two clocks
after the last entry, then probe the 32 banks synchronously.

Icarus checked 147,456 scores per layout across 66 real frames from
head 117, three full ties (including signed extremes) and three random
frames. Alternate shuffled and bank-grouped input. Check all 2,304
winner IDs and 72 cutoffs against sorting. Three HX8K CT256 routes per
layout with automatic pin placement and a 50 MHz target:

|Layout|Cells|RAM|Median MHz|Routes meeting target|
|---|---:|---:|---:|---:|
|Low|539|2|48.71|0/3|
|Graph|535|5|49.53|1/3|

The graph mapping ROM costs three blocks. Both medians miss timing.
Standalone estimates exclude scoring and board I/O.

```sh
source ../stage34/env.sh  # Stage 200 RTL tools
for m in low graph; do python verify.py "$m"; done
python verify.py
```
