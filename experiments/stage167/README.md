# Stage 167 — Narrow the prescaled memory

Run `source ../stage34/env.sh && python narrow.py`. Right-shift each
weighted product by b + 15 − width, rounding half toward positive
infinity. Check signed fit and a worst-case sum error of 24 half steps
against full integer products. Count top-choice changes on 30,305 Stage
161 positions. The first four columns compare to full integer sums at
the same multiplier precision. The last compares width 16 against FP32
table rescaling. Argmax uses integer totals before any final scaling.

| b | 10 bits | 12 bits | 14 bits | 16 bits | 16 vs float |
|---|---:|---:|---:|---:|---:|
|6|1842|504|113|25|190|
|8|1855|478|102|24|116|
|10|1783|456|129|26|32|
|12|1792|457|108|32|28|

At 12-bit multipliers narrow storage introduces more changes relative
to full integer sums than the original scale approximation did relative
to float. Changes can cancel and counts are not additive.
