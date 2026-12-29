# Stage 99 — shift-only running maximum updates

Run `source ../stage34/env.sh && python lattice.py` in Stage 98's environment.
Quantize each absolute score independently by rounding 92 times its value
(23/16 × 64). Round the running maximum upward to a multiple of q codes.
Use a 64-entry mantissa table and nearest shifts for new weights.
Rescale previous FP32 state by 2 raised to the reference difference
divided by 64. At q=64 this factor is always a binary shift. At q=1 and
16 it can be fractional. Tile width is 16. This changes both the score
grid and maximum convention relative to Stage 98.

| Bits | q=1 | q=16 | q=64 |
|---:|---:|---:|---:|
|6|2.131e-5|2.580e-5|4.804e-5|
|7|7.810e-6|8.866e-6|1.344e-5|
|10|1.439e-6|1.484e-6|1.551e-6|
|11|1.371e-6|1.361e-6|1.402e-6|

Forward worst-domain KL. Rounding up spends part of the weight range
on unused headroom. Adding a fractional bit more than compensates in
these forward comparisons (7 vs 6 and 11 vs 10). Reverse is worse in
every matched configuration. No shift hardware synthesized here.
