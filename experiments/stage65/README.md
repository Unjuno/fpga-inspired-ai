# Stage 65 — spend part of the exponent byte on a significand

Run `source ../stage34/env.sh && python scale.py` as in Stage 61.
For f low fraction bits decode byte c as
(1 + (c mod 2^f)/2^f) × 2^(floor(c/2^f) − 2^(7−f)).
This is a custom positive scale codebook without special values. Round
the required scale upward, saturate indices at byte endpoints and clamp
integer activations. All-zero groups use unit scale. All 256 codes for
each f passed decode/encode and monotonicity checks. At f=0 results
match the Stage 61 power-of-two control. Model uses FP32 arithmetic.

| Bits | Group | Worst KL f=0 | f=1 | f=2 | f=3 | f=4 |
|---:|---:|---:|---:|---:|---:|---:|
|4|8|.0009686|.0006758|.0005076|.0004283|.0003963|
|4|32|.006712|.005030|.004017|.003299|.003122|
|6|8|2.127e-5|1.541e-5|1.351e-5|1.366e-5|1.309e-5|
|6|32|8.501e-5|5.799e-5|4.479e-5|3.899e-5|3.730e-5|
|8|8|1.778e-6|1.083e-6|8.614e-7|8.558e-7|8.421e-7|
|8|32|5.246e-6|2.904e-6|2.377e-6|2.265e-6|2.157e-6|

Four fraction bits minimized worst-domain KL in each row. However, 1786832
of 10851840 computed scale indices fell below zero at f=4 and used the
minimum scale. No high saturations or other index clips occurred. See
ranges.csv for counts before clamping, aggregated over all domains and
layers. Counts include repeated contexts across configurations. Fraction
bits can add hardware work compared with shifts alone. No synthesis here.
