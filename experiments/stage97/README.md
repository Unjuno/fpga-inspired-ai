# Stage 97 — combine mapped exponential and approximate reciprocal

Run `source ../stage34/env.sh && python -m unittest -q && python combined.py`
under Stage 92 conditions. Round nonnegative gaps to unsigned 12-bit codes
with eight fractional bits, saturating at 4095. Apply Stage 96 arithmetic.
The maximum gap code must yield zero for masked positions. Use either
FP32 division (steps −1) or Stage 94's 16-entry Q16 reciprocal with 0–2
Newton updates. Test every gap code and check reciprocal error over all
integer denominators 64–131072 inclusive.

| Fraction bits | Rounding | FP32 division | 0 updates | 1 | 2 |
|---:|---|---:|---:|---:|---:|
|6|Floor|.000809|.000861|.000808|.000809|
|6|Nearest|9.382e-5|1.497e-4|9.370e-5|9.381e-5|
|10|Floor|7.616e-6|7.984e-5|7.534e-6|7.616e-6|
|10|Nearest|1.550e-6|7.690e-5|1.566e-6|1.549e-6|

Worst teacher KL across the three domains. At ten bits with nearest
rounding, one update closes most of the gap to FP32 division. Scores,
weighted value accumulation and other model components remain FP32.
This is a numerical simulation. The complete datapath was not routed.
