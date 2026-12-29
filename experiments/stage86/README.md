# Stage 86 — symmetric residual tables for SiLU

Run `source ../stage34/env.sh && python silu.py` using the Stage 61
environment. Quantize gate inputs to signed 12-bit codes with 7 fractional
bits, rounding to nearest even and clipping to [−2048,2047]. Represent
outputs by 17 signed bits with 12 fractional bits. Replace SiLU in all
three packed FFNs. Up and down projections stay FP32. Evaluate the original
Stage 34 A checkpoint on the three Stage 61 domains.

SiLU(x) equals ReLU(x) minus |x|/(1+exp(|x|)). The rounded nonnegative
correction fits in 11 bits. Full signed lookup and folded lookup agree
exactly on all 4096 codes. Their logical table sizes are 69632 and 22539
bits. Smaller tables interpolate the correction on [0,8] and set it to
zero at magnitudes ≥8. Nearest selects the higher knot on ties. Linear
rounds the interpolated integer correction toward positive infinity on
ties. Storage counts unique knot values only. The evaluation expands
all variants into lookup arrays, so these are not runtime memory measures.

| Method | Intervals | Table bits | Max abs error | Worst KL |
|---|---:|---:|---:|---:|
|ReLU|—|0|.27846|.014108|
|Folded|—|22539|.000122|4.31e-8|
|Nearest|32|363|.05516|6.03e-6|
|Linear|32|363|.00391|2.49e-7|
|Nearest|128|1419|.01489|5.53e-7|
|Linear|128|1419|.00268|4.72e-8|

errors.csv covers all codes against real SiLU at the coded input. raw.csv
compares model outputs against unquantized inference. Linear maximum error
plateaus at the cutoff by 64 intervals. Tiny KL values use FP32 log-softmax
and can have substantial rounding noise. See Stage 90 for a precision check.
