# Stage 169 — Use coefficient bounds to reclaim one bit

Run `source ../stage34/env.sh && python bounds.py`. Compute each group's
worst product as 127 times the largest center L1 norm, assuming independent
signed activations in ±127. For the tight mode shift by b−2 instead of
b−1. Binary search the largest denominator up to 2^b−1 whose rounded
multipliers keep all weighted products in signed 16 bits. Compare integer
first choices against Stage 161 token tables rescaled in FP32.

| Bits | Tight denominator | Bound | Baseline changes | Tight changes |
|---|---:|---:|---:|---:|
|6|62|32441|190|431|
|8|250|32706|116|63|
|10|1002|32740|32|40|
|12|4012|32765|28|18|

All 30,305 positions obeyed the bounds. Better use of storage range
does not guarantee better classification. Changing the denominator
also changes the coefficient rounding grid. Stage 168 uses the baseline.
