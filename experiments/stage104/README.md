# Stage 104 — integer sum of squares and width-specific gain

Run `source ../stage34/env.sh && python -m unittest -q && python integer_norm.py`
in Stage 102's environment. Use a signed symmetric per-token power-of-two
quantizer at every norm. Let x ≈ q × 2^e. Form the integer sum of squares
plus round(96 × 1e−5 × 2^(−2e)), with a floor of one on the sum.
FP uses dequantized inputs with ordinary RMSNorm. Exact uses this integer
sum and a floating gain. Approximate modes factor s/128 into an even
power of two times z in [1,4). A 32-entry split table returns sqrt(.75/z).
This absorbs the 96-channel width without a general mean divider. One
optional Newton update uses 349525/262144 for 4/3. The exponent extraction
and restoration are simulated. Limit exponent to [−24,100] for supported
inputs and use widened integer intermediates.

| Bits | FP | Exact | Table | Table + update |
|---:|---:|---:|---:|---:|
|6|.0002252|.0002252|.0003550|.0002256|
|8|1.396e-5|1.396e-5|.0001445|1.403e-5|
|10|8.145e-7|8.144e-7|.0001348|8.196e-7|
|12|4.876e-8|4.875e-8|.0001350|6.988e-8|

Worst teacher KL over three domains. At low precision the input quantizer
dominates. At twelve bits one update leaves a visible gap to the exact
gain. Tests cover normalization range reduction, the width-specific gain,
zero and constant vectors. No integer kernel latency or synthesis claim.
