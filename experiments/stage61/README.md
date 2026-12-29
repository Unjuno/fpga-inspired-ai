# Stage 61 — block floating point for FFN activations

Run `source ../stage34/env.sh && python -m unittest -q && python block.py`
with the Stage 49 environment. Use the original Stage 34 A model 34101.
Apply fake quantization only to the 192 gated products before each of three
FFN down projections. Within one token and contiguous group, use symmetric
signed integer codes with limit 2^(bits−1)−1, ties to even. Divide the
maximum magnitude by the limit, taking scale one for all-zero groups.
Float stores the FP32 scale. Pow2 rounds that scale up to a power of two
and checks that its exponent fits eight signed bits. Count packed code
bits plus scale bits/group, excluding padding, addressing and compute.
Evaluate as in Stage 52 on all three domains. Smaller teacher KL is better.

| Code bits | Packed bits/value | Float group | Pow2 group | Worst KL float | Worst KL pow2 |
|---:|---:|---:|---:|---:|---:|
|4|5|32|8|.00296236|.00096860|
|4|6|16|4|.00094959|.00020889|
|6|7|32|8|.00003448|.00002127|
|6|8|16|4|.00001816|.00001299|

At identical group sizes, FP32 scaling has lower worst-domain KL in all
18 pairs. At the matched payloads above, cheaper exponent metadata allows
smaller groups and reverses the comparison. This depends on the scale
format. Test FP16 scales before attributing a general advantage to exponents.
No actual packed kernel or speed measurement. Unit tests cover zeros,
rounding boundaries, scalar reference and rounding error bounds.
