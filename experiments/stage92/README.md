# Stage 92 — shift and table exponentials for causal attention

Run `source ../stage34/env.sh && python -m unittest -q && python exp2.py`
with Stage 61 dependencies. Replace all three attention kernels on the
same Stage 34 A model and three domains with explicit grouped-query
prefill. For gap g = maximum score minus score, round g × coefficient
to f fractional bits. Use the integer part as a negative binary exponent
and the fractional part as an address into a 2^f-entry FP32 table.
Set codes at 128 or above to zero, including masked positions. Divide
by the FP32 row sum. Test causality, masking, normalization and the grid.

| Coefficient | 1 entry | 4 | 16 | 64 | 256 |
|---|---:|---:|---:|---:|---:|
|1|.01248|.01202|.01205|.01204|.01204|
|3/2|.0002632|.0001256|.0001169|.0001159|.0001159|
|23/16|.0002010|1.291e-5|1.717e-6|1.050e-6|1.015e-6|
|log2(e)|.0001962|1.243e-5|7.408e-7|5.169e-8|2.601e-9|

Worst-domain teacher KL per target using float64 log-softmax on FP32
logits. Explicit conventional softmax control had KL below 5.2e-14 and
no first-choice changes. Uncorrected base two changes the effective
attention temperature. Adding addresses cannot remove this bias. The
23/16 coefficient permits shifts and addition/subtraction. No speed claim.
