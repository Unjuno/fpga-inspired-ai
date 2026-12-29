# Stage 128 — Translation stress test

Run `source ../stage34/env.sh && python offsets.py` here. Use Stage 126's
three heads and 30,624 positions per head. Add the same integer offset to
all 2048 rounded scores after shift 16 and before unsigned 11-bit clamping.
This preserves unclamped order exactly. Keep dense FP32 reference and
eight-row FP32 refinement unchanged. Floor and ceiling count positions
where the eighth shortlisted score is 0 or 2047.

| Offset | Floor | Ceiling | Set errors / 91,872 |
|---:|---:|---:|---:|
|-2048|91872|0|91872|
|-1024|91872|0|91859|
|-512|55456|0|51205|
|-256|673|0|16|
|-128|0|0|6|
|-64|0|0|6|
|0|0|0|6|
|512|0|0|6|
|1024|0|0|6|
|1536|0|36558|34744|
|1792|0|91234|87122|
|2048|0|91872|91870|

Saturation breaks translation invariance at both ends. The zero-offset
control matches Stage 126. These imposed shifts test the selector's
sensitivity and give no estimate of how often a deployed model shifts.
