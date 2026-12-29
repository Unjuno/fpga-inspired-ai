# Stage 90 — distinguish interpolation error from format error

Run `source ../stage34/env.sh && python precision.py` in Stage 86's
environment. Keep model inference FP32. Recompute both log-softmax
and KL in float64 over all three domains. Compare against original SiLU
and against Stage 86 full fixed-point lookup, which has the same input
and output formats as the candidate. KL is directional and nonadditive.
The second comparison isolates changing the lookup within that format.

| Method | Intervals | Worst KL vs dense | Worst KL vs full lookup |
|---|---:|---:|---:|
|Full|—|3.898e-8|0|
|Equal|32|3.215e-6|3.163e-6|
|Uniform|32|7.064e-8|3.314e-8|
|Train|32|7.767e-8|4.091e-8|
|Uniform|64|4.040e-8|2.144e-9|
|Train|64|3.958e-8|1.285e-9|
|Stage 86 linear|128|4.033e-8|1.691e-9|

The 32-interval ordering changes with metric precision. Stage 88 FP32
log-softmax favored train slightly over uniform on worst KL to dense.
Float64 favors uniform. At 64 intervals both are close to the discrepancy
introduced by input and output quantization alone. These small differences
on one model do not establish general quality gains.
