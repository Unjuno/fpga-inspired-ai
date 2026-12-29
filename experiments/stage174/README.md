# Stage 174 — Quantize the directly trained heads

Run `source ../stage34/env.sh && python quantized.py` with Stage 173
binaries. Apply Stage 159's six-bit block packing, token-wide signed
eight-bit activation scaling and Stage 168's ten-bit group multipliers.
Round each prescaled product to signed 16 bits before accumulating in
int32. Restore a common positive scale for probability evaluation.
The three committed warm4 outputs use the 25,824-byte Stage 159 format.

| Stage 124 text | Accuracy | NLL | KL vs own FP32 head | First-choice changes |
|---|---:|---:|---:|---:|
|Warm0|29.24%|3.326|0.00211|10.78%|
|Warm4|29.57%|3.313|0.00141|7.36%|

Across 90,915 observations, warm4 loses 0.34 percentage points from
Stage 171. These comparisons use each directly trained FP32 head as
reference, unlike Stage 171's independently trained dense reference.
