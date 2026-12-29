# Stage 164 — Fixed integer ratios across product tables

Run `source ../stage34/env.sh && python align.py`. Use Stage 161 token
scaling. Round each group scale divided by the maximum times 2^b−1
to an unsigned integer multiplier. Sum 24 weighted terms in int32, then
restore one shared factor per position. The bound 24 × 15748 × 4095
fits int32. Changed compares top choice with FP32 rescaling of the same
integer tables. Flips compares against the uncompressed head.

| Bits | Changed / 30,305 | Peak absolute logit error |
|---:|---:|---:|
|3|4508|1.53083|
|4|4702|0.69184|
|6|189|0.11074|
|8|106|0.03650|
|10|12|0.01242|
|12|4|0.00272|

Moving from three to four bits reduces peak error but increases changes.
Use more than one metric when choosing coefficient precision.
