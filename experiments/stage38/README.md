# Stage 38 — canonical signed digits on trained Transformer constants

Run `source ../stage34/env.sh && python digits.py` from here with CPU
PyTorch 2.16.0 and Python 3.12.14. Uses restored Stage 34 A model
(seed 34101, before updates) and its four test batches. Only block
projection matrices are changed. Evaluate attention, FFN and both separately.
Rows use symmetric per-output max scaling, nearest-even integer rounding,
then optionally nearest admissible integer magnitude (ties toward zero).
Limit 0 allows all digits. Exact recoding checks every representable magnitude.

| Both families | Shifted terms | Add/sub proxy | Test NLL |
|---|---:|---:|---:|
| FP32 | — | — | 4.171246 |
| 8-bit magnitude binary plus sign |737302|734998|4.171269|
| 8-bit signed digits |613546|611242|4.171269|
| 8-bit binary, two terms |440376|438072|4.175119|
| 8-bit signed, two terms |467668|465364|4.169808|
| 8-bit signed, one term |246682|244378|4.194159|

Unrestricted signed recoding removes 16.8% of modeled adds with identical
quantized weights. The single-term restriction hurts NLL. Two signed terms
gave lower NLL than FP32 on this sample, insufficient evidence of improvement
given one checkpoint, repeated test use and many comparisons.

Count shifted input terms minus one per nonempty output row, no sharing,
free shifts and sign handling. Scale application, rounding logic, fanout,
adder width, setup and routing excluded. NLL uses dequantized FP32 products.
No integer execution timing, synthesis or hardware savings measured.
See raw.csv for all 54 conditions including lower bit-width baselines.
