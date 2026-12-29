# Stage 161 — Integer product tables

Run `source ../stage34/env.sh && python integer.py`. Use the packed Stage
159 head 116 and 30,305 Stage 124 targets. Quantize activations symmetrically
to ±127 with a token-wide maximum or a maximum per token and group.
Form 24 tables of 16 signed four-term products. Their absolute bound is
4 × 127 × 31 = 15,748, so 15 signed bits suffice. Apply FP32 scales
before gathering and summation. Check all logits against reconstructed
GEMM with the same rounded operands.

| Activation | Accuracy | KL per target vs dense teacher |
|---|---:|---:|
|FP32|28.83%|0.05468|
|Token|28.88%|0.05473|
|Block|28.85%|0.05470|

Largest observed integer magnitude was 10,524. All checks passed at
absolute tolerance 2e-5 and relative tolerance 1e-5. Token scaling
permits fixed ratios between groups, used in Stage 164.
