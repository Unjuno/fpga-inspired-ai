# Stage 350 — Fuse activation projection and scoring

Move symmetric byte quantization, 24 groups of 16 four-term products and fixed-scale rounding into C++. Reuse the activation codes for tag generation. Use the same width-96 backbone and dense integer scoring semantics throughout. The skip path enables the Stage 344 certificate cache. The first prediction always uses PyTorch prefill. The native projection assumes finite hidden states and round-to-nearest-even.

Follow Stage 348 prompts and feedback modes with eight counterbalanced orders. Time all 32 predictions including feedback. Path 0 keeps the Stage 348 Python loop, Torch projection and sequence concatenation. Split moves projection into C++ and uses scalar token feedback, calling the backbone and head separately. Fused combines those calls. Skip adds the certificate to fused.

Path | Median rollout ms | Median paired speedup vs path 0
--- | --- | ---
0 | 4.786 | 1.000
split | 2.504 | 1.881
fused | 2.404 | 1.958
skip | 2.665 | 1.813

Every output ID matches. Combining the two calls alone gives a median paired 1.048× speedup over split. Most of the gain occurs before that step. The skip path again loses time against native dense on this CPU.

```bash
source ../stage34/env.sh
python fused350.py
python report.py
```
