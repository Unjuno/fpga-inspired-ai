# Stage 101 — reconstruct effective attention after repeated rescaling

Run `source ../stage34/env.sh && python -m unittest -q && python order.py`
in Stage 98's environment. On fixed dense attention inputs, reconstruct
the final weight of each key as its initial mapped weight times all
subsequent mapped rescaling factors, then normalize. Forward and reverse
use Stage 98 tile width 8. Interleave visits even tiles then odd tiles.
Check the reconstructed output against the streaming recurrence on random
non-divisible sequences. Measure per-query total variation (TV) and the
original softmax mass on keys with zero effective weight.

| Bits | Order | Zero fraction | Lost mass | TV |
|---:|---|---:|---:|---:|
|6|Forward|.35218|.005937|.014033|
|6|Interleave|.38408|.007499|.015541|
|6|Reverse|.46043|.011982|.019856|
|10|Forward|.16989|.000169|.002338|
|10|Interleave|.19091|.000243|.002434|
|10|Reverse|.24670|.000462|.002729|

Zero fraction pools valid positions. Other metrics weight rows equally
across layers and domains. At six bits reverse loses roughly twice the
reference mass of forward. Earlier tiles in forward order may initially
use a smaller maximum, preserving small weights before later rescaling.
These are local observations using FP32 reconstructed probabilities.
They do not establish a causal decomposition of end-to-end KL.
