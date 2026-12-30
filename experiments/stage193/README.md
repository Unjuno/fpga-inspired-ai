# Stage 193 — Compress the exception bank after training

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python compress.py "$s"; done` and
`python report.py`. Use Stage 192 factor four. Quantize the residual
with one symmetric int8 scale or select k coefficients per ID by magnitude
or seeded random order, storing one byte each for index and weight.
PQ clusters each contiguous feature group of width 4, 8 or 16 into
16 centers with 12 Lloyd steps, quantizes centers to int8 and assigns
four-bit indices again. Reconstruct in FP32 before evaluation.

| Method | Bytes | Hits 124 / 112 | False positives 124 / 112 |
|---|---:|---:|---:|
|Dense int8|41668|62 / 179|8816 / 24525|
|Random 4|3476|0 / 0|0 / 0|
|Magnitude 4|3476|1 / 0|1436 / 3965|
|Random 8|6948|0 / 0|1 / 0|
|Magnitude 8|6948|0 / 0|0 / 0|
|Random 16|13892|0 / 0|45 / 107|
|Magnitude 16|13892|0 / 0|0 / 0|
|PQ 4|6748|0 / 1|197 / 522|
|PQ 8|4144|0 / 0|13 / 32|
|PQ 16|2842|0 / 0|0 / 2|

Every sparse or PQ variant recovers at most one hit across both sets.
Accuracy close to bypass reflects the disappearance of most exception
predictions. Byte counts include a four-byte scale and exclude ID mapping,
RAM fragmentation, scratch space and the base head. No placement attempted.
