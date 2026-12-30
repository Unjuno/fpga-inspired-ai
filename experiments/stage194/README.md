# Stage 194 — Activation-aware low-rank exception path

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python factorize.py "$s"; done` and
`python report.py`. Truncate the SVD of the Stage 192 weight-four
matrix D or of D times L, where L is the lower Cholesky factor of
the training feature second moment plus 1e-5 I. In the latter case
multiply the right factor by the inverse of L. Split singular values
evenly via square roots. Verify full reconstruction before truncation.
Use independent symmetric int8 scales on the two factors and evaluate
the reconstructed FP32 head. Payload is 530k bytes plus two FP32 scales.

| Rank | Bytes | Weight SVD hits 124 / 112 | Activation SVD hits 124 / 112 | Activation false positives 124 / 112 |
|---:|---:|---:|---:|---:|
|2|1068|0 / 0|0 / 0|32 / 77|
|4|2128|8 / 5|36 / 92|12638 / 35962|
|8|4248|2 / 13|52 / 138|8779 / 24529|
|12|6368|36 / 76|61 / 164|8694 / 24202|
|16|8488|29 / 75|60 / 170|8785 / 24478|
|32|16968|37 / 107|80 / 213|9302 / 25756|

At rank 12 the activation method gives 225 hits vs 238 dense FP32,
with 32,896 false positives vs 33,064. Counts need not refer to the
same positions. Weight-only rank four is particularly poor with
134,658 false positives. Rank 32 exceeds total HX8K RAM by itself.
Smaller payloads omit ID lookup, base storage and temporary buffers.
These are software measurements without timing or placement.
