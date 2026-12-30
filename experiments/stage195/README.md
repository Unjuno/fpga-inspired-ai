# Stage 195 — Train the exception factors directly

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python direct_rank.py "$s"; done` and
`python report.py`. Repeat Stage 192 weight four with a zero output
factor A and Gaussian input projection B (standard deviation 0.05).
Optimize both for ten epochs with the same batch order. Export A (434
by k) followed by B (k by 96) in row-major little-endian FP32. Compare
FP32 and independently int8-rounded factors reconstructed in FP32.
The table shows the rounded runs with Stage 194 payload accounting.

| Rank | Bytes | Accuracy 124 / 112 | Hits 124 / 112 | False positives 124 / 112 |
|---:|---:|---:|---:|---:|
|2|1068|30.09% / 28.04%|0 / 0|1 / 6|
|4|2128|30.10% / 28.04%|11 / 18|251 / 679|
|8|4248|30.03% / 27.98%|13 / 34|2021 / 5561|
|12|6368|30.01% / 27.97%|22 / 71|2214 / 5978|
|16|8488|29.99% / 27.97%|24 / 89|2666 / 7073|
|32|16968|29.95% / 27.91%|47 / 127|4044 / 11012|

At rank 12 direct training gives 93 hits and 8,192 false positives
versus activation SVD's 225 and 32,896. Fewer predictions account for
part of this difference. Comparing at matched prediction rates requires
a separate threshold sweep. Rank four stays close to bypass accuracy
with limited coverage. NLL at rank four (3.344 / 3.405) exceeds bypass
(3.327 / 3.386). These are software results without hardware timing.
