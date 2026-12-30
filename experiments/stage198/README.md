# Stage 198 — Exact early termination for integer residuals

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python early.py "$s"; done` and
`python aggregate.py`. Use the Stage 189 integer base with the Stage
196 rank-12 banks. Reuse signed eight-bit activations. Project with
signed eight-bit coefficients, then scale each residual product by
round(65536 × scale_A × scale_B / (max_center_scale × 512/1023)).
The activation scale cancels. Accumulate in int64 with the base score
multiplied by 65536. This defines a separate fixed-point reference.

For each column, take the larger product of the projected feature
with the column minimum or maximum across all 434 rows. Their sum
bounds the unprocessed correction for every candidate. Reject when
the partial score plus this sum is strictly below the best unmodified
score. Preserve equalities for lowest-ID ties. Base winners were
outside the bank on all these inputs. Check before every block of
1, 3, 6 or 12 products. Energy orders columns by decreasing product
of the two corresponding FP32 norms after factor rounding.

| Bank | Order | 1 | 3 | 6 | 12 |
|---|---|---:|---:|---:|---:|
|SVD|Stored|29.42%|37.70%|54.12%|100%|
|SVD|Energy|33.61%|43.19%|59.04%|100%|
|Direct|Stored|42.68%|51.20%|65.20%|97.73%|
|Direct|Energy|39.39%|47.30%|57.07%|97.73%|

Fraction of 434 × 12 output MACs retained across 351,690 positions
per bank. All eight schedules per bank matched exhaustive integer
maxima and IDs. SVD changed 32,697 base winners with 218 exception
hits. Direct changed 8,319 with 97 hits. These counts differ from
Stage 196 because the base and projection inputs are now quantized.
Simulation computes all terms for verification and counts what can
be skipped. The 96 × 12 projection, bound construction, comparisons,
base model and memory traffic are excluded. No timing claim.
