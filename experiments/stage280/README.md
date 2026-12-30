# 280 — Compress intermediate cutoffs conservatively

Use Stage 279's fitted plans at a five-cycle check delay on the newer
snapshot. Store the signed upper bits of each intermediate 21-bit
anchor cutoff. Restore all dropped low bits as ones. This rounds to
the upper end of the containing bin even for negative values. Keep the
last cutoff exact. An intermediate test can then be delayed but cannot
accept an invalid winner. All accepted IDs and scores are checked against
dense integer scoring. Every plan keeps its final full-scan count.

|Intermediate bits|Total cutoff bits|W=4 savings|W=8|W=16|W=32|
|---|---:|---:|---:|---:|---:|
|21|84|26.002%|27.253%|28.357%|28.960%|
|17|72|26.001%|27.251%|28.355%|28.957%|
|13|60|25.966%|27.213%|28.317%|28.918%|
|9|48|25.411%|26.638%|27.742%|28.330%|
|5|36|24.370%|25.507%|26.474%|27.012%|

At W=32, 60 bits cost 0.042 percentage points of modeled savings
relative to 84. At 36 bits almost every attempt reaches the last
checkpoint and the plan underperforms the single final check.
Bit counts cover only four cutoff values. No RAM packing assumption.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python compress.py "$s"; done
python compress.py
python summary.py
```
