# Stage 295 — Threshold sharing across beats

Identity and ordered keep exact medians. Ordered sorts the 32 channels by median and assigns four adjacent ranks to each physical lane across four beats. Hamming distances survive this common permutation. SortedN uses this layout and shares a rounded mean across each of N equal groups of adjacent lanes, with ties to even. Native8 keeps input order. Within8 sorts inside each beat only. See layout.csv for each mapping.

Native8 loses 1.96 points of greedy reuse against identity. Sorting globally before sharing eight thresholds limits this gap to 0.09 points.

Stage 283 four-anchor FIFO on Transformer A with Stage 188 heads 116–118. Each 64-token prefix precedes 32 scored positions including the mandatory first scan. Every skipped scan is checked against the dense winner. Columns show percent skipped for teacher forcing, greedy feedback and greedy with generated trigram blocking. Seeds share prompts. The raw cost proxy counts 2944 words per scan, eight per candidate and five per check, excluding tag extraction and selection. Raw rows cover both splits. Only the 31,104 newer positions per column are shown.

Policy | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
identity | 51.84 | 82.68 | 36.56
ordered | 51.84 | 82.68 | 36.56
native8 | 50.28 | 80.72 | 35.86
within8 | 51.01 | 82.09 | 36.37
sorted8 | 51.61 | 82.59 | 36.68
sorted4 | 51.43 | 81.65 | 36.06
sorted2 | 51.07 | 80.65 | 35.73
sorted1 | 50.41 | 82.62 | 36.52

Run here with Bash.

```bash
source ../stage34/env.sh
for m in 116 117 118
do
    python cluster.py "$m"
done
python cluster.py
python ../stage293/summary.py 295
```
