# Stage 293 — High-bit threshold sweep

Compare each third channel starting at zero against zero or its Stage 291 median. For b in 2 through 5, floor rounds the median down to a multiple of 2^(8-b), near rounds to the closest multiple with ties upward. Clip to the signed high-bit range. Comparing the full byte to this boundary is equivalent to comparing signed high bits.

Floor4 narrowly leads all three columns on this split. More bits do not consistently improve reuse. Stage 298 checks transfer.

Stage 283 four-anchor FIFO on Transformer A with Stage 188 heads 116–118. Each 64-token prefix precedes 32 scored positions including the mandatory first scan. Every skipped scan is checked against the dense winner. Columns show percent skipped for teacher forcing, greedy feedback and greedy with generated trigram blocking. Seeds share prompts. The raw cost proxy counts 2944 words per scan, eight per candidate and five per check, excluding tag extraction and selection. Raw rows cover both splits. Only the 31,104 newer positions per column are shown.

Policy | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
zero | 49.98 | 82.57 | 36.34
exact | 51.84 | 82.68 | 36.56
floor2 | 50.76 | 82.64 | 36.44
floor3 | 50.9 | 82.81 | 36.65
floor4 | 51.91 | 82.91 | 36.8
floor5 | 51.61 | 82.69 | 36.7
near2 | 51.16 | 82.69 | 36.54
near3 | 51.61 | 82.74 | 36.67
near4 | 51.44 | 82.62 | 36.63
near5 | 51.67 | 82.34 | 36.55

Run here with Bash.

```bash
source ../stage34/env.sh
for m in 116 117 118
do
    python slices.py "$m"
done
python slices.py
python ../stage293/summary.py 293
```
