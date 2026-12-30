# Stage 298 — Frozen threshold transfer

Freeze all cuts and lane mappings from Stages 293 and 295. Replay 383 disjoint 96-token windows from top-level Python and README files in Stages 281 through 292 at commit 11526bf429532deeddee8b01f6da6d9ba681a98b. The Stage 242 tokenizer truncates each source group to whole windows. This is a later sample of the same repository with recurring code and prose. It cannot establish generalization to other domains.

Floor4 leads the ten tested policies on all three point estimates. See Stage 300 for paired variation.
Stage 283 four-anchor FIFO on Transformer A with Stage 188 heads 116–118. Each 64-token prefix precedes 32 scored positions including the mandatory first scan. Every skipped scan is checked against the dense winner. Columns show percent skipped for teacher forcing, greedy feedback and greedy with generated trigram blocking. Seeds share prompts. The raw cost proxy counts 2944 words per scan, eight per candidate and five per check, excluding tag extraction and selection. All 36,768 positions per column are included.

Policy | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
zero | 48.99 | 83.46 | 37.0
exact | 50.45 | 83.28 | 37.14
near2 | 50.2 | 83.57 | 37.2
floor4 | 50.59 | 83.72 | 37.36
native8 | 49.19 | 81.68 | 36.27
within8 | 49.74 | 82.66 | 36.95
sorted8 | 50.51 | 83.48 | 37.27
sorted4 | 50.31 | 82.56 | 36.56
sorted2 | 49.8 | 81.76 | 36.25
sorted1 | 49.06 | 83.65 | 37.15

Run here with Bash.

```bash
source ../stage34/env.sh
python snapshot.py
for m in 116 117 118
do
    python transfer.py "$m"
done
python transfer.py
python ../stage293/summary.py 298
```
