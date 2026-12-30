# 262 — Event-driven projection updates

Use the Stage 34 A/34101 Transformer, Stage 188 128-hot weight-four
heads (116–118), Stage 174 integer alignment and Stage 244 snapshots.
Teacher-force 95 next-token positions per 96-token window. Each setting
covers 183,255 predictions, with windows repeated across heads.
Quantize the final hidden vector to 96 signed bytes using its own
absolute maximum. Initialize all 24 four-lane groups at the first
position. Refresh a group if any lane differs from its last transmitted
code by more than the threshold. This bounds each held code's error.
Scores use the held codes directly without a second normalization.

|Threshold|Groups skipped|Correct|Changed winners|
|---|---:|---:|---:|
|dense|0%|52111|0|
|0|1.48%|52111|0|
|2|7.67%|52131|515|
|4|15.04%|52140|1791|
|8|25.76%|52095|4735|
|16|36.88%|51876|10293|
|32|47.77%|51222|31167|
|64|66.95%|47649|74442|

The dense path checks every rounded projection against Stage 174.
A 29-match gain at four masks 1,791 changed predictions. These small
exploratory gains need independent confirmation. Software recomputes
the held projections to measure accuracy. Skips count opportunities
to reuse 16 projection values per unchanged group.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python events.py "$s"; done
python events.py
python summary.py
```
