# Stage 313 — New documents for placement finalists

Freeze the first maximum per method in Stage 311 file order across all 12 starts. Selection uses only calibration scores. The check command verifies each finalist by mode using the Stage 283 cache. Compare with Stage 307 controls including the lane winner from 70 candidates. Search budgets are matched among the four new methods only.

Snapshot 79fb1e539155860f68a3280027190c1aa343677d supplies 139 disjoint 96-token windows from Stage 306–310 README and Python files. These documents describe related experiments and share templates. Each column shows percent of 13,344 positions avoiding a scan across heads 116–118 on shared prompts. Stage 283 checks each certificate against dense selection. Reference uses teacher forcing, greedy uses generated tokens and full3 also blocks repeated generated trigrams.

Policy | Reference % | Greedy % | Full3 % | Total skips
--- | --- | --- | --- | ---
random | 48.73 | 84.24 | 37.00 | 22680
greedy | 48.84 | 84.27 | 37.04 | 22705
anneal | 48.68 | 84.32 | 37.07 | 22695
reheat | 48.82 | 84.29 | 37.06 | 22707
lane | 48.67 | 84.22 | 37.07 | 22679
floor3 | 47.67 | 84.02 | 36.92 | 22499
floor4 | 48.97 | 84.11 | 37.05 | 22702
start | 48.46 | 83.82 | 36.95 | 22582

Reheat leads greedy by only two skips in 40,032 positions. This small sample gives little basis for preferring either schedule. Snapshot reconstruction requires Git history.

```bash
source ../stage34/env.sh
python snapshot.py
python finalists313.py check
for s in 116 117 118
do
    python finalists313.py "$s"
done
python finalists313.py
python ../stage293/summary.py 313
```
