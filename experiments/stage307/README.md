# Stage 307 — Frozen allocation transfer

For each Stage 306 group freeze the first maximum total. Also freeze the first maximum for each individual mode over the entire bank. The random-group winner and greedy winner coincide. Blind reuses Stage 301 seed 301 without optimizing this objective. Floor3 matches the nominal 96-bit budget. Floor4 uses 128 bits.

Use 321 separate 96-token windows from Stage 293–305 README and Python files at commit 4921ceb26426a4880500f6eeb217f40adf24c9e4. These sources share templates and vocabulary with earlier stages. Stage 283 checks dense winners for all certified skips. Each column counts 30,816 positions across heads 116–118 with shared prompts, including the initial scan. Reference uses teacher forcing, greedy feeds predictions back and full3 also blocks repeated generated trigrams.

Policy | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
start | 49.17 | 82.20 | 37.18
swap | 49.33 | 82.63 | 37.28
lane | 49.51 | 82.69 | 37.30
random | 49.23 | 82.67 | 37.33
reference | 49.40 | 82.73 | 37.35
greedy | 49.23 | 82.67 | 37.33
full3 | 49.18 | 82.64 | 37.30
floor3 | 48.51 | 82.38 | 37.23
floor4 | 49.43 | 82.62 | 37.32
blind | 49.45 | 82.44 | 37.22

Lane has 52,232 skips against 51,940 for start and 52,193 for floor4. The scoring proxy falls from 135,304,552 words for start to 134,379,331 for lane. It charges 2944 per scan, eight per candidate and five per check, excluding selection and transport. See Stage 310 for sensitivity.

Run here. Snapshot reconstruction requires Git history. The check command replays calibration winners before evaluation.

```bash
source ../stage34/env.sh
python snapshot.py
python holdout307.py check
for s in 116 117 118
do
    python holdout307.py "$s"
done
python holdout307.py
python ../stage293/summary.py 307
```
