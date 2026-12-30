# Stage 329 — Replay all routed allocations

Freeze the Stage 328 sample and evaluate all twenty designs on 123 disjoint 96-token windows from Stage 321–326 README and Python files at 8b47847eccda976d19ee64ccd3918dd5852a8fa6. Subject matter and code templates recur. Use Stage 283 with heads 116–118 sharing prompts and check every skipped scan against dense selection. Each mode has 11,808 positions including mandatory initial scans. Reference uses teacher forcing, greedy feeds predictions back and full3 also blocks repeated generated trigrams.

ID | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
0 | 50.43 | 83.05 | 36.86
270 | 50.50 | 83.55 | 36.95
329 | 50.30 | 83.49 | 36.96
505 | 50.53 | 83.51 | 37.01

See Stage 330 for all totals and resource counts. Snapshot reconstruction needs Git history.

```bash
source ../stage34/env.sh
python snapshot.py
for s in 116 117 118
do
    python eval329.py "$s"
done
python eval329.py
python ../stage293/summary.py 329
```
