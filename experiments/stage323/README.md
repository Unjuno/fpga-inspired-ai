# Stage 323 — Frozen multilevel finalists

Freeze the first maximum in Stage 321 file order across all starts per method. Check calibration totals by mode with the ordinary Stage 283 cache. Stage 307 supplies four additional controls. Snapshot 3d53730f7ab967ce737e595f15056e68a1131474 supplies 118 disjoint windows from Stage 316–320 README and Python files. Shared templates and subject matter limit generalization.

Check every certified skip against dense selection. Percentages include 11,328 suffix positions per column across heads 116–118 with shared prompts. Reference uses teacher forcing, greedy uses generated tokens and full3 also blocks repeated generated trigrams.

Policy | Reference % | Greedy % | Full3 % | Total skips
--- | --- | --- | --- | ---
shuffle | 51.27 | 83.90 | 37.01 | 19504
adjacent | 51.23 | 83.88 | 37.01 | 19497
similar | 50.89 | 83.98 | 37.01 | 19471
distant | 51.32 | 83.84 | 36.98 | 19500
hill | 51.30 | 83.84 | 36.98 | 19497
lane | 51.07 | 83.89 | 37.02 | 19482
floor3 | 50.35 | 83.55 | 36.93 | 19351
floor4 | 51.22 | 83.82 | 36.98 | 19486
start | 51.08 | 83.53 | 36.90 | 19428

Shuffle leads hill by seven skips in 33,984 positions. Similar loses 26. This compares single finalists. Stage 322 reports all starts on a different split. Snapshot reconstruction requires Git history.

```bash
source ../stage34/env.sh
python snapshot.py
python finalists323.py check
for s in 116 117 118
do
    python finalists323.py "$s"
done
python finalists323.py
python ../stage293/summary.py 323
```
