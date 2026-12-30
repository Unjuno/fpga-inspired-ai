# Stage 318 — Frozen pass winners on new documents

Choose the earliest maximum in Stage 316 file order per method over all 12 starts. Check the finalists against ordinary calibration runs. Compare them with four Stage 307 controls on 134 disjoint windows from Stage 311–315 README and Python files at commit b361fff59427aef6a11cb11bb14fffe67e09f367. Recurring templates and topics limit generalization.

Stage 283 checks each certificate against the dense winner. Percentages include all 12,864 suffix positions per column across heads 116–118 sharing prompts. Reference uses teacher forcing, greedy feeds predicted tokens back and full3 blocks repeated generated trigrams as well.

Policy | Reference % | Greedy % | Full3 % | Total skips
--- | --- | --- | --- | ---
walk | 50.54 | 84.76 | 37.37 | 22213
lock | 50.47 | 84.74 | 37.31 | 22194
rollback | 50.58 | 84.76 | 37.34 | 22215
both | 50.44 | 84.75 | 37.30 | 22188
hill | 50.84 | 84.74 | 37.37 | 22248
lane | 50.31 | 84.65 | 37.26 | 22155
floor3 | 49.39 | 84.48 | 37.27 | 22015
floor4 | 50.52 | 84.71 | 37.23 | 22185
start | 50.08 | 84.28 | 37.20 | 22070

Hill leads both by 60 skips out of 38,592. This tests one selected mask per method. Stage 317 evaluates the distribution across starts on another split. Snapshot reconstruction needs Git history.

```bash
source ../stage34/env.sh
python snapshot.py
python finalists318.py check
for s in 116 117 118
do
    python finalists318.py "$s"
done
python finalists318.py
python ../stage293/summary.py 318
```
