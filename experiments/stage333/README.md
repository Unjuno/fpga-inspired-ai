# Stage 333 — Expanded frontier on the same documents

Replay Stage 331 masks with Stage 329 inputs, heads and certificate checks. This reuses an inspected split and is exploratory. Compare Stage 332 resource counts with skips over 35,424 positions. Scoring words use the Stage 330 proxy.

Pressure | Cells | Wires | Skips | Scoring words
--- | --- | --- | --- | ---
39 | 311 | 2786 | 20163 | 50902880
40 | 310 | 2694 | 20191 | 50812958
42 | 312 | 2752 | 20182 | 50848782
43 | 309 | 2757 | 20190 | 50822462
47 | 314 | 2839 | 20205 | 50779613
52 | 314 | 2908 | 20190 | 50818716

Minimizing cells and wires while maximizing skips retains 40, 43 and 47 among these six. Pressure 40 uses 145 fewer wires and four fewer cells than 47 while giving up 14 skips. The highest calibration scorer at 52 trails 47 by 15 skips here. The checker compares every pressure-40 row against Stage 329 ID 270.

```bash
source ../stage34/env.sh
for s in 116 117 118
do
    python eval333.py "$s"
done
python eval333.py
python report.py
```
