# Stage 305 — Random allocation sensitivity

Repeat the floor split of Stage 301 using Torch permutations 302 through 313. Upper sixteen ranks receive four bits and the remainder two. This follow-up was selected after seeing seed 301. Use `python report.py` to pool all thirteen allocations and print minimum, median and maximum skip percentages followed by counts strictly beating floorchannel, floor3 and the original draw. The spread measures allocation sensitivity on fixed windows. It does not estimate variation over new datasets.

Replay Stage 298 tokens using Stage 283 FIFO selection with Transformer A and Stage 188 heads 116–118. Percent of all 36,768 positions per column avoiding full scans, including the mandatory first scan in each 32-token suffix. Columns cover teacher forcing, greedy feedback and greedy with generated trigram blocking. Each skip is checked against dense selection. Prompts are shared across heads. This reuses a previously inspected split.

Policy | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
random302 | 50.54 | 83.84 | 37.32
random303 | 50.79 | 83.66 | 37.35
random304 | 50.75 | 83.8 | 37.32
random305 | 50.24 | 83.62 | 37.31
random306 | 50.27 | 83.45 | 37.21
random307 | 50.56 | 83.53 | 37.27
random308 | 50.37 | 83.53 | 37.31
random309 | 50.29 | 83.81 | 37.32
random310 | 50.81 | 83.55 | 37.34
random311 | 50.24 | 83.71 | 37.32
random312 | 50.02 | 83.68 | 37.31
random313 | 49.94 | 83.57 | 37.21

Across seeds 301–313, median skip rates are 50.373%, 83.633% and 37.312% in table order. Respectively 6, 12 and 10 draws out of 13 beat floorchannel. All 13 beat floor3 on reference. Reducing absolute threshold error alone is an unreliable way to maximize reuse here.

Run here with Bash.

```bash
source ../stage34/env.sh
for m in 116 117 118
do
    python null305.py "$m"
done
python null305.py
python ../stage293/summary.py 305
```
