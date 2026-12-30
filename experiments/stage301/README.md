# Stage 301 — Mixed precision at 96 nominal bits

Assign three high bits to every channel or split evenly between two and four bits. The 96-bit budget counts nominal comparator widths across four beats. Thresholds are hardwired. Near rounds to nearest with ties up and floor rounds down, both clipped as in Stage 293. Rank by the reduction in absolute median error from adding two bits. Channel promotes the top sixteen with stable ties. Lane sums gains over four beats and promotes four physical lanes. Reverse promotes the smallest gains. Random uses a fixed Torch permutation with seed 301 for both rounding rules. See layout.csv.

Floorchannel gains 0.74 points of reference reuse over floor3 and loses 0.13 greedy points. Floorrandom beats floorchannel in all three columns. Stage 305 checks how representative that draw is.

Replay Stage 298 tokens using Stage 283 FIFO selection with Transformer A and Stage 188 heads 116–118. Percent of all 36,768 positions per column avoiding full scans, including the mandatory first scan in each 32-token suffix. Columns cover teacher forcing, greedy feedback and greedy with generated trigram blocking. Each skip is checked against dense selection. Prompts are shared across heads. This reuses a previously inspected split.

Policy | Reference % | Greedy % | Full3 %
--- | --- | --- | ---
near3 | 50.38 | 83.51 | 37.28
nearchannel | 50.41 | 83.53 | 37.28
nearlane | 50.23 | 83.59 | 37.28
nearrandom | 49.98 | 83.5 | 37.15
nearreverse | 49.91 | 83.53 | 37.16
floor3 | 49.79 | 83.59 | 37.3
floorchannel | 50.53 | 83.46 | 37.29
floorlane | 50.24 | 83.56 | 37.29
floorrandom | 50.66 | 83.63 | 37.31
floorreverse | 50.12 | 83.7 | 37.31

Run here with Bash.

```bash
source ../stage34/env.sh
for m in 116 117 118
do
    python allocation301.py "$m"
done
python allocation301.py
python ../stage293/summary.py 301
```
