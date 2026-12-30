# 268 — Progressive candidate expansion

Use one Stage 264 independent bound per attempt. Check the current
best after rescoring each listed number of candidates in anchor order.
Compare against the corresponding next anchor score plus the bound.
Retain earlier candidate scores and stop at the first success. On
failure at the final width, run a full scan and replace the anchor.

|Widths|Full scans skipped|Candidates/position|Checks/position|Word savings|
|---|---:|---:|---:|---:|
|32|37.61%|31.66|0.99|29.01%|
|64|44.03%|63.33|0.99|26.82%|
|128|47.11%|126.65|0.99|12.70%|
|256|47.83%|253.31|0.99|−21.01%|
|4,16,32|37.61%|25.06|2.52|30.80%|
|4,16,64|44.03%|48.32|2.55|30.90%|
|4,16,64,128|47.11%|84.19|3.11|24.24%|
|1,4,16,64,128,256|47.83%|150.67|4.56|6.89%|

As K grows, the candidate maximum cannot decrease and the cutoff cannot
increase. The last width therefore determines full-scan frequency.
All accepted winners match dense scores and tie order. Software
evaluates all candidates for verification and counts only the needed
prefix. Under Stage 267 assumptions 4,16,64 wins by just 0.10 percentage
points over 4,16,32. Doubling retained IDs may outweigh this margin.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python cascade.py "$s"; done
python cascade.py
python summary.py
```
