# 282 — Certificates with changing token eligibility

Repeat Stage 281 greedy decoding. Following Stage 226, forbid tokens
that would repeat a generated n-gram. Short3 looks back eight tokens,
full3 and full4 use the entire suffix. Construct the anchor shortlist
and cutoff from unmasked scores. Mask forbidden IDs in both current
candidate scoring and the dense verifier. The bound still covers every
eligible omitted ID even when a formerly forbidden token becomes legal.

|Mode|Correct / 61728|Vetoed|Mean distinct|Mean repeated four-grams|Skipped|Savings|
|---|---:|---:|---:|---:|---:|---:|
|Greedy|10875|0|3.38|22.28|38.13%|31.63%|
|Short3|8161|10487|9.09|7.11|14.28%|5.92%|
|Full3|7292|14913|11.83|0|13.91%|5.54%|
|Full4|7430|10882|9.65|0|26.06%|17.89%|

Vetoed counts changes to the dense winner at that policy's current
history. The shortlists reproduce the corresponding constrained winner.
Both full bans eliminate repeated four-grams but yield different savings.
They change eligibility and history together, so the effect cannot be
attributed solely to repetition. These proxies do not establish fluency.
The Stage 281 cost model excludes the veto logic.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python constrained.py "$s"; done
python constrained.py
python ../stage281/summary.py 282
```
