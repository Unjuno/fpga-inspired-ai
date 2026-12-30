# 264 — Temporal top-K certificate

Use the dense Stage 262 integer projections. After a full scan store
its top K IDs, rank K+1 score C and projection table V. This anchor
persists across certified skips and resets at window boundaries.
For current table W form D = W − V. Each score selects one entry per
group and adds them. Every omitted score is at most C + B where

* Independent B sums the 24 row maxima of D.
* Prefix B maximizes the summed first 21 deltas over the 128 legal
  prefixes and adds the three remaining row maxima.

Rescore the K IDs. Accept only if their best score strictly exceeds
C + B. Otherwise perform a full scan and replace the anchor. Scores
are ordered by descending integer value then ascending ID. Simulation
computes all scores and asserts exact equality of the winning score and
ID on every acceptance. Changed counts accepted winners that differ
from the anchor winner. All arms reproduce 52,111 correct / 183,255.

|K|Independent skips|Prefix skips|Prefix changed|
|---|---:|---:|---:|
|1|13.38%|17.19%|0|
|2|15.72%|21.72%|1271|
|4|18.88%|26.47%|2994|
|8|22.73%|32.05%|5314|
|16|30.28%|39.09%|9712|
|32|37.61%|44.95%|15696|

These are skipped full scans under teacher forcing. Stage 267 counts
the work needed for the certificate.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python certify.py "$s"; done
python certify.py
python summary.py  # after Stage 265
```
