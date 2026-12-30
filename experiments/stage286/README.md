# 286 — Sensitivity to serialized lookup overhead

Run `python overhead.py` after Stages 283–285. Use Stage 281's scoring
cost and baseline. Assume the first bound overlaps projection loading.
Charge 386 cycles for every additional valid table using a serialized
Stage 266 pass. For Stage 285 sign and byte tags, charge 97 cycles per
query plus 97 per insertion, including initial full scans. Token and
suffix lookups have no RTL schedule here and are omitted. All scenarios
assume one clock domain. They exclude feature extraction, common load
cost, anchor updates beyond tag insertion, buffering and I/O.

|Policy|Reference savings|Greedy savings|Full3 savings|
|---|---:|---:|---:|
|Recent|28.86%|31.63%|5.54%|
|Best2|26.84%|64.73%|9.32%|
|Best4|14.59%|56.39%|−3.40%|
|Retry4|4.20%|54.40%|−18.43%|
|Sign4|41.80%|76.91%|24.53%|
|Byte4|42.32%|77.46%|24.78%|

Serializing four bound computations reverses the scoring-only gain on
Full3. Byte has the largest modeled savings here but needs another RAM
block and 229 additional cells versus Sign. These are model-dependent
estimates. Different timing or overlap can change the ranking.
