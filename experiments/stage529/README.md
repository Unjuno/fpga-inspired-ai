# Stage 529 — Delay refill in the two unbounded controls

Run `python control529.py`. Apply the same registered occupancy test to strict and unlimited bypass without the parallel rewrite. Hold head 116, depth sixteen and the Stage 526 delay traces constant. All 96 RTL replays passed.

| Mode | Even cycles | Late on 0 | Late on 1 |
|---|---:|---:|---:|
|Strict|1079|1066|1071.5|
|Bypass|1058.5|1121.5|1128|
|Limit three from Stage 526|1068.5|1062.5|1062.5|

Median cycles still favor bypass on balanced delays and the bounded policy under skew. With slow words on port 0, the maximum gap on port 1 has median 64, 32 and 48 respectively. Batch completion and individual output spacing favor different policies.
