# Stage 521 — Bound speculative read progress across streams

Source `../stage34/env.sh` in each stage directory. Run `python lead521.py`. Extend the Stage 516 model with an optional limit on the absolute difference between cumulative accepted word counts. Only bypass uses the limit. Strict and unlimited bypass are unchanged controls. Sweep eight limits, two depths, three Stage 519 skew patterns and seeds 51–82. Peak is measured from accepted addresses. Gaps are maximum cycles between successive outputs within each stream.

Median cycles over 32 seeds at depth 16 follow. The first eight seeds overlap Stage 519.

| Limit | Even | Late on 0 | Late on 1 |
|---|---:|---:|---:|
|Strict|1082.5|1066.5|1069.5|
|Unlimited|1052|1108.5|1111.5|
|1|1088.5|1066.5|1065|
|2|1080|1062|1062|
|3|1068.5|1060.5|1061.5|
|4|1066|1069|1075.5|
|6|1059.5|1072.5|1072.5|
|8|1057.5|1077|1078|
|12|1047.5|1083|1085|
|16|1052|1095.5|1096|

Three minimizes the worst of these three medians among tested options. Include six for a looser comparison. At depth eight, limit three costs 112.5 cycles versus unlimited on even delays. These are finite paired batches of equal size. An absent or shorter stream could block its peer indefinitely. A general interface would need explicit end-of-stream handling.
