# Stage 118 — Share one layout across output layers

Run `source ../stage34/env.sh && python shared.py` here. Repeat Stage 116,
summing equal-weight calibration co-occurrence counts before placement.
Through 116 includes the original and first trained head. Through 118
includes all four. Each layout keeps 128 rows in each of 16 banks.
Count top-five errors per 87,840 positions with six-bit scoring.

| Through | Depth | Original | 116 | 117 | 118 |
|---|---:|---:|---:|---:|---:|
|116|1|19|272|5739|9256|
|116|2|0|207|469|334|
|118|1|24|353|498|408|
|118|2|0|208|468|335|

The two-head layout transfers poorly to unseen heads at depth one.
Including all heads reduces that penalty for 117 and 118 while increasing
errors for the original and 116. Depth two is close to per-head refits.
Local pruning can also displace a coarse false positive, so error counts
need not increase monotonically relative to global screening.
