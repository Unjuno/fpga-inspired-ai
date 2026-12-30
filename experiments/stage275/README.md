# 275 — Parallel insertion for multiple winners per bank

Partition by low ID bits. Each bank stores W ranked 32-bit keys in a
wide RAM row. Compare the incoming key to all ranks simultaneously and
shift displaced ranks down one. Feed the last loser to Stage 274's
pipelined cutoff tracker. Forward the full row on consecutive hits.
Zero padding has the worst possible key and cannot alter the cutoff.
Each complete frame contains more than W distinct IDs per bank.
Read out rank-major after three drain clocks, 32 IDs in total.

Replay Stage 272's 72 frames per configuration, checking all 2,304
winner IDs and 72 cutoffs. Combine three-route standalone medians
with Stage 270 software skip rates on the newer snapshot.

|W|Banks|Cells|RAM|MHz|Newer skips|
|---|---:|---:|---:|---:|---:|
|1 (274 low)|32|541|2|70.25|27.22%|
|2|16|793|4|60.42|32.18%|
|4|8|1385|8|57.71|33.65%|
|8|4|2463|16|58.21|34.78%|

Eight ways gain only 1.13 percentage points over four and double the
RAM count. Two ways slightly exceed Stage 271 graph's 31.78% while
using one fewer block and 254 more cells than its pipelined selector.
All routes pass 50 MHz. No integrated throughput or board measurement.

```sh
source ../stage34/env.sh  # Stage 200 RTL tools
for w in 2 4 8; do python local_rtl.py "$w"; done
python local_rtl.py
```
