# 255 — Share one reducer across suffix lengths

Run the Stage 253 protocol. During the first pass mark each matching
length and whether it occurred twice. Resolve misses and one endpoint
immediately. If at least two endpoints match at length two, scan again
using the same RAM. Require all repeated lengths to match. Their nested
structure gives the longest qualified length. Each replay costs 63
additional clocks. The reference checks both candidate IDs, counts and
completion on 20,576 queries. All depths replay 3,875 times (18.83%).

|Depth|Parallel cells|Shared cells|Parallel MHz|Shared MHz|
|---|---:|---:|---:|---:|
|2|212|233|115.10|95.37|
|3|333|289|100.46|97.71|
|6|680|380|94.17|93.98|

Three unconstrained HX8K CT256 routes per design, median estimated
MHz, one RAM block throughout. Sharing saves 300 cells at depth six
but adds 21 at depth two where there was only one reducer already.
Mean query cost increases from 64 to 75.86 clocks excluding load.
No board measurements.

```sh
source ../stage34/env.sh  # Stage 200 tools
for d in 2 3 6; do python verify_shared.py "$d"; done
python verify_shared.py
```
