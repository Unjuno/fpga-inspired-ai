# 263 — Event detector width

Use Stage 262 and vary the number of adjacent lanes refreshed together.
Count transmitted lanes, four-lane projections touched and positions
requiring a scan because at least one group refreshed. An unchanged
held vector permits reusing its previous winner. The first position
always refreshes everything. The CSV covers thresholds 4, 8 and 16.

|Width at threshold 8|Projection skip|Scan skip|Correct|Changed winners|
|---|---:|---:|---:|---:|
|1|24.13%|5.78%|52025|15715|
|2|25.08%|7.99%|52078|8427|
|4|25.76%|9.48%|52095|4735|
|8|21.38%|10.67%|52093|3258|
|16|18.20%|11.84%|52114|2256|
|96|13.63%|13.63%|52135|1108|

Width four skips the most projection groups at this threshold. Refreshing
the entire vector skips more full scans and changes fewer winners.
Neither policy guarantees the dense winner.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python groups.py "$s"; done
python groups.py
python ../stage262/summary.py 263
```
