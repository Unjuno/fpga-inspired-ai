# 274 — Register the rejected score

Delay the rejected score and its valid and clear signals by one clock
before the maximum comparison. Keep the winner forwarding path intact.
The pipeline accepts one ID per clock and requires three drain clocks
instead of two. Include a hardwired Stage 273 top-16 two-extra-input
map for seed 117 (425240), matching the graph calibration depth.

Stage 272 verification and route protocol. Every ID and cutoff matched.

|Layout|Cells|RAM|Median MHz|Routes meeting 50 MHz|
|---|---:|---:|---:|---:|
|XOR|538|2|48.17|0/3|
|XOR pipelined|543|2|69.86|3/3|
|Low pipelined|541|2|70.25|3/3|
|Graph pipelined|539|5|71.43|3/3|

All pipelined variants clear 50 MHz on all three routes. In particular,
the graph median rises from 49.53 to 71.43 MHz for four extra cells.
This measures standalone post-route timing only.

```sh
source ../stage34/env.sh  # Stage 200 tools, Stage 273 taps.csv
for m in taps taps_pipe low_pipe graph_pipe; do python retime.py "$m"; done
python retime.py
```
