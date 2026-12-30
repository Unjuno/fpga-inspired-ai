# 277 — Systolic rank selection

Implement W registered stages and 32/W banks per stage. Stage r keeps
the best remaining key per bank and passes the loser to stage r+1 each
clock. Propagate the frame-start flag alongside the data. A real loser
has the same low ID bits as its competitor. Empty slots forward the
minimum key, which cannot displace any real key. Each complete frame
contains all 2,048 distinct IDs. Track the greatest loss at the final
stage as the rejection cutoff. Drain W clocks then read out 32 IDs
rank-major. W=32 gives exact global selection.

Stage 272's Icarus test checks each configuration on 72 frames with
147,456 scores, 2,304 winners and 72 cutoffs including signed extremes
and ties. Three unconstrained HX8K CT256 routes per row. All meet
50 MHz with register storage and zero block RAM.

|W|Banks|Logic cells|Median MHz|Drain clocks|
|---|---:|---:|---:|---:|
|2|16|2366|51.34|2|
|4|8|2624|58.15|4|
|8|4|3003|63.99|8|
|16|2|3380|73.16|16|
|32|1|3521|96.97|32|

At W=8 this trades Stage 275's 16 blocks for 540 additional logic
cells and five extra drain clocks. Smaller bank multiplexers coincide
with higher estimated frequencies at greater depth. Standalone timing
does not establish throughput in an integrated head or on a board.

```sh
source ../stage34/env.sh  # Stage 200 RTL tools
for w in 2 4 8 16 32; do python systolic.py "$w"; done
python systolic.py
```
