# Stage 464 — Split high-fanout weight registers after synthesis

Use Stage 461 tools. In each directory source `../stage34/env.sh`. Run `python replicate464.py` then `python report464.py`. Use the same three frozen coded heads and HX8K CT256 setup. Each weight lane has two bits (2 and 5) driving 15 LUT inputs apiece. Clone their synthesized SB_DFFESR cells with identical D, clock, enable and reset. Move half the consumers, rounding up. Collapse copies and require exact equality to the original netlist. Check the increase in registered logic cells after routing.

Alternate takes every second sink in lexical order. Spatial uses original placement 1 to sort by the tile coordinate of greatest spread with the other coordinate breaking ties. All applies that spatial split to all 24 weight bits. Placement is free to move every cell afterwards. Seeds 1–3 include the placement used for partitioning. Wire counts sum nextpnr routing records over all nets including sources. These totals have a different scope from Stage 461.

| Variant | Extra registers | Median paired cell change | Median paired wire change | Median paired MHz change | Faster pairs |
|---|---:|---:|---:|---:|---:|
| Alternate |8|10|71|0|3/9|
| Spatial |8|10|−26|−2.671|3/9|
| All |24|34|201|−2.357|3/9|

Subtract the baseline within each head and seed before taking medians. The spatial median frequency by itself is 109.806 MHz versus 106.135 MHz for baseline, yet the median paired change is negative. Broad replication adds routing in eight of nine pairs. Frequencies are internal estimates with automatic pins.
