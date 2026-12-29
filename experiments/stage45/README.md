# Stage 45 — pipeline placement and delay sharing

In the Stage 43 environment run `source ../stage34/env.sh && python pipeline.py`.
Rebuild the 48 Stage 44 graphs, recheck combinational outputs, and constrain
each stage to 1, 2, 3, 4 or 6 LUT levels. At minimum stage count under unit
delays, place each LUT as early as possible by input depth or as late as
possible by its longest remaining path. Verify every edge and local depth.
Align all output bits to the last stage. No endpoint registers charged.
Shared cost uses the maximum stage gap to any sink per bit. Unshared cost
sums gaps per distinct sink, counting the output interface as one sink.

| Three levels/stage | Worst stage count | Shared bits early / late | Unshared bits early / late |
|---|---:|---:|---:|
|4-LUT signed|4|3323 / 2330|8290 / 11922|
|4-LUT odd factors|5|3358 / 2007|8351 / 11780|
|6-LUT signed|3|1365 / 718|4171 / 6514|
|6-LUT odd factors|3|1262 / 653|4107 / 6062|

With shared delay lines, late placement saves registers in 218/240 cases
and ties in 22. Without sharing, aggregate counts in the table increase.
Late placement can delay a narrow input before many consumers. These are
static bit counts, without physical replication, retiming by a vendor tool,
sequential RTL simulation, routing or clock measurements.
