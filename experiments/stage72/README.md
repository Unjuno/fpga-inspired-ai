# Stage 72 — replay on prefix overflow

Run `source ../stage34/env.sh && python replay.py` using Stage 71 dependencies.
For each of the 12 aligned partial sums, add the full term to a signed
narrow accumulator, flag out-of-range results before wrapping, and keep
the flag set until the output is complete. If any lane is flagged, replay
the entire contiguous output tile from the original terms in int32.
Every repaired array matched the independent int32 sum exactly. Partial
products, detection and retained inputs are assumed available. Correctness
is relative to Stage 71's aligned integers and dense input traces.

| Bits | One lane | 4 lanes | 8 lanes | 16 lanes | 32 lanes | 96 lanes |
|---:|---:|---:|---:|---:|---:|---:|
|14|27.518%|60.954%|75.674%|85.322%|89.146%|91.889%|
|15|3.721%|12.456%|19.948%|30.745%|38.742%|44.462%|
|16|0.080%|0.321%|0.579%|1.153%|1.510%|2.034%|
|17|0|0|0|0|0|0|

Replayed scalar outputs as a fraction of 11575296 across the three
evaluation domains, excluding calibration. At 15 bits 430663 lanes
flagged but only 427317 final wrapped values differed. Early detection
over-replays some cancellations. Counts exclude memory traffic, queueing
and hardware cost. A wider non-speculative design could still be cheaper.
