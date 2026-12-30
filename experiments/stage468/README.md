# Stage 468 — Fresh placement test of the replication rule

Run `python prospective468.py` after Stage 467. Before generating seeds 7–9, freeze the median rule to replicate head 116 only. Compare with replicating the eight selected bits in every head. All spatial partitions still come from seed 1. Evaluate nine paired differences relative to the original head, including zero differences for skipped heads.

| Rule | Mean MHz change | Faster / slower / unchanged | Mean extra cells | Mean extra routing records |
|---|---:|---:|---:|---:|
| Median |+0.797|2 / 1 / 6|4.00|9.56|
| Always |+2.019|7 / 2 / 0|10.67|38.67|

The median rule kept a small positive mean gain, but always replicating was faster on average on these fresh seeds. The ranking from Stage 467 reversed. On head 116 the differences were +8.33, +4.30 and −5.46 MHz. The same heads and toolchain recur across placements. None of these estimates establishes a board clock or power saving.
