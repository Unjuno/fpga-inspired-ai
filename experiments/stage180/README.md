# Stage 180 — Prefix and suffix stream on iCE40

Run `source ../stage34/env.sh && python stream.py` with Stage 172 tools.
Use three product banks, ten-bit multipliers and 16-bit rounded entries.
The on-chip program uses seven 12-bit words per distinct prefix, each
holding three four-bit indices. Follow with one word per associated
vocabulary ID. Bit 11 ends the group. Keep three partial accumulators
unchanged while adding each ID suffix to a snapshot. Compare signed
scores, preferring smaller IDs at ties. All suffixes are evaluated.
Stage 179 pruning is not part of this circuit.

Load 384 entries in ascending order and deassert we. The program consumes
one word per cycle plus five drain cycles. Check every score exactly once,
the winner and the completion cycle on four Stage 124 positions and an
all-zero vector forcing a full tie. Route three HX8K seeds per design.

| Seed | Words | Cycles incl. fill | RAM | LC | Median MHz | Estimated µs |
|---|---:|---:|---:|---:|---:|---:|
|117|7585|7974|27|1026|69.3|115.1|
|116|8852|9241|30|1059|68.2|135.5|

The design stores indices and emits one ID. Table products are supplied
externally. Estimated times use unconstrained register timing without
feature extraction, product generation, probabilities or board I/O.
