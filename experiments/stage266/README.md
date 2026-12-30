# 266 — Double-buffered bound RTL

Stream 384 signed 16-bit projections per position in group-major order.
Store the compressed current table in the inactive RAM bank while reading
the anchor bank. Accumulate 24 maxima of signed 17-bit deltas in 22 bits.
Compare the supplied candidate maximum against cutoff plus total in
23 bits. A failed test swaps banks. The first position always fails.
Hold first throughout that position, keep scores stable through the
two drain clocks and ignore done during the first two startup clocks.
Wait for completion before starting a new table.

Icarus replays every 64th window in Stage 262 ordering, seed 117, K=4.
Check all 1,045 decisions, every noninitial bound and the 386-clock
schedule. Candidate scoring and top-K maintenance are external. The
first table has no valid previous bound. Median estimated frequency
uses three unconstrained iCE40 HX8K CT256 routes per variant.

|Stored bits|Skips|Logic cells|RAM blocks|MHz|
|---|---:|---:|---:|---:|
|16|197|263|4|64.16|
|12|188|254|3|67.53|
|8|123|250|2|62.37|

Twelve bits save a RAM block and lose nine accepted skips on this
subset. This is standalone routing without a board measurement.

```sh
source ../stage34/env.sh  # Stage 200 tools
for s in 0 4 8; do python verify.py "$s"; done
python verify.py
```
