# 246 — Two-clock prompt lookup with valid bits

Use a direct-mapped block RAM per history length. The first clock shifts
the observed ID and commits the previous lookup when writes are enabled.
The second reads the new row. Compare the tag and select the longest
hit combinationally. A per-tier bit vector clears on the first included
ID. Omit the low B bits of the oldest ID from the tag. Given all remaining
bits, both add and XOR allow those B bits to be recovered from the address.

Replay 643 windows with the initial token excluded. Consume 63 prompt IDs
with writes enabled followed by 32 ground-truth suffix IDs with writes
disabled. Icarus checks 61,085 hit decisions per layout and both IDs and
counts on every hit, including the final unused lookup. This is a cache
test. Stage 248 separately measures generated histories in software.

Use Stage 200 tools. See Stage 247 for paired routing results.

```sh
source ../stage34/env.sh
for m in add 5 6 7 8; do python verify.py "$m"; done
python verify.py
```
