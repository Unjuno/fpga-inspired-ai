# Stage 432 — Bit transitions in allocator state

Run `python toggle432.py` here with Stage 424 dependencies. Reuse the
64 Stage 422 traces per capacity. Snapshot immediately before each active
rising edge and compare after updates. Exclude reset edges. Count known
zero-to-one and one-to-zero bit changes. Record unknown comparisons
separately, including stale link words that were never written.

Allocator state includes the free bitmap for base and bypass, the free
head and occupancy for eager, and the additional virgin count for lazy.
Count the entire link array separately. IDs, FIFO heads and tails, busy
flags, combinational glitches, routing and clock trees are excluded.

| Slots | Variant | Allocator changes | Link changes | Unknown pairs |
|---|---|---:|---:|---:|
| 12 | Base | 2898 | 8110 | 960 |
| 12 | Bypass | 1536 | 8088 | 828 |
| 12 | Eager | 5766 | 9358 | 0 |
| 12 | Lazy | 5766 | 9511 | 828 |
| 24 | Base | 6770 | 11406 | 4000 |
| 24 | Bypass | 3072 | 11473 | 2755 |
| 24 | Eager | 12546 | 14720 | 0 |
| 24 | Lazy | 12546 | 15286 | 2755 |

At 24 slots bypass reduced bitmap transitions by 54.6%. Each trace set
admits and issues 6,144 requests. The baseline count is twice 6,144
minus twice the full-exchange count. Bypass excludes all simultaneous
exchanges. These identities are checked independently. The smaller lazy
design changed more monitored bits than the bitmap. Signal counts and
unknown pairs differ, so these observations do not measure device power.
