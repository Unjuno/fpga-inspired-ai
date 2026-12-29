# Stage 142 — Cross-output reuse of bit-plane sums

Run `python groups.py` here with Stage 139 dependencies. Use the first
4–32 Stage 137 rows. Identify a partial sum by its exact list of nonzero
(input index, coefficient) pairs. Keep four tables of at most four terms
per row. Direct, compact and lut follow Stage 139. Quad greedily assigns
identical four-term groups. Share also allows triples and pairs. Rank
by estimated saved functions, then size and lexicographic order. Only
accept users whose remaining terms fit. Fill leftover slots in index order.

| Rows | Share active / unique | Repeated uses saved | Share cost | Independent lut cost |
|---|---:|---:|---:|---:|
|4|16 / 14|2|48|37|
|8|32 / 26|6|83|67|
|16|63 / 51|12|172|126|
|32|127 / 94|33|341|270|

At 32 rows, 69 distinct four-term candidates initially have multiple
users. Many overlap. Even after deduplication, share spends more estimated
functions than the independent partitions. Cost counts Stage 139 output
functions per table and excludes addition and routing. Max users includes
single-term groups. Empty groups have no cost.
