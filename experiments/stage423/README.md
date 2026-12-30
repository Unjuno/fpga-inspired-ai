# Stage 423 — Keeping one slot free for concurrent replacement

Run `python spare423.py` here with Stage 422 dependencies. Change only
EXTRA in the linked queue. Keep admission capped at 12 or 24 entries but
allocate one more physical record. The chosen write address always comes
from the free bitmap. Occupancy now drives ready at the capacity boundary.
The released index becomes available for later allocations.

| Logical slots | Physical slots | Cells | Median MHz | No-spare MHz |
|---|---:|---:|---:|---:|
| 12 | 13 | 604 | 64.60 | 60.70 |
| 24 | 25 | 1047 | 57.66 | 59.21 |

All expected handshakes and IDs matched Stage 422. The extra record
costs area in both cases. The median clock estimate improved at 12 slots
and declined at 24. Three route seeds do not establish a general trend.
