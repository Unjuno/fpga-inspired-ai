# Stage 513 — Price interleaving under matched placements

Run `python price513.py` then `python report513.py` for Stages 509–513. Same head, placements and estimation convention as Stage 511. All use two RAMs.

| Words | Policy | Cells | MHz | Jitter µs | Tail µs |
|---|---|---:|---:|---:|---:|
|8|Rotate|949|96.49|10.97|14.84|
|8|Sticky|949|95.46|11.02|14.62|
|16|Rotate|1039|87.94|11.96|12.40|
|16|Sticky|1038|90.66|11.60|12.03|

Interleaving improves estimated time over the Stage 511 shared context at both widths but uses more logic. The sixteen-word sticky estimate remains above Stage 499's 10.78 µs global FIFO with three RAMs. Memory delays scale in clock cycles. No real memory or board speed measurements.
