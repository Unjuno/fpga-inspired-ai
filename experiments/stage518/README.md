# Stage 518 — Price the shared request arbiter

Run `python route518.py` with Stage 505 tools then `python report518.py`. Head 116, iCE40 HX8K CT256, placements 4–6, automatic pins. Divide Stage 516 median cycles by median internal MHz. All use two RAMs.

| Words | Policy | Cells | MHz | Jitter µs | Tail µs |
|---:|---|---:|---:|---:|---:|
|8|Strict|768|94.95|11.06|14.58|
|8|Bypass|768|88.15|11.92|13.23|
|8|Round|766|91.19|11.50|12.70|
|8|Empty|773|91.95|11.41|12.60|
|16|Strict|850|90.67|11.59|11.95|
|16|Bypass|853|86.50|12.14|12.24|
|16|Round|851|79.56|13.18|13.31|
|16|Empty|860|85.77|12.23|12.46|

At sixteen words the clock penalty erases the cycle gain. Strict uses 188 fewer cells than Stage 513 sticky there, with a simpler source contract and less descriptor buffering. Stage 499's three-RAM FIFO still has a lower tail estimate at 10.78 µs. Delays scale with clock cycles. These estimates exclude board I/O and external memory timing.
