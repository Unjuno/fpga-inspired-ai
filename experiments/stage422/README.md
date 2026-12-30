# Stage 422 — Linked queues drawing from a shared pool

Run `python pool422.py` here with the Stage 415 Icarus and Stage 417
routing dependencies. Six FIFO chains share an array of seven-bit IDs,
next pointers and a free bitmap. A context has head, tail and present
state. A priority encoder finds the lowest free index. A full pool can
reuse the departing head on the same edge. The old head is read before
the write. A one-element queue receiving a replacement resets its head.

Keep Stage 415 round-robin issue, busy bits and single in-order ingress.
Compare ready, issue and descriptor ID every cycle against the Stage 416
shared RR model. All 64 streams per capacity matched. Cycle totals include
one reset per stream. Three HX8K CT256 routes used automatic pins, no
RAM blocks and a 50 MHz target.

| Slots | Cells | Median MHz | Full exchanges | All simultaneous pop/push |
|---|---:|---:|---:|---:|
| 12 | 571 | 60.70 | 4695 | 5376 |
| 24 | 965 | 59.21 | 2759 | 4608 |

For phase order at 12 slots, median input stalls fell from 225 on private
rings to 86. At 24 slots they fell from 119 to 34. Shared allocation
increases the cost of updating the queue. Stage 426 evaluates the tradeoff.
