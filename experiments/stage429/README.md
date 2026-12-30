# Stage 429 — Lazy initialization of descriptor links

Run `python lazy429.py` here using the Stage 428 tools. Set LAZY to one
in the same RTL. Virgin counts the initialized prefix of the descriptor
array. If occupancy equals virgin, allocate the next untouched slot.
Otherwise pop the head of the returned list. Simultaneous issue and
admission still recycle the released index without changing either count.
No link memory initialization is needed at reset.

| Slots | Eager cells | Lazy cells | Eager median MHz | Lazy median MHz |
|---|---:|---:|---:|---:|
| 12 | 590 | 567 | 57.24 | 57.15 |
| 24 | 999 | 922 | 54.37 | 55.92 |

All six routes met 50 MHz. At 24 slots lazy initialization saved 77 cells
versus eager and 43 versus the original bitmap. The original bitmap still
had a higher median clock estimate of 59.21 MHz. Cycle-level behavior was
identical on the Stage 422 traces. No physical board was measured.
