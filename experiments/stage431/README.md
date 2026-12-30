# Stage 431 — Direct slot recycling with a bitmap

Run `python bypass431.py` here with Stage 422 dependencies. Keep the
original free bitmap and lowest-free priority encoder. Whenever admission
and issue coincide, reuse the departing index and suppress both bitmap
writes. Stage 422 did this reuse only when full. The new rule matches
Stage 428's slot recycling, leaving free-index selection as a separate
design choice.

| Slots | Base cells | Bypass cells | Base median MHz | Bypass median MHz |
|---|---:|---:|---:|---:|
| 12 | 571 | 574 | 60.70 | 60.60 |
| 24 | 965 | 971 | 59.21 | 53.31 |

The six routes met 50 MHz. Direct recycling did not improve area or
median frequency on this sample. All Stage 422 trace checks passed.
Stage 432 counts changes in the bitmap to test whether fewer writes
translate into less state switching.
