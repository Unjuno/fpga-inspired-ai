# Stage 417 — Routing matched-capacity queue organizations

Run `python route417.py` here with the Stage 411 environment. Route
Stage 415 banks and Stage 410 shifting windows with equal descriptor
counts on HX8K CT256, automatic pins, three seeds and a 50 MHz target.

| Slots | Bank cells | Shift cells | Bank median MHz | Shift median MHz |
|---|---:|---:|---:|---:|
| 6 | 196 | 251 | 80.32 | 80.82 |
| 12 | 293 | 475 | 93.27 | 62.61 |
| 24 | 498 | 889 | 90.10 | 51.69 |

All 18 routes cleared 50 MHz without RAM blocks. At 24 slots the private
queues used 44% fewer logic cells. They encode context by storage location
and arbitrate differently. The comparison matches capacity in requests,
not bit count. Stage 419 accounts for extra cycles under partitioning.
