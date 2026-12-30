# Stage 426 — Do fewer blocked cycles offset allocator delay?

Run `python compare426.py` here. Use Stage 416 medians across 32 streams
per order and three HX8K route seeds per design. Divide median cycles by
median estimated MHz to project microseconds per 96 requests. Delays stay
at 3–13 cycles. The last CSV column uses 50 MHz only when every route
cleared that target.

| Integrated design | Slots | Phase µs | Mixed µs | Phase µs at 50 MHz |
|---|---:|---:|---:|---:|
| Private rings | 12 | 4.585 | 2.842 | 6.92 |
| Linked pool | 12 | 3.578 | 2.819 | 4.62 |
| Private rings | 24 | 3.456 | 2.506 | 5.13 |
| Linked pool | 24 | 3.548 | 3.273 | 3.86 |

At 12 slots the linked pool cuts projected phase time by about 22%.
At 24 slots both orders favor private rings at their respective clock
estimates. At a common 50 MHz the shared design wins in both orders at
both capacities. Rows 417, 422 and 423 in the CSV are standalone queue
controls. Rows 418 and 425 include the history controller. Different
clock rates also change the assumed time per external job in this model.
Stage 427 tests that sensitivity.
