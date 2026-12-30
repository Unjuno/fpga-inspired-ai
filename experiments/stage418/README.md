# Stage 418 — Distributed issue with 14-bit history updates

Run `python integrate418.py` here using Stage 412 dependencies. Substitute
the distributed issue unit and its matching schedule in the existing
combined testbench. Stage 412 retains its original default reference.
Check ready, acceptance by the history controller, tag, ID, action and
probe. All 6,144 grants per depth matched. Cycle totals include one reset
per test. The six contexts use Stage 406 samples and synthetic delays.

| Slots | Cells | Median MHz | Minimum MHz | Simulated cycles |
|---|---:|---:|---:|---:|
| 12 | 1402 | 75.47 | 72.96 | 18164 |
| 24 | 1609 | 74.21 | 74.09 | 14479 |

All six HX8K routes cleared 50 MHz. Doubling queue capacity added 207
cells and reduced total cycles by about 20%. The trace-driven controller
does not include the execution engine or board IO constraints.
