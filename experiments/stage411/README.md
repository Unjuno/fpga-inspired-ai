# Stage 411 — Timing and area of the compacting window

Run `python route411.py` here with Stage 407's Yosys and nextpnr WASM
commands on PATH. Route the exact Stage 410 RTL for HX8K CT256 with
automatic pins and a 50 MHz target. Three seeds per depth.

| Depth | Logic cells | Median MHz | Minimum MHz |
|---|---:|---:|---:|
| 1 | 80 | 104.73 | 101.28 |
| 2 | 108 | 99.03 | 97.54 |
| 4 | 173 | 91.31 | 89.09 |
| 8 | 319 | 77.36 | 72.28 |
| 16 | 618 | 55.60 | 54.39 |
| 32 | 1142 | 52.08 | 50.59 |

All 18 routes met the target. The deepest queue left under 1 MHz of
margin on its slowest route. The tool implemented the shifting array
in registers with no block RAM. Estimates are for the queue alone.
Stage 412 adds the feedback datapath. No board timing was measured.
