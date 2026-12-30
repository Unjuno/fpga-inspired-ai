# Stage 438 — Routing a registered consumer of the lane map

Run `python gather438.py` here using Stage 436 dependencies. Register
eight seven-bit descriptor IDs through the mask pipeline. Select the
active IDs by source lane into an output register and clear unused lanes.
The first valid output appears on the third rising edge including input
capture. Present one mask per cycle and compare count and all 56 output
bits. Each design matched 1,024 cases covering four payloads per mask.

| Mapper plus gather | Cells | RAM blocks | Median MHz | Minimum MHz |
|---|---:|---:|---:|---:|
| Rank | 584 | 0 | 63.89 | 63.89 |
| ROM | 470 | 2 | 152.23 | 143.45 |

The registered gather makes the memory-to-consumer path part of clock
timing. It substantially lowers the ROM clock estimate relative to
Stage 436. ROM still used 114 fewer logic cells while consuming two
RAM blocks. Three HX8K CT256 route seeds per design with automatic pins
and a 50 MHz target. These are metadata circuits. Full-width activation
movement, return routing, clock enables and board measurements remain open.
