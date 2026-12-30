# Stage 537 — Test adaptive issue on fresh word patterns

Run `python hold537.py` then `python report537.py` after Stage 540. Use seeds 99–114 with Stage 534 ±4 ns noise, all four tail durations and three skew patterns. Each design uses its own six placement frequencies from Stages 528, 530 or 536. The per-trial estimates exclude board and interface timing. All means weight the 1152 trials equally per design.

| Policy | Strict | Bypass | Fixed three | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
|Mean µs|12.105|11.660|11.852|11.447|11.609|11.589|11.583|

Threshold eight releases in every batch and has the lowest mean here. Its higher clock can contribute to this result. Threshold sixteen releases in 25, 212, 288 and 288 of 288 trials at 320, 640, 960 and 1280 ns. Stage 540 tests the same word patterns at a single clock.
