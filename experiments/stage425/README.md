# Stage 425 — Linking the pool to delayed history feedback

Run `python join425.py` here with Stage 412 dependencies. Connect Stage
422's no-spare pool to the Stage 407 controller at 14 bits. Reuse Stage
412's ID pipeline, completion driver and scoreboard, selecting the shared
round-robin schedule. Every issue must be accepted by the controller.
Compare ready, grant, tag, ID, action and probe. All 6,144 grants per
capacity matched. Reported cycles include 64 resets.

| Slots | Cells | RAM blocks | Median MHz | Minimum MHz |
|---|---:|---:|---:|---:|
| 12 | 1592 | 1 | 64.57 | 62.97 |
| 24 | 1820 | 1 | 54.39 | 53.73 |

All six routes cleared 50 MHz with automatic pin placement. Both integrated
designs mapped one RAM block, while the standalone linked queue and the
Stage 418 private integrations used zero. These estimates cover the
controller and descriptor storage. Inference execution is external.
