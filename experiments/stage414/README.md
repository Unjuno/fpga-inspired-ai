# Stage 414 — Predecoding each queued context

Run `python predecode414.py` here with Stage 410 simulation and Stage 411
routing dependencies. Add six one-hot context bits to each descriptor
during insertion. Retain the original index and context for issue.
Eligibility now tests a bitwise intersection with the busy mask. Repeat
the Stage 410 cycle checks at depths 8, 16 and 32 before routing. All
checked handshakes and descriptors matched.

| Depth | Original cells | Predecoded cells | Original median MHz | Predecoded median MHz |
|---|---:|---:|---:|---:|
| 8 | 319 | 362 | 77.36 | 70.67 |
| 16 | 618 | 697 | 55.60 | 54.16 |
| 32 | 1142 | 1292 | 52.08 | 51.98 |

All three predecoded variants consumed more cells with lower sample
median frequency. At depth 32 the slowest route reached 50.045 MHz.
The narrow differences at larger depths and three seeds do not support
a general claim about one-hot encoding. No board measurements were taken.
