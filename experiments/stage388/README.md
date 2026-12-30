# Stage 388 — Sizing mixed-cap pools by the eight largest requests

Each request with cap L can hold at most ceil((L−1)/8) eight-position
suffix pages. At most eight requests hold pages simultaneously. Summing
the eight largest page counts bounds occupancy even with arbitrary early
stops. Apply a 32-slot minimum for the native API. Stage 378 layout 8
validates this bound before bypassing the oldest-request reserve.

Run `python bounds388.py` here. Replay 32 shuffles of each profile at
declared length and with independent synthetic early stops. All 320 cases
fit. The original guard also incurred zero blocked ticks at this bound.

| Profile | Caps | Bound in slots | Largest observed peak |
|---|---|---:|---:|
| one | One 32, rest 4 | 88 | 88 |
| four | Four 32, rest 8 | 160 | 144 |
| tiered | 32, 24, 16, 16, rest 6 | 120 | 112 |
| uniform | Independent 2–32 | 256 in sampled batches | 224 |
| bypass | 4, 9, 16, 24, 32, rest 1 | 88 | 48 |

The bound can be loose. It covers suffix payload only and assumes immediate
release on completion, with no retained or speculative pages.
