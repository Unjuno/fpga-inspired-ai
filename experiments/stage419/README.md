# Stage 419 — When frequency compensates for bank imbalance

Run `python summary419.py` here after Stages 416–418. Divide median cycles
per 96 requests by median routed MHz. Each order uses 32 traces, each
design three routing seeds. Completion delays remain fixed in cycles.
The last column uses a common 50 MHz when every seed passed.

| Organization | Slots | Phase µs | Mixed µs | Phase µs at 50 MHz |
|---|---:|---:|---:|---:|
| Banks | 6 | 4.89 | 3.24 | 7.86 |
| Shift | 6 | 3.76 | 2.51 | 6.08 |
| Banks | 12 | 3.71 | 2.30 | 6.92 |
| Shift | 12 | 3.71 | 2.91 | 4.64 |
| Banks | 24 | 2.85 | 2.06 | 5.13 |
| Shift | 24 | 3.73 | 3.44 | 3.86 |
| Banks with history | 12 | 4.58 | 2.84 | 6.92 |
| Banks with history | 24 | 3.46 | 2.51 | 5.13 |

At 24 slots standalone banks finish sooner under the per-design clock
assumption. The shifting window wins at a fixed 50 MHz because it needs
fewer cycles. At six slots the shared queue wins under both assumptions.
These estimates omit external timing, actual compute latency and power.
Only the last two rows include the history controller.
