# Stage 373 — Bounding the in-order retirement window

Replay the 24 blocks per width from Stages 371–372 once each. Issue in input
order up to W entries ahead of the oldest unretired request. A finished
request releases its lane immediately. Its entry remains occupied until all
older requests retire. Retirement and issue have unlimited bandwidth at tick
boundaries. A one-token request finishes at admission. Wait counts ticks from
completion to retirement summed across requests. Peak counts completed entries
still waiting after retirement. Run `python window373.py` here.

| Lanes | W | Total ticks | Peak waiting | Total wait |
|---:|---:|---:|---:|---:|
| 4 | 4 | 8017 | 3 | 4275 |
| 4 | 8 | 7044 | 7 | 5073 |
| 4 | 16 | 6986 | 15 | 5436 |
| 4 | 64 | 6958 | 32 | 5494 |
| 8 | 8 | 4238 | 7 | 5747 |
| 8 | 16 | 3674 | 15 | 6816 |
| 8 | 32 | 3619 | 31 | 7058 |
| 8 | 64 | 3601 | 56 | 7211 |

W equal to twice the lane count incurred 1.24% and 2.03% extra ticks
relative to 64 entries. Wider windows also exposed more completed requests
to head-of-line blocking. All W=64 makespans matched native refill traces.
This discrete-event model omits prefill, KV allocation, port limits and
clock timing. It provides no hardware throughput or memory savings measurement.
