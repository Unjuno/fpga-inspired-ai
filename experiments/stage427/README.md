# Stage 427 — Holding external job time fixed across clock rates

Run `python delay427.py` here in the Stage 415 Python environment.
Assign each Stage 410 delay unit 20, 40 or 80 ns, giving job durations
of 60–260, 120–520 or 240–1040 ns. For every integrated route round up
each duration to a whole number of its own clocks. Replay the Stage 415
scheduler with the matching allocation rule. Each row reports median
cycles across 32 streams and the corresponding projected time.

Median of three route-specific projections in µs per 96 requests, with
private rings first and the linked pool second in each column.

| Slots / input order | 20 ns | 40 ns | 80 ns |
|---|---:|---:|---:|
| 12 phase | 6.791 / 4.608 | 12.657 / 8.511 | 24.355 / 16.262 |
| 12 mixed | 4.132 / 3.609 | 7.593 / 6.644 | 14.542 / 12.741 |
| 24 phase | 4.953 / 3.899 | 9.171 / 6.865 | 17.787 / 13.036 |
| 24 mixed | 3.585 / 3.614 | 6.614 / 6.572 | 12.828 / 12.542 |

The phase ranking at 24 slots reverses relative to Stage 426. Mixed
order at 24 slots is close enough that rounding and route variation
matter. All delay scales are synthetic. No accelerator latency, clock
crossing or board throughput was measured.
