# Stage 374 — Demand paging with a progress guarantee

Replay the 24 width-eight refill length traces from Stages 371–372. The first
token is available at tick zero. Each later token adds a KV entry before
attention. Keep the 64 prefix positions outside the pool. One suffix slot
represents 1,152 bytes across three layers, two KV heads, K and V and 24
FP32 elements. Budgets cover only suffix payload. All results are simulations.

Assign free lanes in input order. Each tick consider lanes oldest first.
Reserve allocates 31 positions rounded up to whole pages before starting.
Oracle reserves the realized suffix length upfront and may backfill with
shorter requests. Grow allocates only on crossing a page boundary. Younger
requests may allocate only if the oldest could still reach 31 positions.
Existing pages remain usable while allocation stalls. Finishing the oldest
returns enough pages together with this reserve to guarantee the next oldest
can progress. Releases are visible next tick. No eviction or transfer costs.

At 128 slots (144 KiB), summed across traces, full reservation took 6,958
ticks for every page size. Unconstrained refill took 3,601.

| Slots/page | Grow ticks | Grow page allocations | Oracle ticks |
|---:|---:|---:|---:|
| 1 | 4878 | 27319 | 5977 |
| 2 | 4910 | 14277 | 6002 |
| 4 | 5054 | 7262 | 6016 |
| 8 | 5307 | 3891 | 6121 |
| 16 | 6600 | 2150 | 6241 |
| 32 | 6958 | 1414 | 6958 |

Small pages cut stalls but increase allocator traffic. At 16 slots exact
upfront reservation beats growth. Oracle is a policy with future information,
not a lower bound. Blocked counts stalled lane ticks, peak counts allocated
slots, and slack sums allocated but unused slots over ticks.

Run `python pages374.py` here. After Stages 375–376 run `python report.py`
for aggregates. All four stages use Python's standard library.
