# Stage 131 — Sharing the prefix mean adder

Run `python reduce.py` with Stage 120 dependencies. Accumulate sixteen
signed 19-bit rounded scores in 23 bits. The upper 19 bits give the
floor mean even for negative totals. Assert first on the first valid
group. Sample the result one clock after the last valid group. Check
133 vectors per width with random valid gaps and signed extremes.

| Lanes | Cycles without gaps | LC | Median MHz |
|---:|---:|---:|---:|
|1|17|49|155.3|
|2|9|88|129.3|
|4|5|202|97.4|
|8|3|438|78.9|

Each additional doubling saves fewer cycles while increasing area.
The eight-lane design has the lowest estimated isolated latency but
also the lowest routed clock. These HX8K three-seed estimates cover
only the shared reducer. A system must store or replay the first 16
scores, align reset with the completed anchor and distribute the result.
Separate routes do not establish integrated timing or board performance.
