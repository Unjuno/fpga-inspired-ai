# Stage 479 — Measure switching caused by accumulator rotation

Run `python switch479.py` then `python report479.py`. Count Hamming changes on the 60 accumulator output bits at every RTL edge including invalid output cycles. Independently replay scheduled integer products and slot movements in Python. Require exact agreement and verify every output. Pool one saturated 3,072-word stream per head for each variant.

| Multipliers | Rotating | Stationary mux | Stationary local |
|---|---:|---:|---:|
|4|198999|—|—|
|2|537583|198999|198999|
|1|1065199|198999|198999|

One multiplier with rotation produces 5.35 times the accumulator changes of the stationary alternatives. Stationary slots update once per input word and preserve the logical change count of the four-lane reference. Counts exclude select logic, multiplier activity, clock load and interconnect. They do not quantify total energy.
