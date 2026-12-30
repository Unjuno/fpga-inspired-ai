# Stage 502 — Gate replay across response reordering and slot reuse

Run `python gate502.py` using Stage 484 primitive simulation dependencies. Synthesize full and compact designs at depths 4, 8 and 16. Replay head 116, tail seed 41, period four and earliest-due arbitration. Check external request valid, address and ticket plus every result cycle, tag and sum. Internal pop is excluded after synthesis. Count mapped RAM primitives and compare against routing.

| Slots | Returns bypassing older reads | Cycles, both designs |
|---|---:|---:|
|4|48|1870|
|8|100|1542|
|16|155|1166|

All six designs passed zero-delay primitive simulation. These runs use a clean initial reset. They do not test stale responses after reset or a memory protocol violation.
